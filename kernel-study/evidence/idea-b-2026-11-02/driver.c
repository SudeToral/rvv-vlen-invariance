// Runs one kernel on one matmul shape, called the way llama.cpp calls it, for dynamic
// instruction counting (kcount plugin) and cache simulation (csim plugin). Data preparation
// (quantization, repack, cache eviction) happens in other functions, so only the kernel symbols
// are counted.
//
// usage: driver KERNEL ROWS K TOKENS [SEED [NTH [L1KB L2KB]]]
//   KERNEL: vla (variant C), vlab (C, cache-blocked: idea B), m2 (C with the LMUL 2 gemv),
//           base (E4 kernel), x16 (llama.cpp 16x1 repack), vecdot
//   L1KB L2KB: cache sizes per thread given to vlab (default 32 512)
//   NTH:    run the share of thread 0 when llama.cpp uses NTH threads (default 1 = whole matmul).
//           Work is split into chunks exactly as llama.cpp does (ggml-cpu.c:1405-1466 for vec_dot,
//           repack.cpp forward_mul_mat for gemm/gemv); thread 0 is assumed to take chunks
//           0, NTH, 2*NTH, ... (llama.cpp hands out the chunks after the first dynamically).
// Before the kernel runs, a 128 MiB buffer is read to evict the weights from every cache level,
// then the quantized activations are read once: weights cold, activations warm, as right after
// llama.cpp quantizes the activations for this matmul.
// Prints the number of MACs done by thread 0. Build: insn-count/build.sh.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>

#include "ggml.h"
#include "vla_q8.h"

void ggml_cpu_init(void);
void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
__attribute__((weak)) void ggml_gemm_q8_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
__attribute__((weak)) void ggml_gemv_q8_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

typedef void (*kernel_fn)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// layout of llama.cpp's block_q8_0x16 (repack.h: block<8, 16>)
typedef struct {
    ggml_half d[16];
    int8_t    qs[QK8_0 * 16];
} base_block_q8_0x16;

static uint32_t state;

static uint32_t random_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill_blocks(block_q8_0 * b, int64_t count) {
    for (int64_t j = 0; j < count; j++) {
        b[j].d = (ggml_half) ((random_u32() & 0x8000) | (0x1400 + random_u32() % 0x1000));
        for (int i = 0; i < QK8_0; i++) b[j].qs[i] = (int8_t) random_u32();
    }
}

#define EVICT_BYTES ((size_t) 128 << 20)  // 2x the largest simulated cache (SG2044 L3, 64 MiB)

static volatile uint64_t sink;

static void touch(const void * p, size_t bytes) {
    uint64_t s = 0;
    for (size_t i = 0; i < bytes; i += 64) s += ((const volatile uint8_t *) p)[i];
    sink += s;
}

static int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

static int64_t macs;

// repack.cpp forward_mul_mat (row chunks, all tokens per chunk) + forward_mul_mat_one_chunk
// (gemm for the 4-token groups, gemv for the rest). Weights: one group of nb_cols rows per
// group_bytes * nb bytes.
static void run_repack(kernel_fn gemm, kernel_fn gemv, int64_t nb_cols, size_t group_bytes, float * out,
                       const char * w, const void * x4, const block_q8_0 * a, int64_t rows, int64_t k,
                       int64_t tokens, int nth) {
    const int64_t nb  = k / QK8_0;
    const int64_t nr0 = rows;
    int64_t chunk_size0 = ceil_div(nr0, nth * 4);
    int64_t nchunk0     = ceil_div(nr0, chunk_size0);
    if (nchunk0 > 0 && (nr0 / nchunk0) < nb_cols && nr0 >= nb_cols) nchunk0 = ceil_div(nr0, nb_cols);
    int64_t dr0 = ceil_div(nr0, nchunk0);
    if (nth == 1 || (nchunk0 < nth && ceil_div(nr0, nth) >= nb_cols)) {
        nchunk0 = nth;
        dr0     = ceil_div(nr0, nchunk0);
    }
    nchunk0 = min64(nchunk0, ceil_div(nr0, nb_cols));

    const int64_t nr4 = tokens - tokens % 4;
    for (int64_t c = 0; c < nchunk0; c += nth) {
        int64_t start = dr0 * c, end = min64(start + dr0, nr0);
        if (start % nb_cols) start += nb_cols - start % nb_cols;
        if (end % nb_cols) end += nb_cols - end % nb_cols;
        end = min64(end, nr0);
        if (start >= end) continue;
        const char * wc = w + (size_t) (start / nb_cols) * nb * group_bytes;
        if (tokens > 3) gemm((int) k, out + start, (size_t) rows, wc, x4, (int) nr4, (int) (end - start));
        for (int64_t t = nr4; t < tokens; t++) {
            gemv((int) k, out + t * rows + start, (size_t) rows, wc, a + t * nb, 1, (int) (end - start));
        }
        macs += (end - start) * k * tokens;
    }
}

// ggml-cpu.c ggml_compute_forward_mul_mat (chunking) + _one_chunk (16x16 blocks, vec_dot per
// row x token; nrows = 1 on RISC-V)
static void run_vecdot(float * out, const block_q8_0 * w, const block_q8_0 * a, int64_t rows, int64_t k,
                       int64_t tokens, int nth) {
    const int64_t nb = k / QK8_0;
    const int64_t nr0 = rows, nr1 = tokens;
    const int64_t chunk_size = (nr0 == 1 || nr1 == 1) ? 64 : 16;
    int64_t nchunk0 = ceil_div(nr0, chunk_size), nchunk1 = ceil_div(nr1, chunk_size);
    if (nchunk0 * nchunk1 < nth * 4) {
        nchunk0 = nr0 > nr1 ? nth : 1;
        nchunk1 = nr0 > nr1 ? 1 : nth;
    }
    const int64_t dr0 = ceil_div(nr0, nchunk0), dr1 = ceil_div(nr1, nchunk1);
    float tmp[32];
    for (int64_t c = 0; c < nchunk0 * nchunk1; c += nth) {
        const int64_t ir0_start = dr0 * (c % nchunk0), ir0_end = min64(ir0_start + dr0, nr0);
        const int64_t ir1_start = dr1 * (c / nchunk0), ir1_end = min64(ir1_start + dr1, nr1);
        for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += 16) {
            for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += 16) {
                for (int64_t ir1 = iir1; ir1 < iir1 + 16 && ir1 < ir1_end; ir1++) {
                    for (int64_t ir0 = iir0; ir0 < iir0 + 16 && ir0 < ir0_end; ir0++) {
                        ggml_vec_dot_q8_0_q8_0((int) k, &tmp[ir0 - iir0], 0, &w[ir0 * nb], 0, &a[ir1 * nb], 0, 1);
                    }
                    memcpy(&out[ir1 * rows + iir0], tmp, (size_t) (min64(iir0 + 16, ir0_end) - iir0) * sizeof(float));
                }
            }
        }
        macs += (ir0_end - ir0_start) * (ir1_end - ir1_start) * k;
    }
}

int main(int argc, char ** argv) {
    if (argc < 5 || argc > 9 || argc == 8) {
        fprintf(stderr, "usage: driver vla|vlab|m2|base|x16|vecdot ROWS K TOKENS [SEED [NTH [L1KB L2KB]]]\n");
        return 2;
    }
    const char * kernel = argv[1];
    const int64_t rows = atoll(argv[2]), k = atoll(argv[3]), tokens = atoll(argv[4]);
    state = argc >= 6 ? (uint32_t) strtoul(argv[5], NULL, 0) : UINT32_C(0x19b4a73d);
    const int nth = argc >= 7 ? atoi(argv[6]) : 1;
    const size_t l1kb = argc == 9 ? (size_t) atoll(argv[7]) : 32, l2kb = argc == 9 ? (size_t) atoll(argv[8]) : 512;
    vla_q8_set_cache(l1kb << 10, l2kb << 10);
    if (rows <= 0 || k <= 0 || tokens <= 0 || k % QK8_0 || rows % VLA_ROWS || state == 0 || nth < 1) {
        fprintf(stderr, "need rows %% 64 == 0, k %% 32 == 0, tokens > 0, seed != 0, nth >= 1\n");
        return 2;
    }
    ggml_cpu_init();
    const int64_t nb = k / QK8_0;
    const int64_t nr4 = tokens - tokens % 4;

    block_q8_0 * w = malloc((size_t) (rows * nb) * sizeof(block_q8_0));
    block_q8_0 * a = malloc((size_t) (tokens * nb) * sizeof(block_q8_0));
    float * out = calloc((size_t) (rows * tokens), sizeof(float));
    fill_blocks(w, rows * nb);
    fill_blocks(a, tokens * nb);

    const size_t x4_bytes = (size_t) ((nr4 / 4) * nb + 1) * sizeof(vla_block_q8_0x4);
    vla_block_q8_0x4 * x4 = malloc(x4_bytes);
    for (int64_t y = 0; y < nr4 / 4; y++) {
        for (int64_t l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                const block_q8_0 * src = &a[(y * 4 + t) * nb + l];
                x4[y * nb + l].d[t] = src->d;
                for (int i = 0; i < QK8_0; i++) x4[y * nb + l].qs[i * 4 + t] = src->qs[i];
            }
        }
    }

    // prepare the kernel's weight layout
    const int vla = strcmp(kernel, "vla") == 0 || strcmp(kernel, "vlab") == 0 || strcmp(kernel, "m2") == 0 ||
                    strcmp(kernel, "base") == 0;
    void * wr = NULL;
    if (vla) {
        wr = malloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q8_0x64));
        vla_repack_q8_0(wr, w, rows, k);
    } else if (strcmp(kernel, "x16") == 0) {
        if (!ggml_gemm_q8_0_16x1_q8_0 || __riscv_vlenb() * 8 != 256) {
            fprintf(stderr, "x16 needs the Zvfh llama.cpp build and VLEN 256\n");
            return 2;
        }
        base_block_q8_0x16 * b16 = malloc((size_t) ((rows / 16) * nb) * sizeof(base_block_q8_0x16));
        for (int64_t g = 0; g < rows / 16; g++) {
            for (int64_t l = 0; l < nb; l++) {
                for (int r = 0; r < 16; r++) {
                    const block_q8_0 * src = &w[(g * 16 + r) * nb + l];
                    b16[g * nb + l].d[r] = src->d;
                    for (int i = 0; i < QK8_0; i++) b16[g * nb + l].qs[i * 16 + r] = src->qs[i];
                }
            }
        }
        wr = b16;
    } else if (strcmp(kernel, "vecdot") != 0) {
        fprintf(stderr, "unknown kernel %s\n", kernel);
        return 2;
    }

    // weights cold, activations warm
    void * evict = malloc(EVICT_BYTES);
    touch(evict, EVICT_BYTES);
    free(evict);
    touch(a, (size_t) (tokens * nb) * sizeof(block_q8_0));
    if (strcmp(kernel, "vecdot") != 0) touch(x4, x4_bytes);

    if (vla) {
        const int       blk  = strcmp(kernel, "vlab") == 0;
        const kernel_fn gemm = kernel[0] == 'b' ? vla_gemm_q8_0_q8_0_base
                             : blk              ? vla_gemm_q8_0_q8_0_blocked : vla_gemm_q8_0_q8_0;
        const kernel_fn gemv = kernel[0] == 'b' ? vla_gemv_q8_0_q8_0_base
                             : kernel[0] == 'm' ? vla_gemv_q8_0_q8_0_m2
                             : blk              ? vla_gemv_q8_0_q8_0_blocked : vla_gemv_q8_0_q8_0;
        run_repack(gemm, gemv, VLA_ROWS, sizeof(vla_block_q8_0x64), out, wr, x4, a, rows, k, tokens, nth);
    } else if (wr) {
        run_repack(ggml_gemm_q8_0_16x1_q8_0, ggml_gemv_q8_0_16x1_q8_0, 16, sizeof(base_block_q8_0x16), out, wr, x4,
                   a, rows, k, tokens, nth);
    } else {
        run_vecdot(out, w, a, rows, k, tokens, nth);
    }

    // checksum keeps the outputs live (with NTH > 1 only thread 0's outputs are nonzero)
    double sum = 0;
    for (int64_t i = 0; i < rows * tokens; i++) sum += out[i];
    printf("driver kernel=%s vlen=%zu rows=%" PRId64 " k=%" PRId64 " tokens=%" PRId64 " nth=%d macs=%" PRId64
           " checksum=%.6g\n",
           kernel, (size_t) __riscv_vlenb() * 8, rows, k, tokens, nth, macs, sum);
    free(wr);
    free(x4);
    free(out);
    free(a);
    free(w);
    return 0;
}

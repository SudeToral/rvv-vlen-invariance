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
// Environment (4-thread method fix, 2026-11-06; review of R7):
//   DRIVER_OUTOFF  byte offset of the output from a page (default 0 = 64-B aligned; llama.cpp tensors are
//                  32-B aligned, so 0 or 32; before 2026-11-06 the output came from calloc = page + 16)
//   DRIVER_THREAD  run the share of thread T instead of thread 0 (chunks T, T + NTH, ...)
//   VECDOT_TC      vecdott token chunk (default: the L2/2 rule), for the baseline sweep
//   VECDOT_RB      vecdott rows per row chunk and per block (default 16 = upstream), 1..32
//   VLA_TY VLA_KB  force the blocked gemm's token block (4-token groups) and k-chunk (blocking sweep)
//   DRIVER_RANGES  file to write the shared buffers' address ranges to (weights, activations, output),
//                  for the shared-cache replay (mtsim.c): everything else is private to a thread;
//                  with DRIVER_RANGES_ONLY=1 the driver exits right after writing them (dry run)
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
// Q4_0 (2026-11-08)
void ggml_vec_dot_q4_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
__attribute__((weak)) void ggml_gemm_q4_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
__attribute__((weak)) void ggml_gemv_q4_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// llama.cpp PR #20723 (2026-11-09): per-VLEN Nx1 kernels, N = VLEN/16 (driver kernels prq8 / q4pr, build rv64-pr20723)
#define NX1_DECL(q, nn) \
    __attribute__((weak)) void ggml_gemm_##q##_##nn##x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc); \
    __attribute__((weak)) void ggml_gemv_##q##_##nn##x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
NX1_DECL(q8_0, 8) NX1_DECL(q8_0, 32) NX1_DECL(q8_0, 64) NX1_DECL(q4_0, 8) NX1_DECL(q4_0, 32) NX1_DECL(q4_0, 64)
typedef void (*vec_dot_fn)(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

typedef void (*kernel_fn)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// layout of llama.cpp's block_q8_0x16 (repack.h: block<8, 16>)
typedef struct {
    ggml_half d[16];
    int8_t    qs[QK8_0 * 16];
} base_block_q8_0x16;

// layout of llama.cpp's block_q4_0x16 (repack.h: block<4, 16>; make_block_q4_0x16 with interleave 1, nibbles ^ 0x88)
typedef struct {
    ggml_half d[16];
    uint8_t   qs[QK4_0 / 2 * 16];
} base_block_q4_0x16;

static uint32_t state;
static kernel_fn pr_gemm, pr_gemv;  // PR #20723 Nx1 kernels for this VLEN
static int       pr_n;
static size_t    pr_bsz;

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

static void fill_blocks_q4(block_q4_0 * b, int64_t count) {
    for (int64_t j = 0; j < count; j++) {
        b[j].d = (ggml_half) ((random_u32() & 0x8000) | (0x1400 + random_u32() % 0x1000));
        for (int i = 0; i < QK4_0 / 2; i++) b[j].qs[i] = (uint8_t) random_u32();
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
static int     thread_id;  // DRIVER_THREAD

// repack.cpp forward_mul_mat (row chunks, all tokens per chunk) + forward_mul_mat_one_chunk
// (gemm for the 4-token groups, gemv for the rest). Weights: one group of nb_cols rows per
// group_bytes * nb bytes. ty > 0 (ablation R1b/c, NOT upstream): gemm is called once per block of
// ty 4-token groups instead of once for all tokens (token blocking outside the kernel).
static void run_repack(kernel_fn gemm, kernel_fn gemv, int64_t nb_cols, size_t group_bytes, float * out,
                       const char * w, const void * x4, const block_q8_0 * a, int64_t rows, int64_t k,
                       int64_t tokens, int nth, int64_t ty) {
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
    for (int64_t c = thread_id; c < nchunk0; c += nth) {
        int64_t start = dr0 * c, end = min64(start + dr0, nr0);
        if (start % nb_cols) start += nb_cols - start % nb_cols;
        if (end % nb_cols) end += nb_cols - end % nb_cols;
        end = min64(end, nr0);
        if (start >= end) continue;
        const char * wc = w + (size_t) (start / nb_cols) * nb * group_bytes;
        const int64_t ng = nr4 / 4, step = ty > 0 ? ty : ng;
        for (int64_t y0 = 0; y0 < ng; y0 += step) {
            const int64_t y1 = min64(y0 + step, ng);
            gemm((int) k, out + y0 * 4 * rows + start, (size_t) rows, wc, (const vla_block_q8_0x4 *) x4 + y0 * nb,
                 (int) ((y1 - y0) * 4), (int) (end - start));
        }
        for (int64_t t = nr4; t < tokens; t++) {
            gemv((int) k, out + t * rows + start, (size_t) rows, wc, a + t * nb, 1, (int) (end - start));
        }
        macs += (end - start) * k * tokens;
    }
}

// ggml-cpu.c ggml_compute_forward_mul_mat (chunking) + _one_chunk (16x16 blocks, vec_dot per
// row x token; nrows = 1 on RISC-V)
// llama.cpp's memcpy of 16 outputs, as a named function so the cache plugin attributes its stores
// (review R8: unattributed, it favored vec_dot by 4/k B/MAC)
__attribute__((noinline)) void vecdot_store(float * dst, const float * src, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = src[i];
}

// tok_chunk > 0 is the "tuned" ablation (NOT upstream behavior): token chunks of tok_chunk instead of 16,
// so a row chunk's weights are read once per tok_chunk tokens. rb (VECDOT_RB, 2026-11-07, also not upstream)
// replaces the 16 rows of a row chunk and of the 16x16 block (upstream: 16)
static void run_vecdot(float * out, const char * w, size_t w_row_bytes, vec_dot_fn vec_dot, const block_q8_0 * a,
                       int64_t rows, int64_t k, int64_t tokens, int nth, int64_t tok_chunk, int64_t rb) {
    const int64_t nb = k / QK8_0;
    const int64_t nr0 = rows, nr1 = tokens;
    const int64_t chunk_size = (nr0 == 1 || nr1 == 1) ? 64 : 16;
    const int64_t chunk0 = (nr0 == 1 || nr1 == 1) ? 64 : rb;
    int64_t nchunk0 = ceil_div(nr0, chunk0), nchunk1 = ceil_div(nr1, tok_chunk > 0 ? tok_chunk : chunk_size);
    if (nchunk0 * nchunk1 < nth * 4) {
        nchunk0 = nr0 > nr1 ? nth : 1;
        nchunk1 = nr0 > nr1 ? 1 : nth;
    }
    const int64_t dr0 = ceil_div(nr0, nchunk0), dr1 = ceil_div(nr1, nchunk1);
    float tmp[32];
    for (int64_t c = thread_id; c < nchunk0 * nchunk1; c += nth) {
        const int64_t ir0_start = dr0 * (c % nchunk0), ir0_end = min64(ir0_start + dr0, nr0);
        const int64_t ir1_start = dr1 * (c / nchunk0), ir1_end = min64(ir1_start + dr1, nr1);
        for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += 16) {
            for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += rb) {
                for (int64_t ir1 = iir1; ir1 < iir1 + 16 && ir1 < ir1_end; ir1++) {
                    for (int64_t ir0 = iir0; ir0 < iir0 + rb && ir0 < ir0_end; ir0++) {
                        vec_dot((int) k, &tmp[ir0 - iir0], 0, w + ir0 * w_row_bytes, 0, &a[ir1 * nb], 0, 1);
                    }
                    vecdot_store(&out[ir1 * rows + iir0], tmp, (size_t) (min64(iir0 + rb, ir0_end) - iir0));
                }
            }
        }
        macs += (ir0_end - ir0_start) * (ir1_end - ir1_start) * k;
    }
}

int main(int argc, char ** argv) {
    if (argc < 5 || argc > 9 || argc == 8) {
        fprintf(stderr, "usage: driver vla|vlab|vlat|vlak|vlar|vlav|vlaw|vlax|vlaxh|vlaq|vlaqh|prq8|q4pr|q4w|q4x|q4i|q4ih|q4vd|q4x16|vlap|vlao|m2|base|x16|x16t|vecdot|vecdott ROWS K TOKENS [SEED [NTH [L1KB L2KB]]]\n");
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
    const char * env;
    thread_id = (env = getenv("DRIVER_THREAD")) ? atoi(env) : 0;
    const size_t outoff = (env = getenv("DRIVER_OUTOFF")) ? (size_t) atoll(env) : 0;
    if (thread_id < 0 || thread_id >= nth || outoff >= 4096 || outoff % 4) {
        fprintf(stderr, "need 0 <= DRIVER_THREAD < NTH, DRIVER_OUTOFF < 4096 and %% 4 == 0\n");
        return 2;
    }
    ggml_cpu_init();
    const int64_t nb = k / QK8_0;
    const int64_t nr4 = tokens - tokens % 4;

    block_q8_0 * w = malloc((size_t) (rows * nb) * sizeof(block_q8_0));
    block_q8_0 * a = malloc((size_t) (tokens * nb) * sizeof(block_q8_0));
    const size_t out_bytes = (size_t) (rows * tokens) * sizeof(float);
    char * out_mem = aligned_alloc(4096, (out_bytes + outoff + 4095) / 4096 * 4096);
    memset(out_mem, 0, out_bytes + outoff);
    float * out = (float *) (out_mem + outoff);
    fill_blocks(w, rows * nb);
    fill_blocks(a, tokens * nb);
    // Q4_0 kernels (2026-11-08): q4w / q4x = our Q4_0 blocked kernel as vlaw / vlax (rule 2, private sums, narrow /
    // wide slices), q4vd = upstream vec_dot q4_0, q4x16 = upstream 16x1 q4_0 (Zvfh build, VLEN 256); same activations
    const int q4 = strncmp(kernel, "q4", 2) == 0;
    block_q4_0 * w4 = q4 ? malloc((size_t) (rows * nb) * sizeof(block_q4_0)) : NULL;
    if (q4) fill_blocks_q4(w4, rows * nb);

    const size_t x4_bytes = (size_t) ((nr4 / 4) * nb + 1) * sizeof(vla_block_q8_0x4);
    vla_block_q8_0x4 * x4 = malloc(x4_bytes);
    for (int64_t y = 0; y < nr4 / 4; y++) {
        for (int64_t l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                const block_q8_0 * src = &a[(y * 4 + t) * nb + l];
                x4[y * nb + l].d[t] = src->d;
                // vlaq (Zvqdotq) takes llama.cpp's 4x4 interleave (4 consecutive values per token), the others 4x1
                for (int i = 0; i < QK8_0; i++) {
                    x4[y * nb + l].qs[strncmp(kernel, "vlaq", 4) == 0 ? (i / 4) * 16 + t * 4 + i % 4 : i * 4 + t] = src->qs[i];
                }
            }
        }
    }

    // prepare the kernel's weight layout
    // ablations (R1, NOT upstream): x16t / vlat = 16x1 / unblocked vla with token blocking in the driver;
    // vlak = blocked vla told an unlimited L2 (k-blocking only); vlar = blocked vla with the token cost rule
    // (the kernel default since 2026-11-02); vlab = always token-block (E7b, ablation); vlap = vlar with
    // the int16-pair gemv (R2, 2026-11-04); vlao = slice-outer gemm + blocked gemv (2026-11-06);
    // vlav = blocked vla with token rule 2 (sharing-aware blocking, 2026-11-06); vlaw = vlav with private
    // contiguous partial sums (2026-11-06, post hoc after the held-out run); vlax = vlaw with wide (VLEN/8-row) gemm
    // slices (2026-11-08); vlaq = vlaw with Zvqdotq gemm slices and gemv (2026-11-08; needs a CPU with x-zvqdotq)
    const int tblk = strcmp(kernel, "x16t") == 0 || strcmp(kernel, "vlat") == 0;
    if (strcmp(kernel, "vlak") == 0) vla_q8_set_cache(l1kb << 10, (size_t) 1 << 40);
    // vlab keeps its E7b meaning (always token-block); vlar = the default cost rule
    // q4i = q4x with int16 accumulation (2026-11-08); vlaxh / q4ih = vlax / q4i with FP16 weight scales (_h kernels)
    // vlaqh = vlaq with FP16 weight scales (2026-11-09: _hd gemm, vla_gemv_q8_0_q8_0_dot_h)
    const int dotq   = strncmp(kernel, "vlaq", 4) == 0;
    const int half   = strcmp(kernel, "vlaxh") == 0 || strcmp(kernel, "q4ih") == 0 || strcmp(kernel, "vlaqh") == 0;
    const int q4ours = strcmp(kernel, "q4w") == 0 || strcmp(kernel, "q4x") == 0 || strcmp(kernel, "q4i") == 0 ||
                       strcmp(kernel, "q4ih") == 0;
    vla_q4_set_acc16(strcmp(kernel, "q4i") == 0 || strcmp(kernel, "q4ih") == 0);
    vla_q8_set_token_rule(strcmp(kernel, "vlab") == 0 ? 0 : strcmp(kernel, "vlav") == 0 || strcmp(kernel, "vlaw") == 0 || strcmp(kernel, "vlax") == 0 || strcmp(kernel, "vlaq") == 0 || q4ours || half ? 2 : 1);
    vla_q8_set_psum_private(strcmp(kernel, "vlaw") == 0 || strcmp(kernel, "vlax") == 0 || strcmp(kernel, "vlaq") == 0 || q4ours || half);
    vla_q8_set_wide(strcmp(kernel, "vlax") == 0 || strcmp(kernel, "q4x") == 0 || strcmp(kernel, "q4i") == 0 || half);
    vla_q8_set_dot(dotq);
    vla_q8_force_blocking(getenv("VLA_TY") ? atoi(getenv("VLA_TY")) : 0, getenv("VLA_KB") ? atoi(getenv("VLA_KB")) : 0);
    const int vla = strcmp(kernel, "vla") == 0 || strcmp(kernel, "vlab") == 0 || strcmp(kernel, "m2") == 0 ||
                    strcmp(kernel, "base") == 0 || strcmp(kernel, "vlat") == 0 || strcmp(kernel, "vlak") == 0 ||
                    strcmp(kernel, "vlar") == 0 || strcmp(kernel, "vlap") == 0 || strcmp(kernel, "vlao") == 0 ||
                    strcmp(kernel, "vlav") == 0 || strcmp(kernel, "vlaw") == 0 || strcmp(kernel, "vlax") == 0 ||
                    strcmp(kernel, "vlaq") == 0 || strcmp(kernel, "vlaxh") == 0 ||
                    strcmp(kernel, "vlaqh") == 0;
    const size_t w8_bytes = half ? sizeof(vla_block_q8_0x64h) : sizeof(vla_block_q8_0x64);
    const size_t w4_bytes = half ? sizeof(vla_block_q4_0x64h) : sizeof(vla_block_q4_0x64);
    void * wr = NULL;
    size_t wr_bytes = 0;
    if (q4ours) {
        wr_bytes = (size_t) ((rows / VLA_ROWS) * nb) * w4_bytes;
        wr = malloc(wr_bytes);
        if (half) vla_repack_q4_0_h(wr, w4, rows, k); else vla_repack_q4_0(wr, w4, rows, k);
    } else if (strcmp(kernel, "q4x16") == 0) {
        if (!ggml_gemm_q4_0_16x1_q8_0 || __riscv_vlenb() * 8 != 256) {
            fprintf(stderr, "q4x16 needs the Zvfh llama.cpp build and VLEN 256\n");
            return 2;
        }
        wr_bytes = (size_t) ((rows / 16) * nb) * sizeof(base_block_q4_0x16);
        base_block_q4_0x16 * b16 = malloc(wr_bytes);
        for (int64_t g = 0; g < rows / 16; g++) {
            for (int64_t l = 0; l < nb; l++) {
                for (int r = 0; r < 16; r++) b16[g * nb + l].d[r] = w4[(g * 16 + r) * nb + l].d;
                for (int i = 0; i < QK4_0 * 8; i++) {
                    b16[g * nb + l].qs[i] = w4[(g * 16 + i % 16) * nb + l].qs[i / 16] ^ 0x88;
                }
            }
        }
        wr = b16;
    } else if (strcmp(kernel, "q4vd") == 0) {
        // vec_dot reads w4 directly
    } else if (vla) {
        wr_bytes = (size_t) ((rows / VLA_ROWS) * nb) * w8_bytes;
        wr = malloc(wr_bytes);
        if (half) (dotq ? vla_repack_q8_0_dot_h : vla_repack_q8_0_h)(wr, w, rows, k);
        else (strcmp(kernel, "vlaq") == 0 ? vla_repack_q8_0_dot : vla_repack_q8_0)(wr, w, rows, k);
    } else if (strcmp(kernel, "x16") == 0 || strcmp(kernel, "x16t") == 0) {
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
        wr_bytes = (size_t) ((rows / 16) * nb) * sizeof(base_block_q8_0x16);
    } else if (strcmp(kernel, "prq8") == 0 || strcmp(kernel, "q4pr") == 0) {
        // PR #20723 layouts (make_block_q8_0xMx1 / make_block_q4_0xMx1): d[N], then qs[i] = row i % N, byte i / N
        const int pq4 = kernel[0] == 'q';
        const int vlen = (int) __riscv_vlenb() * 8;
        pr_n = vlen / 16;
        switch (vlen) {
            case 128:  pr_gemm = pq4 ? ggml_gemm_q4_0_8x1_q8_0 : ggml_gemm_q8_0_8x1_q8_0;   pr_gemv = pq4 ? ggml_gemv_q4_0_8x1_q8_0 : ggml_gemv_q8_0_8x1_q8_0;   break;
            case 256:  pr_gemm = pq4 ? ggml_gemm_q4_0_16x1_q8_0 : ggml_gemm_q8_0_16x1_q8_0; pr_gemv = pq4 ? ggml_gemv_q4_0_16x1_q8_0 : ggml_gemv_q8_0_16x1_q8_0; break;
            case 512:  pr_gemm = pq4 ? ggml_gemm_q4_0_32x1_q8_0 : ggml_gemm_q8_0_32x1_q8_0; pr_gemv = pq4 ? ggml_gemv_q4_0_32x1_q8_0 : ggml_gemv_q8_0_32x1_q8_0; break;
            case 1024: pr_gemm = pq4 ? ggml_gemm_q4_0_64x1_q8_0 : ggml_gemm_q8_0_64x1_q8_0; pr_gemv = pq4 ? ggml_gemv_q4_0_64x1_q8_0 : ggml_gemv_q8_0_64x1_q8_0; break;
        }
        if (!pr_gemm || !pr_gemv || rows % pr_n) {
            fprintf(stderr, "%s needs the PR #20723 build (rv64-pr20723), VLEN 128-1024 and rows %% %d == 0\n", kernel, pr_n);
            return 2;
        }
        pr_bsz = (size_t) pr_n * 2 + (size_t) (pq4 ? QK4_0 / 2 : QK8_0) * pr_n;
        wr_bytes = (size_t) ((rows / pr_n) * nb) * pr_bsz;
        char * bp = malloc(wr_bytes);
        for (int64_t g = 0; g < rows / pr_n; g++) {
            for (int64_t l = 0; l < nb; l++) {
                char *    blk = bp + (size_t) (g * nb + l) * pr_bsz;
                uint8_t * qs  = (uint8_t *) blk + 2 * pr_n;
                for (int r = 0; r < pr_n; r++) {
                    if (pq4) memcpy(blk + 2 * r, &w4[(g * pr_n + r) * nb + l].d, 2);
                    else memcpy(blk + 2 * r, &w[(g * pr_n + r) * nb + l].d, 2);
                }
                for (int i = 0; i < (pq4 ? QK4_0 / 2 : QK8_0) * pr_n; i++) {
                    qs[i] = pq4 ? (uint8_t) (w4[(g * pr_n + i % pr_n) * nb + l].qs[i / pr_n] ^ 0x88)
                                : (uint8_t) w[(g * pr_n + i % pr_n) * nb + l].qs[i / pr_n];
                }
            }
        }
        wr = bp;
    } else if (strcmp(kernel, "vecdot") != 0 && strcmp(kernel, "vecdott") != 0) {
        fprintf(stderr, "unknown kernel %s\n", kernel);
        return 2;
    }

    if ((env = getenv("DRIVER_RANGES"))) {
        FILE * f = fopen(env, "w");
        if (!f) { perror("DRIVER_RANGES"); return 2; }
        const struct { const void * p; size_t n; } r[] = {
            { q4 ? (const void *) w4 : (const void *) w, (size_t) (rows * nb) * (q4 ? sizeof(block_q4_0) : sizeof(block_q8_0)) },
            { a, (size_t) (tokens * nb) * sizeof(block_q8_0) },
            { x4, x4_bytes }, { out, out_bytes },
            { wr, wr == NULL ? 0 : wr_bytes } };
        for (size_t i = 0; i < sizeof(r) / sizeof(r[0]); i++) {
            if (r[i].n) fprintf(f, "%" PRIxPTR " %" PRIxPTR "\n", (uintptr_t) r[i].p, (uintptr_t) r[i].p + r[i].n);
        }
        fclose(f);
        if (getenv("DRIVER_RANGES_ONLY")) return 0;
    }

    // weights cold, activations warm
    void * evict = malloc(EVICT_BYTES);
    touch(evict, EVICT_BYTES);
    free(evict);
    touch(a, (size_t) (tokens * nb) * sizeof(block_q8_0));
    if (strcmp(kernel, "vecdot") != 0 && strcmp(kernel, "vecdott") != 0 && strcmp(kernel, "q4vd") != 0) touch(x4, x4_bytes);

    // token groups per block for x16t / vlat: same L2 rule as the blocked kernel (activations <= L2/2)
    int64_t ty = 0;
    if (tblk) {
        ty = (int64_t) ((l2kb << 10) / 2 / ((size_t) nb * sizeof(vla_block_q8_0x4)));
        ty = ty < 1 ? 1 : ty;
    }

#if defined(DRIVER_RAVE)
    // RAVE region around the matmul only (2026-11-07; separate driver-rave build, the counted drivers have no marker):
    // the hint instruction RAVE's rave_begin_region() emits (add x0, name, -1)
    static const char rave_region[] = "matmul";
    asm volatile("add x0, %0, %1\n" ::"r"(&rave_region[0]), "r"(-1L));
#endif
    if (q4ours) {
        run_repack(half ? vla_gemm_q4_0_q8_0_blocked_h : vla_gemm_q4_0_q8_0_blocked,
                   half ? vla_gemv_q4_0_q8_0_blocked_h : vla_gemv_q4_0_q8_0_blocked, VLA_ROWS, w4_bytes, out, wr,
                   x4, a, rows, k, tokens, nth, ty);
    } else if (strcmp(kernel, "prq8") == 0 || strcmp(kernel, "q4pr") == 0) {
        run_repack(pr_gemm, pr_gemv, pr_n, pr_bsz, out, wr, x4, a, rows, k, tokens, nth, ty);
    } else if (strcmp(kernel, "q4x16") == 0) {
        run_repack(ggml_gemm_q4_0_16x1_q8_0, ggml_gemv_q4_0_16x1_q8_0, 16, sizeof(base_block_q4_0x16), out, wr, x4,
                   a, rows, k, tokens, nth, ty);
    } else if (strcmp(kernel, "q4vd") == 0) {
        run_vecdot(out, (const char *) w4, (size_t) nb * sizeof(block_q4_0), ggml_vec_dot_q4_0_q8_0, a, rows, k, tokens,
                   nth, 0, 16);
    } else if (vla) {
        const int       blk  = strcmp(kernel, "vlab") == 0 || strcmp(kernel, "vlak") == 0 || strcmp(kernel, "vlar") == 0 ||
                               strcmp(kernel, "vlap") == 0 || strcmp(kernel, "vlao") == 0 || strcmp(kernel, "vlav") == 0 ||
                               strcmp(kernel, "vlaw") == 0 || strcmp(kernel, "vlax") == 0 || strcmp(kernel, "vlaq") == 0;
        const kernel_fn gemm = half ? (dotq ? vla_gemm_q8_0_q8_0_blocked_hd : vla_gemm_q8_0_q8_0_blocked_h)
                             : kernel[0] == 'b' ? vla_gemm_q8_0_q8_0_base
                             : strcmp(kernel, "vlao") == 0 ? vla_gemm_q8_0_q8_0_sliceouter
                             : blk              ? vla_gemm_q8_0_q8_0_blocked : vla_gemm_q8_0_q8_0;
        const kernel_fn gemv = half ? (dotq ? vla_gemv_q8_0_q8_0_dot_h : vla_gemv_q8_0_q8_0_blocked_h)
                             : kernel[0] == 'b' ? vla_gemv_q8_0_q8_0_base
                             : kernel[0] == 'm' ? vla_gemv_q8_0_q8_0_m2
                             : strcmp(kernel, "vlap") == 0 ? vla_gemv_q8_0_q8_0_pair
                             : strcmp(kernel, "vlaq") == 0 ? vla_gemv_q8_0_q8_0_dot
                             : blk              ? vla_gemv_q8_0_q8_0_blocked : vla_gemv_q8_0_q8_0;
        run_repack(gemm, gemv, VLA_ROWS, w8_bytes, out, wr, x4, a, rows, k, tokens, nth, ty);
    } else if (wr) {
        run_repack(ggml_gemm_q8_0_16x1_q8_0, ggml_gemv_q8_0_16x1_q8_0, 16, sizeof(base_block_q8_0x16), out, wr, x4,
                   a, rows, k, tokens, nth, ty);
    } else {
        int64_t tok_chunk = 0, rb = 16;
        if (strcmp(kernel, "vecdott") == 0) {  // same L2 rule as the blocked kernel: activations <= L2/2
            tok_chunk = (int64_t) ((l2kb << 10) / 2 / ((size_t) nb * sizeof(block_q8_0)));
            tok_chunk = tok_chunk < 1 ? 1 : tok_chunk;
            if ((env = getenv("VECDOT_TC"))) tok_chunk = atoll(env);
            if ((env = getenv("VECDOT_RB"))) rb = atoll(env);
            if (rb < 1 || rb > 32) { fprintf(stderr, "VECDOT_RB must be 1..32\n"); return 1; }
        }
        run_vecdot(out, (const char *) w, (size_t) nb * sizeof(block_q8_0), ggml_vec_dot_q8_0_q8_0, a, rows, k, tokens,
                   nth, tok_chunk, rb);
    }

#if defined(DRIVER_RAVE)
    asm volatile("sub x0, %0, %1\n" ::"r"(&rave_region[0]), "r"(-1L));
#endif

    // checksum keeps the outputs live (with NTH > 1 only thread 0's outputs are nonzero)
    double sum = 0;
    for (int64_t i = 0; i < rows * tokens; i++) sum += out[i];
    printf("driver kernel=%s vlen=%zu rows=%" PRId64 " k=%" PRId64 " tokens=%" PRId64 " nth=%d macs=%" PRId64
           " checksum=%.6g\n",
           kernel, (size_t) __riscv_vlenb() * 8, rows, k, tokens, nth, macs, sum);
    free(wr);
    free(x4);
    free(out_mem);
    free(a);
    free(w);
    free(w4);
    return 0;
}

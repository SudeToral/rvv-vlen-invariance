// Runs one kernel on one matmul shape, called the way llama.cpp calls it, for dynamic
// instruction counting with the kcount QEMU plugin. Data preparation (quantization, repack)
// happens in other functions, so only the kernel symbols are counted.
//
// usage: driver KERNEL ROWS K TOKENS [SEED]
//   KERNEL: vla (variant C), m2 (C with the LMUL 2 gemv), base (E4 kernel),
//           x16 (llama.cpp 16x1 repack), vecdot
// Prints the number of MACs (ROWS * K * TOKENS). Build: insn-count/build.sh.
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

// gemm for 4-token groups, gemv for the remaining tokens (as llama.cpp splits them)
static void run_tiled(kernel_fn gemm, kernel_fn gemv, float * out, const void * w, const vla_block_q8_0x4 * x4,
                      const block_q8_0 * a, int64_t rows, int64_t k, int64_t tokens) {
    const int64_t nb = k / QK8_0;
    const int64_t nr4 = tokens - tokens % 4;
    if (nr4 > 0) gemm((int) k, out, (size_t) rows, w, x4, (int) nr4, (int) rows);
    for (int64_t t = nr4; t < tokens; t++) {
        gemv((int) k, out + t * rows, (size_t) rows, w, a + t * nb, 1, (int) rows);
    }
}

int main(int argc, char ** argv) {
    if (argc < 5 || argc > 6) {
        fprintf(stderr, "usage: driver vla|m2|base|x16|vecdot ROWS K TOKENS [SEED]\n");
        return 2;
    }
    const char * kernel = argv[1];
    const int64_t rows = atoll(argv[2]), k = atoll(argv[3]), tokens = atoll(argv[4]);
    state = argc == 6 ? (uint32_t) strtoul(argv[5], NULL, 0) : UINT32_C(0x19b4a73d);
    if (rows <= 0 || k <= 0 || tokens <= 0 || k % QK8_0 || rows % VLA_ROWS || state == 0) {
        fprintf(stderr, "need rows %% 64 == 0, k %% 32 == 0, tokens > 0, seed != 0\n");
        return 2;
    }
    ggml_cpu_init();
    const int64_t nb = k / QK8_0;
    const int64_t nr4 = tokens - tokens % 4;

    block_q8_0 * w = malloc((size_t) (rows * nb) * sizeof(block_q8_0));
    block_q8_0 * a = malloc((size_t) (tokens * nb) * sizeof(block_q8_0));
    float * out = malloc((size_t) (rows * tokens) * sizeof(float));
    fill_blocks(w, rows * nb);
    fill_blocks(a, tokens * nb);

    vla_block_q8_0x4 * x4 = malloc((size_t) ((nr4 / 4) * nb + 1) * sizeof(vla_block_q8_0x4));
    for (int64_t y = 0; y < nr4 / 4; y++) {
        for (int64_t l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                const block_q8_0 * src = &a[(y * 4 + t) * nb + l];
                x4[y * nb + l].d[t] = src->d;
                for (int i = 0; i < QK8_0; i++) x4[y * nb + l].qs[i * 4 + t] = src->qs[i];
            }
        }
    }

    if (strcmp(kernel, "vla") == 0 || strcmp(kernel, "m2") == 0 || strcmp(kernel, "base") == 0) {
        vla_block_q8_0x64 * wr = malloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q8_0x64));
        vla_repack_q8_0(wr, w, rows, k);
        if (kernel[0] == 'v') {
            run_tiled(vla_gemm_q8_0_q8_0, vla_gemv_q8_0_q8_0, out, wr, x4, a, rows, k, tokens);
        } else if (kernel[0] == 'm') {
            run_tiled(vla_gemm_q8_0_q8_0, vla_gemv_q8_0_q8_0_m2, out, wr, x4, a, rows, k, tokens);
        } else {
            run_tiled(vla_gemm_q8_0_q8_0_base, vla_gemv_q8_0_q8_0_base, out, wr, x4, a, rows, k, tokens);
        }
        free(wr);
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
        run_tiled(ggml_gemm_q8_0_16x1_q8_0, ggml_gemv_q8_0_16x1_q8_0, out, b16, x4, a, rows, k, tokens);
        free(b16);
    } else if (strcmp(kernel, "vecdot") == 0) {
        // one row x one token per call (nrows = 1 on RISC-V); caller loop not counted
        for (int64_t t = 0; t < tokens; t++) {
            for (int64_t r = 0; r < rows; r++) {
                ggml_vec_dot_q8_0_q8_0((int) k, &out[t * rows + r], 0, &w[r * nb], 0, &a[t * nb], 0, 1);
            }
        }
    } else {
        fprintf(stderr, "unknown kernel %s\n", kernel);
        return 2;
    }

    // checksum keeps the outputs live
    double sum = 0;
    for (int64_t i = 0; i < rows * tokens; i++) sum += out[i];
    printf("driver kernel=%s vlen=%zu rows=%" PRId64 " k=%" PRId64 " tokens=%" PRId64 " macs=%" PRId64 " checksum=%.6g\n",
           kernel, (size_t) __riscv_vlenb() * 8, rows, k, tokens, rows * k * tokens, sum);
    free(x4);
    free(out);
    free(a);
    free(w);
    return 0;
}

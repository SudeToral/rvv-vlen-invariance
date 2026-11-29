// GEMV address-offset microbenchmark (2026-11-20). Diag4 showed upstream X60 decode speed is periodic in n_ctx mod 16
// (a 4 KiB period of the KV tensors), our kernel is flat, X100 is flat. Changing n_ctx shifts the compute-buffer layout,
// i.e. the addresses of the activations (vy, in the work buffer) and the output (s), NOT the weights (repack buffer).
// This calls upstream's actual ggml_gemv_q8_0_16x1_q8_0 (linked from the same libggml-cpu.a) with vy and s placed at
// controlled offsets within a 4 KiB page, the weights fixed. Large time variation across offsets => the effect lives in
// this kernel's address pattern on this core.
// Build (VM): riscv64-linux-gnu-gcc-14 -O2 -static -march=rv64gcv_zfh_zvfh gemv-offset-bench.c \
//             ~/build/vla-int-abl/ggml/src/libggml-cpu.a ~/build/vla-int-abl/ggml/src/libggml-base.a -lstdc++ -lgomp -lm -lpthread
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void ggml_gemv_q8_0_16x1_q8_0(int n, float *s, size_t bs, const void *vx, const void *vy, int nr, int nc);

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

// block_q8_0 = {fp16 d; int8 qs[32]} = 34 B; block_q8_0x16 = {fp16 d[16]; int8 qs[512]} = 544 B
static void fill(uint8_t *p, size_t n, int blk, int nd) {   // fp16 scales = 1.0, small int8 values
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t) ((i * 37u) % 7);
    for (size_t b = 0; b < n / blk; b++) for (int j = 0; j < nd; j++) { p[b * blk + 2 * j] = 0x00; p[b * blk + 2 * j + 1] = 0x3c; }
}

static double bench(int n, int nc, const uint8_t *vx, const uint8_t *vy, float *s) {
    ggml_gemv_q8_0_16x1_q8_0(n, s, nc, vx, vy, 1, nc);          // warm-up
    double best = 1e30;
    for (int t = 0; t < 5; t++) {
        int reps = 0; double s0 = now(), e;
        do { ggml_gemv_q8_0_16x1_q8_0(n, s, nc, vx, vy, 1, nc); reps++; } while ((e = now() - s0) < 0.15);
        e /= reps; if (e < best) best = e;
    }
    return best * 1e6;                                         // us per call
}

int main(int argc, char **argv) {
    // shapes of Qwen2.5-0.5B: (n = K, nc = rows): attn_q/o 896x896, ffn_up/gate 896->4864, ffn_down 4864->896
    int shapes[3][2] = { {896, 896}, {896, 4864}, {4864, 896} };
    size_t xmax = (size_t) 4864 * 896 / 32 * 34 + 4096;
    uint8_t *vx = aligned_alloc(4096, xmax + 8192);
    uint8_t *ybuf = aligned_alloc(4096, 64 * 1024), *sbuf = aligned_alloc(4096, 64 * 1024);
    fill(vx, xmax, 544, 16);
    printf("upstream ggml_gemv_q8_0_16x1_q8_0, us per call (best of 5); rows: vy page offset, cols: s page offset\n");
    for (int k = 0; k < 3; k++) {
        int n = shapes[k][0], nc = shapes[k][1];
        printf("\nshape n=%d nc=%d (weights %.1f MB)\n%8s", n, nc, n * (double) nc / 32 * 34 / 1e6, "vy\\s");
        int soffs[4] = {0, 1024, 2048, 3072};
        for (int j = 0; j < 4; j++) printf("%10d", soffs[j]);
        printf("\n");
        double mn = 1e30, mx = 0;
        for (int yo = 0; yo < 4096; yo += 512) {
            printf("%8d", yo);
            for (int j = 0; j < 4; j++) {
                uint8_t *vy = ybuf + 8192 + yo; float *s = (float *) (sbuf + 8192 + soffs[j]);
                fill(vy, (size_t) n / 32 * 34, 34, 1);
                double us = bench(n, nc, vx, vy, s);
                if (us < mn) mn = us; if (us > mx) mx = us;
                printf("%10.1f", us);
            }
            printf("\n");
        }
        printf("  max/min = %.2fx\n", mx / mn);
    }
    return 0;
}

// Known-answer check for the csim plugin: streams a buffer with RVV loads (or scalar stores)
// inside one named function, so the expected bytes and cache misses can be computed by hand.
//
// usage: csim-check load|store KIB REPS
//   load:  REPS passes of vle8 over KIB KiB -> load bytes = KIB*1024*REPS
//   store: REPS passes of sd over KIB KiB   -> store bytes = KIB*1024*REPS
// Run with -plugin libcsim.so,sym=stream_load,sym=stream_store,cache=...
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((noinline)) int64_t stream_load(const int8_t * p, size_t n, int reps) {
    int64_t acc = 0;
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i < n;) {
            const size_t   vl = __riscv_vsetvl_e8m8(n - i);
            const vint8m8_t v = __riscv_vle8_v_i8m8(p + i, vl);
            acc += __riscv_vmv_x_s_i8m1_i8(__riscv_vredsum_vs_i8m8_i8m1(v, __riscv_vmv_v_x_i8m1(0, 1), vl));
            i += vl;
        }
    }
    return acc;
}

__attribute__((noinline)) void stream_store(int64_t * p, size_t n, int reps) {
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i < n / 8; i++) ((volatile int64_t *) p)[i] = (int64_t) (i + r);
    }
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: csim-check load|store KIB REPS\n");
        return 2;
    }
    const size_t n    = (size_t) atoll(argv[2]) * 1024;
    const int    reps = atoi(argv[3]);
    void *       buf  = aligned_alloc(64, n);
    memset(buf, 1, n);
    if (strcmp(argv[1], "load") == 0) {
        printf("check load bytes=%zu acc=%lld\n", n * reps, (long long) stream_load(buf, n, reps));
    } else {
        stream_store(buf, n, reps);
        printf("check store bytes=%zu\n", n * reps);
    }
    free(buf);
    return 0;
}

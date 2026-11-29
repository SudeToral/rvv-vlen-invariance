#include "vla_q8_ggml.h"

#include "vla_q8.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// "32K" -> 32768; 0 if unreadable
static size_t vla_sysfs_size(const char * path) {
    FILE * f = fopen(path, "r");
    if (!f) {
        return 0;
    }
    char buf[32] = { 0 };
    const int ok = fgets(buf, sizeof(buf), f) != NULL;
    fclose(f);
    if (!ok) {
        return 0;
    }
    char *   end;
    size_t v = strtoull(buf, &end, 10);
    if (*end == 'K') v <<= 10;
    if (*end == 'M') v <<= 20;
    return v;
}

// number of CPUs in a list like "0-3,8"
static int vla_sysfs_ncpus(const char * path) {
    FILE * f = fopen(path, "r");
    if (!f) {
        return 0;
    }
    char buf[256] = { 0 };
    const int ok = fgets(buf, sizeof(buf), f) != NULL;
    fclose(f);
    if (!ok) {
        return 0;
    }
    int    n = 0;
    char * p = buf;
    while (*p && *p != '\n') {
        char * end;
        long   a = strtol(p, &end, 10), b = a;
        if (end == p) {
            break;
        }
        if (*end == '-') {
            p = end + 1;
            b = strtol(p, &end, 10);
        }
        n += (int) (b - a + 1);
        p = *end == ',' ? end + 1 : end;
    }
    return n;
}

// L1 data size and the per-CPU share of the L2 of cpu0, as the simulations told the kernel (E7-V2:
// 32 KiB, 512 KiB / 4 cores); defaults to those values when sysfs has no cache information
static void vla_read_caches(size_t * l1, size_t * l2) {
    *l1 = 32 << 10;
    *l2 = 128 << 10;
    for (int i = 0; i < 8; i++) {
        char path[128], type[32] = { 0 };
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/type", i);
        FILE * f = fopen(path, "r");
        if (!f) {
            break;
        }
        const int ok = fgets(type, sizeof(type), f) != NULL;
        fclose(f);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/level", i);
        const size_t level = vla_sysfs_size(path);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/size", i);
        const size_t size = vla_sysfs_size(path);
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/shared_cpu_list", i);
        const int ncpus = vla_sysfs_ncpus(path);
        if (!ok || size == 0) {
            continue;
        }
        if (level == 1 && strncmp(type, "Data", 4) == 0) {
            *l1 = size;
        }
        if (level == 2) {
            *l2 = size / (size_t) (ncpus > 0 ? ncpus : 1);
        }
    }
}

// FP16-scale layouts (2026-11-08) by default; VLA_Q8_SCALES=fp32 = the FP32-scale layouts (ablation). The Zvqdotq
// variant (GGML_VLA_Q8=dot) has FP32 scales only. Read once and before any repack: the buffer size depends on it.
static int vla_half(void) {
    static int h = -1;
    if (h < 0) {
        const char * sc = getenv("VLA_Q8_SCALES");
        const char * md = getenv("GGML_VLA_Q8");
        h = !(sc && strcmp(sc, "fp32") == 0) && !(md && strcmp(md, "dot") == 0);
    }
    return h;
}

void vla_q8_ggml_init(void) {
    static int done;
    if (done) {
        return;
    }
    done = 1;
    size_t       l1, l2;
    const char * env = getenv("VLA_Q8_CACHE");
    unsigned     l1kb, l2kb;
    if (env && sscanf(env, "%u,%u", &l1kb, &l2kb) == 2) {
        l1 = (size_t) l1kb << 10;
        l2 = (size_t) l2kb << 10;
    } else {
        vla_read_caches(&l1, &l2);
    }
    const char * psum = getenv("VLA_Q8_PSUM");
    const int    priv = !(psum && strcmp(psum, "0") == 0);
    // wide gemm slices (vlax, 2026-11-08) by default; VLA_Q8_WIDE=0 = vlaw (ablation)
    const char * wide = getenv("VLA_Q8_WIDE");
    const int    wd   = !(wide && strcmp(wide, "0") == 0);
    vla_q8_set_cache(l1, l2);
    vla_q8_set_token_rule(2);
    vla_q8_set_psum_private(priv);
    vla_q8_set_wide(wd);
    // Q4_0 int16 accumulation (2026-11-08) by default; VLA_Q4_ACC16=0 = int32 accumulation (ablation)
    const char * a16 = getenv("VLA_Q4_ACC16");
    const int    acc = !(a16 && strcmp(a16, "0") == 0);
    vla_q4_set_acc16(acc);
    fprintf(stderr, "vla_q8: L1 %zu KiB, L2 share %zu KiB, token rule 2, private partial sums %s, wide slices %s, "
            "q4_0 int16 sums %s, weight scales %s\n", l1 >> 10, l2 >> 10, priv ? "on" : "off", wd ? "on" : "off",
            acc ? "on" : "off", vla_half() ? "fp16" : "fp32");
}

int vla_q8_ggml_supported(int64_t rows, int64_t k) {
    return vla_q8_0_supported(rows, k);
}

size_t vla_q8_ggml_repacked_size(int64_t rows, int64_t k) {
    return (size_t) (rows / VLA_ROWS) * (size_t) (k / QK8_0) * (vla_half() ? sizeof(vla_block_q8_0x64h) : sizeof(vla_block_q8_0x64));
}

size_t vla_q8_ggml_row_offset(int64_t row, int64_t k) {
    return vla_q8_ggml_repacked_size(row, k);
}

void vla_q8_ggml_repack(void * dst, const void * src, int64_t rows, int64_t k) {
    if (vla_half()) {
        vla_repack_q8_0_h((vla_block_q8_0x64h *) dst, (const block_q8_0 *) src, rows, k);
    } else {
        vla_repack_q8_0((vla_block_q8_0x64 *) dst, (const block_q8_0 *) src, rows, k);
    }
}

void vla_q8_ggml_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (vla_half() ? vla_gemm_q8_0_q8_0_blocked_h : vla_gemm_q8_0_q8_0_blocked)(n, s, bs, vx, vy, nr, nc);
}

void vla_q8_ggml_gemv(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (vla_half() ? vla_gemv_q8_0_q8_0_blocked_h : vla_gemv_q8_0_q8_0_blocked)(n, s, bs, vx, vy, nr, nc);
}

void vla_q8_ggml_repack_dot(void * dst, const void * src, int64_t rows, int64_t k) {
    vla_repack_q8_0_dot((vla_block_q8_0x64 *) dst, (const block_q8_0 *) src, rows, k);
}

void vla_q8_ggml_set_dot(int on) {
    vla_q8_set_dot(on);
}

size_t vla_q4_ggml_repacked_size(int64_t rows, int64_t k) {
    return (size_t) (rows / VLA_ROWS) * (size_t) (k / QK4_0) * (vla_half() ? sizeof(vla_block_q4_0x64h) : sizeof(vla_block_q4_0x64));
}

size_t vla_q4_ggml_row_offset(int64_t row, int64_t k) {
    return vla_q4_ggml_repacked_size(row, k);
}

void vla_q4_ggml_repack(void * dst, const void * src, int64_t rows, int64_t k) {
    if (vla_half()) {
        vla_repack_q4_0_h((vla_block_q4_0x64h *) dst, (const block_q4_0 *) src, rows, k);
    } else {
        vla_repack_q4_0((vla_block_q4_0x64 *) dst, (const block_q4_0 *) src, rows, k);
    }
}

void vla_q4_ggml_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (vla_half() ? vla_gemm_q4_0_q8_0_blocked_h : vla_gemm_q4_0_q8_0_blocked)(n, s, bs, vx, vy, nr, nc);
}

void vla_q4_ggml_gemv(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    (vla_half() ? vla_gemv_q4_0_q8_0_blocked_h : vla_gemv_q4_0_q8_0_blocked)(n, s, bs, vx, vy, nr, nc);
}


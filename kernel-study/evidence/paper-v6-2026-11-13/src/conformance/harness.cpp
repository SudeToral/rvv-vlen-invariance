// Contract conformance suite (2026-11-13): the kernel-level harness. A static riscv64 binary that runs each case of
// cases.txt through the FORK's kernels (static libs of a fork build, e.g. ~/build/vla-int-abl) and writes the raw
// outputs; conformance/compare.py compares them bit for bit with the scalar reference (cref.c).
// Matrix products, flash attention and RMSNorm go through ggml's CPU backend (graph compute: the real dispatch,
// conversion, chunking and threads); the dot products, the softmax and cvar are called directly (exported symbols).
// The mode is chosen by the environment as in llama.cpp: GGML_RVV_DET=1 (contract) or 0 (upstream order, the control),
// GGML_VLA_Q8=force|0.
// usage: harness CASES OUT.bin [KIND]     (KIND: run only that kind and write zeros for the others)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "conf_common.h"
void   ggml_vec_dot_f32(int n, float * s, size_t bs, const float * x, size_t bx, const float * y, size_t by, int nrc);
void   ggml_vec_dot_f16(int n, float * s, size_t bs, ggml_fp16_t * x, size_t bx, ggml_fp16_t * y, size_t by, int nrc);
double ggml_vec_soft_max_f32(const int n, float * y, const float * x, float max);
double ggml_vec_cvar_f32(const int n, float * y, const float * x, const float mean);
extern int ggml_rvv_det, ggml_rvv_seqk;
}

static ggml_backend_t             g_cpu;
static ggml_backend_buffer_type_t g_repack;
static int64_t                    g_repack_used, g_repack_plain;

// one graph node `o` built in context cg from tensors that already have data; returns its data as words
static void compute(ggml_context * cg, ggml_tensor * o, int nth, uint32_t * out, int64_t nw) {
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, g_cpu);
    ggml_backend_cpu_set_n_threads(g_cpu, nth);
    if (ggml_backend_graph_compute(g_cpu, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        exit(1);
    }
    if ((int64_t) ggml_nbytes(o) != nw * 4) {
        fprintf(stderr, "output size %zu, expected %lld words\n", ggml_nbytes(o), (long long) nw);
        exit(1);
    }
    ggml_backend_tensor_get(o, out, 0, ggml_nbytes(o));
    ggml_backend_buffer_free(bg);
}

static ggml_context * new_ctx(int tensors, bool graph) {
    ggml_init_params ip = { (size_t) tensors * ggml_tensor_overhead() + (graph ? ggml_graph_overhead() : 0), nullptr, true };
    return ggml_init(ip);
}

static void run_mul_mat(const conf_case & c, ggml_type wt, const void * wdata, size_t wbytes, const float * b,
                        int64_t rows, int64_t K, int64_t N, uint32_t * out, int64_t nw) {
    ggml_context * cw = new_ctx(4, false), *cx = new_ctx(4, false), *cg = new_ctx(16, true);
    ggml_tensor *  w  = ggml_new_tensor_2d(cw, wt, K, rows);
    ggml_tensor *  x  = ggml_new_tensor_2d(cx, GGML_TYPE_F32, K, N);
    ggml_backend_buffer_t bw = nullptr;
    if (wt == GGML_TYPE_Q8_0 && g_repack) {
        // as llama.cpp's loader: Q8_0 weights live in the repack buffer when the build has a kernel for them
        bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, g_repack);
        if (w->extra == nullptr) {
            ggml_backend_buffer_free(bw);
            ggml_free(cw);
            cw = new_ctx(4, false);
            w  = ggml_new_tensor_2d(cw, wt, K, rows);
            bw = nullptr;
            g_repack_plain++;
        } else {
            g_repack_used++;
        }
    }
    if (!bw) {
        bw = ggml_backend_alloc_ctx_tensors(cw, g_cpu);
    }
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, g_cpu);
    ggml_backend_tensor_set(w, wdata, 0, wbytes);
    ggml_backend_tensor_set(x, b, 0, (size_t) (K * N) * sizeof(float));
    compute(cg, ggml_mul_mat(cg, w, x), c.nth, out, nw);
    ggml_backend_buffer_free(bw);
    ggml_backend_buffer_free(bx);
    ggml_free(cg);
    ggml_free(cw);
    ggml_free(cx);
}

static void run_fa(const conf_case & c, uint32_t * out, int64_t nw) {
    const int64_t DK = c.p[0], DV = c.p[1], NQ = c.p[2], NKV = c.p[3], NH = c.p[4], NHKV = c.p[5];
    const bool has_mask = c.flavor / 10 != 0;
    std::vector<float>    Q(DK * NQ * NH);
    std::vector<uint16_t> Kt(DK * NKV * NHKV), Vt(DV * NKV * NHKV), mk(has_mask ? NQ * NKV : 0);
    conf_in_fa(&c, Q.data(), Kt.data(), Vt.data(), has_mask ? mk.data() : nullptr);
    ggml_context * cx = new_ctx(8, false), *cg = new_ctx(16, true);
    ggml_tensor *  q  = ggml_new_tensor_3d(cx, GGML_TYPE_F32, DK, NQ, NH);
    ggml_tensor *  k  = ggml_new_tensor_3d(cx, GGML_TYPE_F16, DK, NKV, NHKV);
    ggml_tensor *  v  = ggml_new_tensor_3d(cx, GGML_TYPE_F16, DV, NKV, NHKV);
    ggml_tensor *  m  = has_mask ? ggml_new_tensor_2d(cx, GGML_TYPE_F16, NKV, NQ) : nullptr;
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, g_cpu);
    ggml_backend_tensor_set(q, Q.data(), 0, Q.size() * 4);
    ggml_backend_tensor_set(k, Kt.data(), 0, Kt.size() * 2);
    ggml_backend_tensor_set(v, Vt.data(), 0, Vt.size() * 2);
    if (m) {
        ggml_backend_tensor_set(m, mk.data(), 0, mk.size() * 2);
    }
    const float scale = 1.0f / sqrtf((float) DK);
    compute(cg, ggml_flash_attn_ext(cg, q, k, v, m, scale, 0.0f, 0.0f), c.nth, out, nw);
    ggml_backend_buffer_free(bx);
    ggml_free(cg);
    ggml_free(cx);
}

static void run_rmsnorm(const conf_case & c, uint32_t * out, int64_t nw) {
    const int64_t n = c.p[0], rows = c.p[1];
    std::vector<float> X(n * rows);
    for (int64_t r = 0; r < rows; r++) conf_in_vec(&c, r, X.data() + r * n);
    ggml_context * cx = new_ctx(4, false), *cg = new_ctx(16, true);
    ggml_tensor *  x  = ggml_new_tensor_2d(cx, GGML_TYPE_F32, n, rows);
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, g_cpu);
    ggml_backend_tensor_set(x, X.data(), 0, X.size() * 4);
    compute(cg, ggml_rms_norm(cg, x, 1e-6f), c.nth, out, nw);
    ggml_backend_buffer_free(bx);
    ggml_free(cg);
    ggml_free(cx);
}

static void put_f64(uint32_t * out, double v) {
    uint64_t u;
    memcpy(&u, &v, 8);
    out[0] = (uint32_t) u;
    out[1] = (uint32_t) (u >> 32);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s CASES OUT.bin [KIND]\n", argv[0]);
        return 2;
    }
    const char * only = argc > 3 ? argv[3] : nullptr;
    FILE * fc = fopen(argv[1], "r"), *fo = fopen(argv[2], "wb");
    if (!fc || !fo) {
        perror("open");
        return 2;
    }
    g_cpu = ggml_backend_cpu_init();
    ggml_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_get_device(g_cpu);
    auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = get ? get(dev) : nullptr; b && *b; b++) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) g_repack = *b;
    }
    conf_case c;
    int64_t   idx = 0;
    while (conf_read_case(fc, &c)) {
        const int64_t         nw = conf_out_words(&c);
        std::vector<uint32_t> out(nw, 0);
        const int64_t *       p = c.p;
        if (only && strcmp(only, c.kind) != 0) {
            // zeros keep the file layout
        } else if (!strcmp(c.kind, "f16gemm")) {
            std::vector<uint16_t> A(p[0] * p[2]);
            std::vector<float>    B(p[1] * p[2]);
            conf_in_f16gemm(&c, A.data(), B.data());
            run_mul_mat(c, GGML_TYPE_F16, A.data(), A.size() * 2, B.data(), p[0], p[2], p[1], out.data(), nw);
        } else if (!strcmp(c.kind, "q8mm")) {
            std::vector<uint8_t> W(34 * p[0] * (p[1] / 32));
            std::vector<float>   X(p[2] * p[1]);
            conf_in_q8mm(&c, W.data(), X.data());
            run_mul_mat(c, GGML_TYPE_Q8_0, W.data(), W.size(), X.data(), p[0], p[1], p[2], out.data(), nw);
        } else if (!strcmp(c.kind, "f32mm")) {
            std::vector<float> A(p[0] * p[2]), B(p[1] * p[2]);
            conf_in_f32mm(&c, A.data(), B.data());
            run_mul_mat(c, GGML_TYPE_F32, A.data(), A.size() * 4, B.data(), p[0], p[2], p[1], out.data(), nw);
        } else if (!strcmp(c.kind, "fa")) {
            run_fa(c, out.data(), nw);
        } else if (!strcmp(c.kind, "dotf32")) {
            std::vector<float> x(p[0]), y(p[0]);
            for (int64_t r = 0; r < p[1]; r++) {
                conf_in_dotf32(&c, r, x.data(), y.data());
                float s = 0;
                ggml_vec_dot_f32((int) p[0], &s, 0, x.data(), 0, y.data(), 0, 1);
                out[r] = conf_f32_bits(s);
            }
        } else if (!strcmp(c.kind, "dotf16")) {
            std::vector<uint16_t> x(p[0]), y(p[0]);
            for (int64_t r = 0; r < p[1]; r++) {
                conf_in_dotf16(&c, r, x.data(), y.data());
                float s = 0;
                ggml_vec_dot_f16((int) p[0], &s, 0, x.data(), 0, y.data(), 0, 1);
                out[r] = conf_f32_bits(s);
            }
        } else if (!strcmp(c.kind, "softmax") || !strcmp(c.kind, "cvar")) {
            const int64_t      n = p[0];
            std::vector<float> x(n), y(n);
            for (int64_t r = 0; r < p[1]; r++) {
                conf_in_vec(&c, r, x.data());
                double sum;
                if (c.kind[0] == 's') {
                    float max = -INFINITY;
                    for (int64_t i = 0; i < n; i++) max = max > x[i] ? max : x[i];
                    sum = ggml_vec_soft_max_f32((int) n, y.data(), x.data(), max);
                } else {
                    sum = ggml_vec_cvar_f32((int) n, y.data(), x.data(), conf_in_scalar(&c, r));
                }
                memcpy(out.data() + r * (n + 2), y.data(), 4 * (size_t) n);
                put_f64(out.data() + r * (n + 2) + n, sum);
            }
        } else if (!strcmp(c.kind, "rmsnorm")) {
            run_rmsnorm(c, out.data(), nw);
        }
        if (fwrite(out.data(), 4, (size_t) nw, fo) != (size_t) nw) {
            perror("write");
            return 2;
        }
        idx++;
    }
    fclose(fo);
    fprintf(stderr, "harness: %lld cases, ggml_rvv_det=%d ggml_rvv_seqk=%d, Q8_0 weights repacked %lld / plain %lld\n",
            (long long) idx, ggml_rvv_det, ggml_rvv_seqk, (long long) g_repack_used, (long long) g_repack_plain);
    ggml_backend_free(g_cpu);
    return 0;
}

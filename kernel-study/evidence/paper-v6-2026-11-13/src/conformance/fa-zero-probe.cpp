// C-5 (2026-11-13): probe of a signed-zero corner in the tiled flash attention (see JOURNAL C-5 and NOTES.md).
// A query row that is fully masked in a KV tile still receives fma(+0, v, acc) from the tile's GEMM when another row
// of the same query tile is not masked there; with acc = -0 and v > 0 that turns -0 into +0. Whether the rows share
// a tile depends on the thread count and on the batch. Prints the output words of query 0 for three configurations.
// build (in the VM): see conformance/fa-zero-probe.sh
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_t g_cpu;

static void run(const char * name, int NQ, int NKV, int nth) {
    const int DK = 4, DV = 4;
    std::vector<float>    Q(DK * NQ, 0.0f);
    std::vector<uint16_t> K(DK * NKV, 0), V(DV * NKV, 0), M(NKV * NQ, 0);
    for (int q = 0; q < NQ; q++) Q[q * DK] = 1.0f;                 // score = 0.5 * K[kv][0]
    for (int kv = 1; kv < 64 && kv < NKV; kv++) K[kv * DK] = 0xda50;  // FP16 -202: score -101, weight about 1.4e-44
    for (int kv = 1; kv < 64 && kv < NKV; kv++) {
        for (int d = 0; d < DV; d++) V[kv * DV + d] = 0x8001;      // -2^-24: weight * v underflows to -0
    }
    if (NKV > 64) {
        for (int d = 0; d < DV; d++) V[64 * DV + d] = 0x3c00;      // +1.0 at the first position of the second tile
    }
    for (int q = 0; q < NQ; q++) {                                  // causal: query q sees kv <= NKV - NQ + q
        for (int kv = 0; kv < NKV; kv++) M[q * NKV + kv] = kv <= NKV - NQ + q ? 0 : 0xfc00;
    }
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   cx = ggml_init(ip), *cg = ggml_init(gp);
    ggml_tensor *    q  = ggml_new_tensor_3d(cx, GGML_TYPE_F32, DK, NQ, 1);
    ggml_tensor *    k  = ggml_new_tensor_3d(cx, GGML_TYPE_F16, DK, NKV, 1);
    ggml_tensor *    v  = ggml_new_tensor_3d(cx, GGML_TYPE_F16, DV, NKV, 1);
    ggml_tensor *    m  = ggml_new_tensor_2d(cx, GGML_TYPE_F16, NKV, NQ);
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, g_cpu);
    ggml_backend_tensor_set(q, Q.data(), 0, Q.size() * 4);
    ggml_backend_tensor_set(k, K.data(), 0, K.size() * 2);
    ggml_backend_tensor_set(v, V.data(), 0, V.size() * 2);
    ggml_backend_tensor_set(m, M.data(), 0, M.size() * 2);
    ggml_tensor * o  = ggml_flash_attn_ext(cg, q, k, v, m, 1.0f / sqrtf((float) DK), 0.0f, 0.0f);
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, g_cpu);
    ggml_backend_cpu_set_n_threads(g_cpu, nth);
    ggml_backend_graph_compute(g_cpu, gf);
    std::vector<uint32_t> out(DV * NQ);
    ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
    printf("%-34s query0:", name);
    for (int d = 0; d < DV; d++) printf(" %08x", out[d]);
    if (NQ > 1) {
        printf("   query1:");
        for (int d = 0; d < DV; d++) printf(" %08x", out[DV + d]);
    }
    printf("\n");
    ggml_backend_buffer_free(bg);
    ggml_backend_buffer_free(bx);
    ggml_free(cg);
    ggml_free(cx);
}

int main() {
    g_cpu = ggml_backend_cpu_init();
    ggml_cpu_init();
    run("(a) 2 queries, n_kv 65, 1 thread", 2, 65, 1);
    run("(b) 2 queries, n_kv 65, 2 threads", 2, 65, 2);
    run("(c) 1 query,   n_kv 64, 1 thread", 1, 64, 1);
    ggml_backend_free(g_cpu);
    return 0;
}

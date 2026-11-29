// Integration test (2026-11-07): one MUL_MAT through llama.cpp's CPU backend with the Q8_0 weights in the
// repack buffer (our kernel via the private fork) and the same weights in a plain CPU buffer (upstream
// vec_dot), compared bit by bit. Exercises the fork's dispatch, alloc size, row offsets, chunking, threads
// and the gemv tail (tokens % 4). Mismatches are attributed: the repack path quantizes activations of full
// 4-token groups with ggml_quantize_mat_q8_0_4x1 (scalar), vec_dot with quantize_row_q8_0 (RVV); the two
// may differ on exact ties (E5). A mismatch in a token whose quantized activations are identical is a FAIL.
// Since 2026-11-08 also strict: the output must equal vec_dot fed with the repack path's own activations.
// Build and run: vla-kernel/int-test.sh (inside the VM).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" void ggml_quantize_mat_q8_0_4x1(const float * x, void * vy, int64_t k);
extern "C" void ggml_quantize_mat_q8_0_4x4(const float * x, void * vy, int64_t k);

struct q8_block {
    uint16_t d;
    int8_t   qs[32];
};

// 1 if token t (in a full 4-token group) gets different Q8_0 activations from the two quantizers
static bool quant_differs(const float * x, int64_t k, int64_t t) {
    const int64_t g = t / 4, nb = k / 32;
    std::vector<uint8_t> a(nb * (8 + 128));
    ggml_quantize_mat_q8_0_4x1(x + g * 4 * k, a.data(), k);
    std::vector<q8_block> b(nb);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + t * k, b.data(), k);
    for (int64_t l = 0; l < nb; l++) {
        const uint8_t * blk = a.data() + l * 136;  // block_q8_0x4: 4 x fp16 scales, then qs[i*4 + t]
        uint16_t        d;
        memcpy(&d, blk + 2 * (t % 4), 2);
        if (d != b[l].d) return true;
        for (int i = 0; i < 32; i++) {
            if ((int8_t) blk[8 + i * 4 + t % 4] != b[l].qs[i]) return true;
        }
    }
    return false;
}

// strict check (review m4, 2026-11-08): the Q8_0 activations exactly as the repack path makes them (full 4-token
// groups: 4x1 quantizer, or 4x4 for the Zvqdotq mode GGML_VLA_Q8=dot with Q8_0 weights; remaining tokens: from_float),
// fed to upstream vec_dot row by row. The repack output must equal this bit for bit (no tie attribution needed).
static std::vector<float> vec_dot_same_acts(const std::vector<uint8_t> & wq, ggml_type wt, const float * x, int64_t rows,
                                            int64_t k, int64_t tokens) {
    const int64_t nb = k / 32, full = tokens - tokens % 4;
    const char * mode = getenv("GGML_VLA_Q8");
    const bool   x44  = mode && strcmp(mode, "dot") == 0 && wt == GGML_TYPE_Q8_0;
    std::vector<q8_block> act(tokens * nb);
    std::vector<uint8_t>  g(nb * 136);
    for (int64_t t0 = 0; t0 < full; t0 += 4) {
        (x44 ? ggml_quantize_mat_q8_0_4x4 : ggml_quantize_mat_q8_0_4x1)(x + t0 * k, g.data(), k);
        for (int64_t l = 0; l < nb; l++) {
            const uint8_t * blk = g.data() + l * 136;
            for (int t = 0; t < 4; t++) {
                q8_block & b = act[(t0 + t) * nb + l];
                memcpy(&b.d, blk + 2 * t, 2);
                for (int i = 0; i < 32; i++) b.qs[i] = (int8_t) blk[8 + (x44 ? (i / 4) * 16 + t * 4 + i % 4 : i * 4 + t)];
            }
        }
    }
    for (int64_t t = full; t < tokens; t++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + t * k, &act[t * nb], k);
    const auto         vd  = ggml_get_type_traits_cpu(wt)->vec_dot;
    const size_t       rsz = ggml_row_size(wt, k);
    std::vector<float> out(rows * tokens);
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) vd((int) k, &out[t * rows + r], 0, wq.data() + r * rsz, 0, &act[t * nb], 0, 1);
    }
    return out;
}

static int run_case(ggml_backend_t cpu, ggml_backend_buffer_type_t repack, int64_t rows, int64_t k, int64_t tokens,
                    int nth, uint32_t seed, ggml_type wt = GGML_TYPE_Q8_0) {
    std::mt19937                     rng(seed);
    std::normal_distribution<float>  nd(0.0f, 1.0f);
    std::vector<float>               wf(rows * k), xf(tokens * k);
    for (auto & v : wf) v = nd(rng) * 0.05f;
    for (auto & v : xf) v = nd(rng);
    std::vector<uint8_t> wq(ggml_row_size(wt, k) * rows);
    ggml_quantize_chunk(wt, wf.data(), wq.data(), 0, rows, k, nullptr);

    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context *   cr = ggml_init(ip);
    ggml_context *   cn = ggml_init(ip);
    ggml_tensor *    wr = ggml_new_tensor_2d(cr, wt, k, rows);
    ggml_tensor *    wn = ggml_new_tensor_2d(cn, wt, k, rows);
    ggml_tensor *    x  = ggml_new_tensor_2d(cn, GGML_TYPE_F32, k, tokens);
    ggml_backend_buffer_t br = ggml_backend_alloc_ctx_tensors_from_buft(cr, repack);
    ggml_backend_buffer_t bn = ggml_backend_alloc_ctx_tensors(cn, cpu);
    ggml_backend_tensor_set(wr, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(wn, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
    // repacked size of our layouts: FP16 scales (default since 2026-11-08) = the file size, 18 / 34 B per 32 values;
    // FP32 scales (VLA_Q8_SCALES=fp32) 20 / 36 B. Only the FP32 size tells our layout apart from a plain copy, so with
    // FP16 scales the routing evidence is the repack log of run-ppl.sh and an int-test run with VLA_Q8_SCALES=fp32.
    const char * sc   = getenv("VLA_Q8_SCALES");
    const bool   f32  = sc && strcmp(sc, "fp32") == 0;
    const size_t want = (size_t) rows * (k / 32) * (wt == GGML_TYPE_Q4_0 ? (f32 ? 20 : 18) : (f32 ? 36 : 34));
    const size_t got  = ggml_backend_buffer_get_size(br);

    ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   cg = ggml_init(gp);
    ggml_tensor *    o1 = ggml_mul_mat(cg, wr, x);
    ggml_tensor *    o2 = ggml_mul_mat(cg, wn, x);
    ggml_cgraph *    gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, o1);
    ggml_build_forward_expand(gf, o2);
    ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, cpu);
    ggml_backend_cpu_set_n_threads(cpu, nth);
    ggml_backend_graph_compute(cpu, gf);

    std::vector<float> r1(rows * tokens), r2(rows * tokens);
    ggml_backend_tensor_get(o1, r1.data(), 0, r1.size() * sizeof(float));
    ggml_backend_tensor_get(o2, r2.data(), 0, r2.size() * sizeof(float));
    const std::vector<float> r3 = vec_dot_same_acts(wq, wt, xf.data(), rows, k, tokens);
    int64_t strict = 0;
    for (int64_t i = 0; i < rows * tokens; i++) strict += memcmp(&r1[i], &r3[i], 4) != 0;
    int64_t mism = 0, unexplained = 0, tie_tokens = 0;
    double  maxrel = 0;
    std::vector<int> qd(tokens, -1);
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) {
            const float a = r1[t * rows + r], b = r2[t * rows + r];
            if (memcmp(&a, &b, 4) != 0) {
                mism++;
                maxrel = fmax(maxrel, fabs(a - b) / fmax(fabs(b), 1e-30));
                if (qd[t] < 0) {
                    const bool in_group = tokens > 3 && t < tokens - tokens % 4;
                    qd[t] = in_group && quant_differs(xf.data(), k, t);
                    tie_tokens += qd[t];
                }
                unexplained += !qd[t];
            }
        }
    }
    const bool ok = unexplained == 0 && strict == 0 && got >= want;
    printf("%s %s rows=%-5lld k=%-5lld tokens=%-4lld nth=%d  buffer %zu (want >= %zu)  mismatches=%lld (tie tokens %lld, "
           "unexplained %lld) max rel %.3g; vs vec_dot on the same activations %lld\n",
           ok ? "PASS" : "FAIL", ggml_type_name(wt), (long long) rows, (long long) k, (long long) tokens, nth, got, want, (long long) mism,
           (long long) tie_tokens, (long long) unexplained, maxrel, (long long) strict);
    ggml_backend_buffer_free(bg);
    ggml_backend_buffer_free(br);
    ggml_backend_buffer_free(bn);
    ggml_free(cg);
    ggml_free(cr);
    ggml_free(cn);
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    // "quick": one small case, for the runtime coverage check (E8: which kernel each configuration selects);
    // "quick4": the same with Q4_0 weights (2026-11-08, review M4)
    const bool quick  = argc > 1 && strcmp(argv[1], "quick") == 0;
    const bool quick4 = argc > 1 && strcmp(argv[1], "quick4") == 0;
    ggml_backend_t     cpu = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * b = get(dev); b && *b; b++) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) repack = *b;
    }
    if (!repack) {
        printf("FAIL: no CPU_REPACK buffer type\n");
        return 1;
    }
    if (quick || quick4) {
        const int fail = run_case(cpu, repack, 128, 896, 9, 1, 1, quick4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0);
        ggml_backend_free(cpu);
        return fail;
    }
    struct { int64_t rows, k; } shapes[] = { { 128, 896 }, { 896, 896 }, { 4864, 896 }, { 896, 4864 }, { 1536, 1536 },
                                             { 256, 1536 }, { 2048, 2048 }, { 2048, 8192 } };
    const int64_t toks[] = { 1, 2, 3, 4, 5, 9, 64, 130 };
    int fails = 0, n = 0;
    uint32_t seed = 1;
    for (auto s : shapes) {
        for (int64_t t : toks) {
            for (int nth : { 1, 4 }) {
                fails += run_case(cpu, repack, s.rows, s.k, t, nth, seed++);
                n++;
            }
        }
    }
    // Q4_0 weights (2026-11-08)
    for (auto s : shapes) {
        for (int64_t t : { 1, 4, 5, 9, 130 }) {
            for (int nth : { 1, 4 }) {
                fails += run_case(cpu, repack, s.rows, s.k, t, nth, seed++, GGML_TYPE_Q4_0);
                n++;
            }
        }
    }
    fails += run_case(cpu, repack, 896, 896, 512, 4, seed++);
    fails += run_case(cpu, repack, 1536, 8960, 132, 4, seed++);
    n += 2;
    printf("%s: %d/%d cases\n", fails ? "FAIL" : "PASS", n - fails, n);
    ggml_backend_free(cpu);
    return fails != 0;
}

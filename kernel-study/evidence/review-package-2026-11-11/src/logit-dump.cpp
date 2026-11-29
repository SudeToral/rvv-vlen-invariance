// Determinism probe (2026-11-09): run one prompt through llama.cpp and dump the raw FP32 logits of every prompt token
// and of N greedy decode steps, so two runs (different VLEN, n_ubatch, threads, kernels) can be compared bit by bit.
// With HASH=1 it also writes an FNV-1a hash of every graph node (ggml cb_eval), to find the first op that diverges.
// usage: logit-dump MODEL PROMPT_FILE OUT_DIR N_UBATCH N_THREADS N_GEN
// env: FA = -1 auto / 0 off / 1 on (default 0), HASH = 0/1 (default 0), N_CTX (default 512),
//      LOGITS = all (default: every prompt token) / last (only the last prompt token, as in normal prompt processing)
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct hash_state {
    FILE * f    = nullptr;
    int    call = 0;  // llama_decode call index
};

static uint64_t fnv1a(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static bool hash_cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (ask) return true;  // observe every node
    auto * hs = (hash_state *) ud;
    if (!ggml_is_contiguous(t)) {
        fprintf(hs->f, "%d\t%s\t%s\t%lld,%lld,%lld,%lld\tnoncontig\n", hs->call, t->name, ggml_op_desc(t),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
        return true;
    }
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    fprintf(hs->f, "%d\t%s\t%s\t%lld,%lld,%lld,%lld\t%016llx\n", hs->call, t->name, ggml_op_desc(t),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
            (unsigned long long) fnv1a(buf.data(), buf.size()));
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s MODEL PROMPT_FILE OUT_DIR N_UBATCH N_THREADS N_GEN\n", argv[0]);
        return 1;
    }
    const std::string out = argv[3];
    const int n_ubatch = atoi(argv[4]), n_threads = atoi(argv[5]), n_gen = atoi(argv[6]);
    const int fa       = getenv("FA") ? atoi(getenv("FA")) : 0;
    const bool hash    = getenv("HASH") && atoi(getenv("HASH")) != 0;
    const int n_ctx    = getenv("N_CTX") ? atoi(getenv("N_CTX")) : 512;
    const bool last    = getenv("LOGITS") && std::string(getenv("LOGITS")) == "last";

    std::ifstream pf(argv[2]);
    std::stringstream ss;
    ss << pf.rdbuf();
    const std::string text = ss.str();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model   = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab         = llama_vocab_n_tokens(vocab);

    hash_state hs;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = n_ubatch;
    cp.n_ubatch        = n_ubatch;
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = (llama_flash_attn_type) fa;
    if (hash) {
        hs.f = fopen((out + "/hashes.tsv").c_str(), "w");
        cp.cb_eval           = hash_cb;
        cp.cb_eval_user_data = &hs;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }

    std::vector<llama_token> toks(text.size() + 8);
    const int n_prompt = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
    if (n_prompt <= 0 || n_prompt + n_gen > n_ctx) { fprintf(stderr, "bad prompt length %d\n", n_prompt); return 1; }
    toks.resize(n_prompt);

    FILE * fl = fopen((out + "/logits.f32").c_str(), "wb");
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    // prompt: chunks of n_ubatch tokens, logits for every token
    for (int i0 = 0; i0 < n_prompt; i0 += n_ubatch) {
        const int n = std::min(n_ubatch, n_prompt - i0);
        batch.n_tokens = n;
        for (int j = 0; j < n; j++) {
            batch.token[j] = toks[i0 + j]; batch.pos[j] = i0 + j;
            batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0; batch.logits[j] = !last || i0 + j == n_prompt - 1;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at %d\n", i0); return 1; }
        hs.call++;
        for (int j = 0; j < n; j++) if (batch.logits[j]) fwrite(llama_get_logits_ith(ctx, j), sizeof(float), n_vocab, fl);
    }
    // greedy decode, one token per call
    std::vector<llama_token> gen;
    llama_token next = 0;
    {
        const float * l = llama_get_logits_ith(ctx, -1);
        for (int v = 1; v < n_vocab; v++) if (l[v] > l[next]) next = v;
    }
    for (int g = 0; g < n_gen; g++) {
        gen.push_back(next);
        batch.n_tokens = 1;
        batch.token[0] = next; batch.pos[0] = n_prompt + g;
        batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = 1;
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at gen %d\n", g); return 1; }
        hs.call++;
        const float * l = llama_get_logits_ith(ctx, 0);
        fwrite(l, sizeof(float), n_vocab, fl);
        next = 0;
        for (int v = 1; v < n_vocab; v++) if (l[v] > l[next]) next = v;
    }
    fclose(fl);

    FILE * ft = fopen((out + "/tokens.txt").c_str(), "w");
    fprintf(ft, "n_prompt %d n_gen %d n_vocab %d n_ubatch %d n_threads %d fa %d\nprompt", n_prompt, n_gen, n_vocab,
            n_ubatch, n_threads, fa);
    for (auto t : toks) fprintf(ft, " %d", t);
    fprintf(ft, "\ngen");
    for (auto t : gen) fprintf(ft, " %d", t);
    fprintf(ft, "\n");
    fclose(ft);
    if (hs.f) fclose(hs.f);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

// Determinism probe (2026-11-09): run one prompt through llama.cpp and dump the raw FP32 logits of every prompt token
// and of N greedy decode steps, so two runs (different VLEN, n_ubatch, threads, kernels) can be compared bit by bit.
// With HASH=1 it also writes an FNV-1a hash of every graph node (ggml cb_eval), to find the first op that diverges.
// With DUMP_LAYERS (2026-11-12, accuracy oracle (e)) it writes the inputs and output of every MUL_MAT, SOFT_MAX and
// FLASH_ATTN_EXT node of those layers in the llama_decode calls DUMP_CALLS to OUT_DIR/dump/ (raw rows + meta.tsv), so
// the host can recompute each op exactly (determinism/oracle.py). Without DUMP_LAYERS nothing changes.
// usage: logit-dump MODEL PROMPT_FILE OUT_DIR N_UBATCH N_THREADS N_GEN
// env: FA = -1 auto / 0 off / 1 on (default 0), HASH = 0/1 (default 0), N_CTX (default 512),
//      LOGITS = all (default: every prompt token) / last (only the last prompt token, as in normal prompt processing)
//      DUMP_LAYERS = comma list of layer indices, DUMP_CALLS = comma list of llama_decode call indices (default 0)
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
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
    // tensor dump for the accuracy oracle
    std::string      dump_dir;
    std::vector<int> dump_layers, dump_calls;
    FILE *           meta = nullptr;
    int              seq  = 0;
};

static std::vector<int> int_list(const char * s) {
    std::vector<int> v;
    if (!s) return v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(atoi(x.c_str()));
    return v;
}

static bool want_dump(const hash_state * hs, const ggml_tensor * t) {
    if (hs->dump_dir.empty()) return false;
    if (std::find(hs->dump_calls.begin(), hs->dump_calls.end(), hs->call) == hs->dump_calls.end()) return false;
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_SOFT_MAX && t->op != GGML_OP_FLASH_ATTN_EXT) return false;
    // the layer is the "-<il>" suffix of the node name; FLASH_ATTN_EXT nodes are not named per layer (llama-graph adds
    // them as fused nodes), so for them the layer is read from their Q input, e.g. "Qcur-11 (view) (permuted)", whose
    // "-<il>" is followed by the end of the name or a space
    const bool fa = t->op == GGML_OP_FLASH_ATTN_EXT;
    const std::string n = fa ? (t->src[0] ? t->src[0]->name : "") : t->name;
    for (int l : hs->dump_layers) {
        const std::string suf = "-" + std::to_string(l);
        if (fa) {
            if (n.compare(0, 5, "Qcur-") != 0) continue;
            const size_t e = 4 + suf.size();  // "Qcur" + "-<il>"
            if (n.compare(4, suf.size(), suf) == 0 && (n.size() == e || n[e] == ' ')) return true;
        } else if (n.size() > suf.size() && n.compare(n.size() - suf.size(), suf.size(), suf) == 0) {
            return true;
        }
    }
    return false;
}

// rows of t (row = ne[0] elements, possibly strided views) as one contiguous file; meta row per tensor
static void dump_tensor(hash_state * hs, const ggml_tensor * node, const ggml_tensor * t, const char * role) {
    const std::string file = std::to_string(hs->seq) + "-" + role + ".bin";
    const char * status = "ok";
    if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer)) status = "nohost";
    else if ((size_t) t->nb[0] != ggml_type_size(t->type)) status = "transposed";
    if (std::string(status) == "ok") {
        FILE * f = fopen((hs->dump_dir + "/" + file).c_str(), "wb");
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
            for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
                for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                    fwrite((const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], 1, row, f);
        fclose(f);
    }
    const float * op = (const float *) node->op_params;
    fprintf(hs->meta, "%d\t%d\t%s\t%s\t%s\t%s\t%s\t%lld,%lld,%lld,%lld\t%.9g,%.9g,%.9g\t%s\t%s\n", hs->seq, hs->call,
            node->name, ggml_op_desc(node), role, t->name, ggml_type_name(t->type), (long long) t->ne[0],
            (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], op[0], op[1], op[2], status, file.c_str());
}

static uint64_t fnv1a(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static bool hash_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * hs = (hash_state *) ud;
    if (ask) return hs->f || want_dump(hs, t);  // observe every node when hashing, else only the dumped ones
    if (want_dump(hs, t)) {
        dump_tensor(hs, t, t, "dst");
        static const char * roles[GGML_MAX_SRC] = { "src0", "src1", "src2", "src3", "src4", "src5", "src6", "src7", "src8", "src9" };
        for (int i = 0; i < GGML_MAX_SRC && t->src[i]; i++) dump_tensor(hs, t, t->src[i], roles[i]);
        hs->seq++;
    }
    if (!hs->f) return true;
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
    if (hash) hs.f = fopen((out + "/hashes.tsv").c_str(), "w");
    hs.dump_layers = int_list(getenv("DUMP_LAYERS"));
    if (!hs.dump_layers.empty()) {
        hs.dump_calls = int_list(getenv("DUMP_CALLS") ? getenv("DUMP_CALLS") : "0");
        hs.dump_dir   = out + "/dump";
        if (system(("mkdir -p '" + hs.dump_dir + "'").c_str()) != 0) { fprintf(stderr, "mkdir dump failed\n"); return 1; }
        hs.meta = fopen((hs.dump_dir + "/meta.tsv").c_str(), "w");
        fprintf(hs.meta, "seq\tcall\tnode\top\trole\ttensor\ttype\tne\top_params\tstatus\tfile\n");
    }
    if (hs.f || hs.meta) {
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
    if (hs.meta) fclose(hs.meta);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

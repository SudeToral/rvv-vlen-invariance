// Count user-mode instructions over one fixed, single-threaded decode window.
#include "llama.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <linux/perf_event.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void require_syscall(bool condition, const char * operation) {
    if (!condition) {
        std::perror(operation);
        std::exit(1);
    }
}

static int open_instructions() {
    perf_event_attr attr{};
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_INSTRUCTIONS;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    const int fd = syscall(SYS_perf_event_open, &attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC);
    require_syscall(fd >= 0, "perf_event_open(instructions:u)");
    return fd;
}

static void decode(llama_context * ctx, llama_token * tokens, int count) {
    auto batch = llama_batch_get_one(tokens, count);
    require(llama_decode(ctx, batch) == 0, "llama_decode failed");
    llama_synchronize(ctx);
}

int main(int argc, char ** argv) {
    const bool smoke = argc == 4 && std::strcmp(argv[3], "--smoke") == 0;
    require(argc == 3 || smoke, "usage: decode-instructions MODEL PROMPT [--smoke]");
    // Open early so unsupported or forbidden counters fail before model loading.
    const int fd = smoke ? -1 : open_instructions();

    std::ifstream input(argv[2]);
    require(input.good(), "Cannot read prompt");
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    require(!text.empty(), "Empty prompt");

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "Cannot load model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "Cannot create context");

    const auto * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> prompt(text.size() + 8);
    const int n_prompt = llama_tokenize(vocab, text.data(), text.size(),
                                       prompt.data(), prompt.size(), true, false);
    constexpr int warmup = 8;
    constexpr int measured = 64;
    require(n_prompt > 0 && n_prompt + warmup + measured <= 512, "Prompt exceeds context");
    require(llama_vocab_n_tokens(vocab) > 86, "Model vocabulary is too small");

    // Both builds consume the same IDs, independently of their output scores.
    std::array<llama_token, warmup + measured> tokens{};
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = 15 + i;
    }
    if (smoke) {
        decode(ctx, prompt.data(), 1);
        decode(ctx, tokens.data(), 1);
        std::puts("decode smoke passed");
    } else {
        for (int offset = 0; offset < n_prompt; offset += cp.n_batch) {
            decode(ctx, prompt.data() + offset, std::min(n_prompt - offset, int(cp.n_batch)));
        }
        for (int i = 0; i < warmup; ++i) {
            decode(ctx, &tokens[i], 1);
        }
        require_syscall(ioctl(fd, PERF_EVENT_IOC_ENABLE, 0) == 0, "enable instructions:u");
        for (int i = warmup; i < warmup + measured; ++i) {
            decode(ctx, &tokens[i], 1);
        }
        require_syscall(ioctl(fd, PERF_EVENT_IOC_DISABLE, 0) == 0, "disable instructions:u");
        std::array<uint64_t, 3> counts{};
        require_syscall(read(fd, counts.data(), sizeof(counts)) == sizeof(counts), "read instructions:u");
        std::printf("{\"instructions\":%" PRIu64 ",\"enabled_ns\":%" PRIu64
                    ",\"running_ns\":%" PRIu64 ",\"prompt_tokens\":%d,"
                    "\"warmup_steps\":%d,\"decode_steps\":%d}\n",
                    counts[0], counts[1], counts[2], n_prompt, warmup, measured);
        require(counts[0] > 0 && counts[1] > 0 && counts[1] == counts[2],
                "Instruction event did not count continuously");
        close(fd);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

// Activation quantization cost (2026-11-08, "whole MUL_MAT" count): quantizes TOKENS rows of K floats the way each
// llama.cpp path does, for the kcount plugin. repack = our path (full 4-token groups with ggml_quantize_mat_q8_0_4x1,
// remaining tokens with quantize_row_q8_0, as forward_mul_mat), vecdot = vec_dot path (quantize_row_q8_0 for every
// token), repack44 = the Zvqdotq mode (4x4 quantizer). Linked against the integration fork's libggml-cpu.a (upstream
// does not build the 4x1 quantizer without Zvfh). Prints a checksum so the work is not optimized away.
// usage: qcount repack|vecdot|repack44 K TOKENS
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ggml_cpu_init(void);
void quantize_row_q8_0(const float * x, void * y, int64_t k);
void ggml_quantize_mat_q8_0_4x1(const float * x, void * vy, int64_t k);
void ggml_quantize_mat_q8_0_4x4(const float * x, void * vy, int64_t k);

static uint32_t state = UINT32_C(0x19b4a73d);

static float random_float(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return ((int32_t) state / 2147483648.0f) * 3.0f;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: qcount repack|vecdot|repack44 K TOKENS\n");
        return 2;
    }
    const char *  mode = argv[1];
    const int64_t k = atoll(argv[2]), tokens = atoll(argv[3]);
    ggml_cpu_init();
    float *   x = malloc((size_t) (k * tokens) * sizeof(float));
    uint8_t * y = calloc((size_t) (k / 32 * 34 * tokens), 1);  // 34 B per block in every layout
    for (int64_t i = 0; i < k * tokens; i++) x[i] = random_float();
    const size_t row = (size_t) (k / 32 * 34);
    const int64_t full = strcmp(mode, "vecdot") == 0 ? 0 : tokens - tokens % 4;
    for (int64_t t = 0; t < full; t += 4) {
        (strcmp(mode, "repack44") == 0 ? ggml_quantize_mat_q8_0_4x4 : ggml_quantize_mat_q8_0_4x1)(x + t * k, y + t * row, k);
    }
    for (int64_t t = full; t < tokens; t++) quantize_row_q8_0(x + t * k, y + t * row, k);
    uint64_t sum = 0;
    for (size_t i = 0; i < row * (size_t) tokens; i++) sum = sum * 31 + y[i];
    printf("qcount mode=%s k=%" PRId64 " tokens=%" PRId64 " values=%" PRId64 " checksum=%016" PRIx64 "\n", mode, k, tokens,
           k * tokens, sum);
    free(x);
    free(y);
    return 0;
}

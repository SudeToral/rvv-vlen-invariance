// Self-test of the fuzzing QEMU (2026-11-12): prints vsetvl results for AVL around VLMAX and an unordered FP32 sum
// whose value depends on the reduction order. Expected at VLEN 128 (e32m1 VLMAX 4): vsetvl(5..7) = 4 stock,
// ceil(AVL/2) = 3, 3, 4 with RVV_FUZZ_VL=1; the vfredusum result changes with RVV_FUZZ_SEED.
#include <riscv_vector.h>
#include <stdio.h>

int main(void) {
    for (size_t avl = 3; avl <= 9; avl++) printf("vsetvl_e32m1(%zu) = %zu\n", avl, __riscv_vsetvl_e32m1(avl));
    const float x[4] = { 1e8f, 1.0f, -1e8f, 1.0f };
    size_t vl = __riscv_vsetvl_e32m1(4);
    vfloat32m1_t v = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    for (int r = 0; r < 4; r++) {
        printf("vfredusum = %g\n", __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(v, z, vl)));
    }
    printf("vfredosum = %g\n", __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(v, z, vl)));
    return 0;
}

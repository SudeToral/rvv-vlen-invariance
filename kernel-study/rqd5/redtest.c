// RQ-D5 check of the QEMU tree patch (2026-11-10): vfredusum / vfwredusum on inputs where the summation order
// changes the result. Stock QEMU 8.2: usum == osum (sequential). Patched QEMU: usum = vs1 + pairwise tree.
// Expected for x = {1e8, 1, -1e8, 1, 0...} (f32, vl 4): sequential ((((0+1e8)+1)-1e8)+1) = 1;
// pairwise (1e8+1) + (-1e8+1) = 1e8 + -1e8 = 0 (both 1e8+1 and -1e8+1 round back to +-1e8).
#include <riscv_vector.h>
#include <stdio.h>

int main(void) {
    float x[4] = {1e8f, 1.0f, -1e8f, 1.0f};
    size_t vl = __riscv_vsetvl_e32m1(4);
    vfloat32m1_t v = __riscv_vle32_v_f32m1(x, vl);
    vfloat32m1_t z = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    float u = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(v, z, vl));
    float o = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(v, z, vl));
    // widening: f32 -> f64 sum; {1, 2^-30, -1, 2^-30}... use values whose f64 sums still differ by order
    float y[4] = {1e30f, 1e14f, -1e30f, 1e14f};
    vfloat32m1_t w = __riscv_vle32_v_f32m1(y, vl);
    vfloat64m1_t z64 = __riscv_vfmv_s_f_f64m1(0.0, 1);
    double wu = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfwredusum_vs_f32m1_f64m1(w, z64, vl));
    double wo = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfwredosum_vs_f32m1_f64m1(w, z64, vl));
    printf("vfredusum %g vfredosum %g vfwredusum %g vfwredosum %g\n", u, o, wu, wo);
    return 0;
}

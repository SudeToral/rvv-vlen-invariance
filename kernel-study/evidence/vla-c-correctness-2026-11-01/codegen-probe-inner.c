// codegen probe: one slice x one block, three inner-loop variants
#include <riscv_vector.h>
#include <stdint.h>
#define ROWS 64
#define QK 32

// current vla_q8: vwmul i8->i16, vwadd.wv i16->i32, per value per token
void cur(const int8_t *b_qs, const int8_t *a_qs, size_t vl, int32_t *out) {
    vint32m2_t s0 = __riscv_vmv_v_x_i32m2(0, vl), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < QK; i++) {
        vint8mf2_t b = __riscv_vle8_v_i8mf2(b_qs + i * ROWS, vl);
        s0 = __riscv_vwadd_wv_i32m2(s0, __riscv_vwmul_vx_i16m1(b, a_qs[i*4+0], vl), vl);
        s1 = __riscv_vwadd_wv_i32m2(s1, __riscv_vwmul_vx_i16m1(b, a_qs[i*4+1], vl), vl);
        s2 = __riscv_vwadd_wv_i32m2(s2, __riscv_vwmul_vx_i16m1(b, a_qs[i*4+2], vl), vl);
        s3 = __riscv_vwadd_wv_i32m2(s3, __riscv_vwmul_vx_i16m1(b, a_qs[i*4+3], vl), vl);
    }
    __riscv_vse32_v_i32m2(out, s0, vl); __riscv_vse32_v_i32m2(out+64, s1, vl);
    __riscv_vse32_v_i32m2(out+128, s2, vl); __riscv_vse32_v_i32m2(out+192, s3, vl);
}

// idea A: pair two positions in int16 (vwmul + vwmacc i8->i16), widen once (needs a != -128)
void ideaA(const int8_t *b_qs, const int8_t *a_qs, size_t vl, int32_t *out) {
    vint32m2_t s0 = __riscv_vmv_v_x_i32m2(0, vl), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < QK; i += 2) {
        vint8mf2_t b0 = __riscv_vle8_v_i8mf2(b_qs + i * ROWS, vl);
        vint8mf2_t b1 = __riscv_vle8_v_i8mf2(b_qs + (i+1) * ROWS, vl);
        vint16m1_t p0 = __riscv_vwmacc_vx_i16m1(__riscv_vwmul_vx_i16m1(b0, a_qs[i*4+0], vl), a_qs[i*4+4], b1, vl);
        vint16m1_t p1 = __riscv_vwmacc_vx_i16m1(__riscv_vwmul_vx_i16m1(b0, a_qs[i*4+1], vl), a_qs[i*4+5], b1, vl);
        vint16m1_t p2 = __riscv_vwmacc_vx_i16m1(__riscv_vwmul_vx_i16m1(b0, a_qs[i*4+2], vl), a_qs[i*4+6], b1, vl);
        vint16m1_t p3 = __riscv_vwmacc_vx_i16m1(__riscv_vwmul_vx_i16m1(b0, a_qs[i*4+3], vl), a_qs[i*4+7], b1, vl);
        s0 = __riscv_vwadd_wv_i32m2(s0, p0, vl); s1 = __riscv_vwadd_wv_i32m2(s1, p1, vl);
        s2 = __riscv_vwadd_wv_i32m2(s2, p2, vl); s3 = __riscv_vwadd_wv_i32m2(s3, p3, vl);
    }
    __riscv_vse32_v_i32m2(out, s0, vl); __riscv_vse32_v_i32m2(out+64, s1, vl);
    __riscv_vse32_v_i32m2(out+128, s2, vl); __riscv_vse32_v_i32m2(out+192, s3, vl);
}

// idea C: sign-extend weights to int16 once (shared by 4 tokens), vwmacc i16->i32 per token
void ideaC(const int8_t *b_qs, const int8_t *a_qs, size_t vl, int32_t *out) {
    vint32m2_t s0 = __riscv_vmv_v_x_i32m2(0, vl), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < QK; i++) {
        vint16m1_t b = __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(b_qs + i * ROWS, vl), vl);
        s0 = __riscv_vwmacc_vx_i32m2(s0, a_qs[i*4+0], b, vl);
        s1 = __riscv_vwmacc_vx_i32m2(s1, a_qs[i*4+1], b, vl);
        s2 = __riscv_vwmacc_vx_i32m2(s2, a_qs[i*4+2], b, vl);
        s3 = __riscv_vwmacc_vx_i32m2(s3, a_qs[i*4+3], b, vl);
    }
    __riscv_vse32_v_i32m2(out, s0, vl); __riscv_vse32_v_i32m2(out+64, s1, vl);
    __riscv_vse32_v_i32m2(out+128, s2, vl); __riscv_vse32_v_i32m2(out+192, s3, vl);
}

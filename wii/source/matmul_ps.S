// Broadway (Gekko/750CL) paired-single matmul for int8 Q8 weights, group size 32.
// The 16-pair inner loop is fully unrolled; four accumulators hide FPU latency.
//
// void matmul_q8_ps(float *xout, const float *x, const int8_t *w, const float *ws, int n, int d)
//   xout[i] = sum_g ws[i*n/32+g] * sum_k w[i*n+g*32+k] * x[g*32+k]
// r3=xout r4=x r5=w r6=ws r7=n (multiple of 32) r8=d
// psq_l with GQR7 = signed int8 dequantizes two weights to a float pair in hardware;
// ps_madd does two multiply-adds per instruction. Only volatile f0-f13 are used.
    .text
    .align 2
    .globl matmul_q8_ps
    .type matmul_q8_ps, @function
matmul_q8_ps:
    cmpwi   8, 0
    beqlr
    // enable paired singles + quantized load/store (HID2 = SPR 920: LSQE|PSE)
    mfspr   0, 920
    oris    0, 0, 0xA000
    mtspr   920, 0
    isync
    // GQR7: load/store type s8, scale 0
    lis     0, 0x0006
    ori     0, 0, 0x0006
    mtspr   919, 0
    isync
    // zero constant in f13 via a small stack frame
    stwu    1, -16(1)
    li      0, 0
    stw     0, 8(1)
    stw     0, 12(1)
    psq_l   13, 8(1), 0, 0
    srwi    9, 7, 5          // groups per row
.Lrow:
    mr      10, 4            // x pointer
    mtctr   9
    ps_mr   12, 13           // row total = 0
.Lgrp:
    psq_l   0, 0(5), 0, 7
    psq_l   1, 0(10), 0, 0
    ps_mul  8, 0, 1
    psq_l   2, 2(5), 0, 7
    psq_l   3, 8(10), 0, 0
    ps_mul  9, 2, 3
    psq_l   4, 4(5), 0, 7
    psq_l   5, 16(10), 0, 0
    ps_mul  10, 4, 5
    psq_l   6, 6(5), 0, 7
    psq_l   7, 24(10), 0, 0
    ps_mul  11, 6, 7
    psq_l   0, 8(5), 0, 7
    psq_l   1, 32(10), 0, 0
    ps_madd 8, 0, 1, 8
    psq_l   2, 10(5), 0, 7
    psq_l   3, 40(10), 0, 0
    ps_madd 9, 2, 3, 9
    psq_l   4, 12(5), 0, 7
    psq_l   5, 48(10), 0, 0
    ps_madd 10, 4, 5, 10
    psq_l   6, 14(5), 0, 7
    psq_l   7, 56(10), 0, 0
    ps_madd 11, 6, 7, 11
    psq_l   0, 16(5), 0, 7
    psq_l   1, 64(10), 0, 0
    ps_madd 8, 0, 1, 8
    psq_l   2, 18(5), 0, 7
    psq_l   3, 72(10), 0, 0
    ps_madd 9, 2, 3, 9
    psq_l   4, 20(5), 0, 7
    psq_l   5, 80(10), 0, 0
    ps_madd 10, 4, 5, 10
    psq_l   6, 22(5), 0, 7
    psq_l   7, 88(10), 0, 0
    ps_madd 11, 6, 7, 11
    psq_l   0, 24(5), 0, 7
    psq_l   1, 96(10), 0, 0
    ps_madd 8, 0, 1, 8
    psq_l   2, 26(5), 0, 7
    psq_l   3, 104(10), 0, 0
    ps_madd 9, 2, 3, 9
    psq_l   4, 28(5), 0, 7
    psq_l   5, 112(10), 0, 0
    ps_madd 10, 4, 5, 10
    psq_l   6, 30(5), 0, 7
    psq_l   7, 120(10), 0, 0
    ps_madd 11, 6, 7, 11
    lfs     0, 0(6)          // group scale -> both halves
    ps_add  8, 8, 9
    ps_add  10, 10, 11
    addi    5, 5, 32
    addi    10, 10, 128
    ps_add  8, 8, 10
    addi    6, 6, 4
    ps_madd 12, 8, 0, 12
    bdnz    .Lgrp
    ps_sum0 12, 12, 12, 12   // ps0 = ps0 + ps1
    stfs    12, 0(3)
    addi    3, 3, 4
    addic.  8, 8, -1
    bne     .Lrow
    addi    1, 1, 16
    blr
    .size matmul_q8_ps, .-matmul_q8_ps

// void matmul_q8_ps_g4(float *xout, const float *x, const int8_t *w, const float *ws, int n, int d, int gs)
// Same as above for any group size that is a multiple of 4 (e.g. 52). r9 = gs.
// Inner loop: 4 weights per iteration, two accumulators.
    .align 2
    .globl matmul_q8_ps_g4
    .type matmul_q8_ps_g4, @function
matmul_q8_ps_g4:
    cmpwi   8, 0
    beqlr
    mfspr   0, 920
    oris    0, 0, 0xA000
    mtspr   920, 0
    isync
    lis     0, 0x0006
    ori     0, 0, 0x0006
    mtspr   919, 0
    isync
    stwu    1, -16(1)
    li      0, 0
    stw     0, 8(1)
    stw     0, 12(1)
    psq_l   13, 8(1), 0, 0
    divwu   12, 7, 9          // groups per row
    srwi    11, 9, 2          // 4-element steps per group
.Lg4row:
    mr      10, 4
    mr      7, 12
    ps_mr   12, 13
.Lg4grp:
    mtctr   11
    ps_mr   8, 13
    ps_mr   9, 13
.Lg4in:
    psq_l   0, 0(5), 0, 7
    psq_l   1, 0(10), 0, 0
    psq_l   2, 2(5), 0, 7
    psq_l   3, 8(10), 0, 0
    ps_madd 8, 0, 1, 8
    addi    5, 5, 4
    ps_madd 9, 2, 3, 9
    addi    10, 10, 16
    bdnz    .Lg4in
    lfs     0, 0(6)
    ps_add  8, 8, 9
    addi    6, 6, 4
    ps_madd 12, 8, 0, 12
    addic.  7, 7, -1
    bne     .Lg4grp
    ps_sum0 12, 12, 12, 12
    stfs    12, 0(3)
    addi    3, 3, 4
    addic.  8, 8, -1
    bne     .Lg4row
    addi    1, 1, 16
    blr
    .size matmul_q8_ps_g4, .-matmul_q8_ps_g4

// void matmul_q8_ps_x4(float *xout, const float *x, const int8_t *w, const float *ws, int n, int d, int gs)
// Four rows at a time (d must be a multiple of 4, gs a multiple of 4). Each x pair is loaded once and
// shared by four rows, so 16 weights cost 10 loads instead of 16, and the four independent row
// accumulators hide the FPU latency.
// r5/r10/r11/r12 = row weight pointers, r31 = x pointer, f8-f11 = group sums, f6/f7/f12/f13 = row totals
    .align 2
    .globl matmul_q8_ps_x4
    .type matmul_q8_ps_x4, @function
matmul_q8_ps_x4:
    srawi.  8, 8, 2           // blocks of 4 rows
    blelr
    mfspr   0, 920
    oris    0, 0, 0xA000
    mtspr   920, 0
    isync
    lis     0, 0x0006
    ori     0, 0, 0x0006
    mtspr   919, 0
    isync
    stwu    1, -48(1)
    stmw    26, 16(1)
    li      0, 0
    stw     0, 8(1)
    stw     0, 12(1)
    divwu   30, 7, 9          // groups per row
    srwi    9, 9, 2           // 4-column steps per group
    slwi    29, 30, 2         // bytes of scales per row
    slwi    28, 29, 1
    add     27, 28, 29
    addi    4, 4, -8          // pre-bias pointers for the update-form loads
    addi    5, 5, -2
.Lx4row:
    mr      31, 4
    add     10, 5, 7
    add     11, 10, 7
    add     12, 11, 7
    mr      26, 30
    psq_l   6, 8(1), 0, 0
    ps_mr   7, 6
    ps_mr   12, 6
    ps_mr   13, 6
.Lx4grp:
    psq_l   8, 8(1), 0, 0
    mtctr   9
    ps_mr   9, 8
    ps_mr   10, 8
    ps_mr   11, 8
.Lx4in:
    psq_lu  0, 8(31), 0, 0
    psq_lu  1, 2(5), 0, 7
    psq_lu  2, 2(10), 0, 7
    ps_madd 8, 0, 1, 8
    psq_lu  3, 2(11), 0, 7
    ps_madd 9, 0, 2, 9
    psq_lu  4, 2(12), 0, 7
    ps_madd 10, 0, 3, 10
    psq_lu  5, 8(31), 0, 0
    ps_madd 11, 0, 4, 11
    psq_lu  1, 2(5), 0, 7
    psq_lu  2, 2(10), 0, 7
    ps_madd 8, 5, 1, 8
    psq_lu  3, 2(11), 0, 7
    ps_madd 9, 5, 2, 9
    psq_lu  4, 2(12), 0, 7
    ps_madd 10, 5, 3, 10
    ps_madd 11, 5, 4, 11
    bdnz    .Lx4in
    lfs     1, 0(6)           // group scales of the four rows
    lfsx    2, 6, 29
    lfsx    3, 6, 28
    lfsx    4, 6, 27
    ps_madds0 6, 8, 1, 6
    ps_madds0 7, 9, 2, 7
    ps_madds0 12, 10, 3, 12
    ps_madds0 13, 11, 4, 13
    addi    6, 6, 4
    addic.  26, 26, -1
    bne     .Lx4grp
    ps_sum0 6, 6, 6, 6
    ps_sum0 7, 7, 7, 7
    ps_sum0 12, 12, 12, 12
    ps_sum0 13, 13, 13, 13
    stfs    6, 0(3)
    stfs    7, 4(3)
    stfs    12, 8(3)
    stfs    13, 12(3)
    addi    3, 3, 16
    mr      5, 12             // the end of row 3 is the start of the next block
    add     6, 6, 27
    addic.  8, 8, -1
    bne     .Lx4row
    lmw     26, 16(1)
    addi    1, 1, 48
    blr
    .size matmul_q8_ps_x4, .-matmul_q8_ps_x4

// void att_dot_ps(float *out, const float *q, const float *k, int stride_bytes, int hs, int count)
//   out[t] = dot(q, k + t*stride), hs even. Two timesteps at a time, then a possible last one.
    .align 2
    .globl att_dot_ps
    .type att_dot_ps, @function
att_dot_ps:
    stwu    1, -16(1)
    li      0, 0
    stw     0, 8(1)
    stw     0, 12(1)
    mfspr   0, 920
    oris    0, 0, 0xA000
    mtspr   920, 0
    isync
    psq_l   13, 8(1), 0, 0
    srwi    7, 7, 1           // pairs
    addi    4, 4, -8
    addi    5, 5, -8
    addi    3, 3, -4
.Ldot2:
    cmpwi   8, 2
    blt     .Ldot1
    mr      9, 4
    mr      10, 5
    add     11, 5, 6
    mtctr   7
    ps_mr   8, 13
    ps_mr   9, 13
.Ldot2in:
    psq_lu  0, 8(9), 0, 0
    psq_lu  1, 8(10), 0, 0
    psq_lu  2, 8(11), 0, 0
    ps_madd 8, 0, 1, 8
    ps_madd 9, 0, 2, 9
    bdnz    .Ldot2in
    ps_sum0 8, 8, 8, 8
    ps_sum0 9, 9, 9, 9
    stfsu   8, 4(3)
    stfsu   9, 4(3)
    add     5, 5, 6
    add     5, 5, 6
    addi    8, 8, -2
    b       .Ldot2
.Ldot1:
    cmpwi   8, 1
    blt     .Ldotend
    mtctr   7
    ps_mr   8, 13
.Ldot1in:
    psq_lu  0, 8(4), 0, 0
    psq_lu  1, 8(5), 0, 0
    ps_madd 8, 0, 1, 8
    bdnz    .Ldot1in
    ps_sum0 8, 8, 8, 8
    stfsu   8, 4(3)
.Ldotend:
    addi    1, 1, 16
    blr
    .size att_dot_ps, .-att_dot_ps

// void att_mix_ps(float *out, const float *a, const float *v, int stride_bytes, int hs, int count)
//   out[i] += sum_t a[t] * v[t*stride + i], hs even. Two timesteps per pass, then a possible last one.
    .align 2
    .globl att_mix_ps
    .type att_mix_ps, @function
att_mix_ps:
    mfspr   0, 920
    oris    0, 0, 0xA000
    mtspr   920, 0
    isync
    srwi    7, 7, 1
    addi    3, 3, -8
    addi    5, 5, -8
.Lmix2:
    cmpwi   8, 2
    blt     .Lmix1
    lfs     4, 0(4)
    lfs     5, 4(4)
    addi    4, 4, 8
    mr      9, 3
    mr      10, 5
    add     11, 5, 6
    mtctr   7
.Lmix2in:
    psq_l   0, 8(9), 0, 0
    psq_lu  1, 8(10), 0, 0
    psq_lu  2, 8(11), 0, 0
    ps_madds0 0, 1, 4, 0
    ps_madds0 0, 2, 5, 0
    psq_stu 0, 8(9), 0, 0
    bdnz    .Lmix2in
    add     5, 5, 6
    add     5, 5, 6
    addi    8, 8, -2
    b       .Lmix2
.Lmix1:
    cmpwi   8, 1
    bltlr
    lfs     4, 0(4)
    mtctr   7
.Lmix1in:
    psq_l   0, 8(3), 0, 0
    psq_lu  1, 8(5), 0, 0
    ps_madds0 0, 1, 4, 0
    psq_stu 0, 8(3), 0, 0
    bdnz    .Lmix1in
    blr
    .size att_mix_ps, .-att_mix_ps

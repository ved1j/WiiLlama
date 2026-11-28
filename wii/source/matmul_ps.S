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

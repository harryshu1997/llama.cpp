// Cheaper softmax for the fused attention kernel (experiment, 2026-12-11).  Needs HVX v79 or later (IEEE fp16 / f32 adds).
// Only Q6 intrinsics, so the same code runs in the kernel and in the simulator self-check (sim/softmax_check.c).
//
// Two rules learned from the self-check with the v79+ compilers (tools 19 and 21):
//   - constants are IEEE fp16, never raw qf16 bits: a raw qf16 constant can be re-read as IEEE (0x5082 became 36.1);
//   - nothing in qf format is rotated, stored, or carried from one loop pass to the next: sums are IEEE.
#ifndef FA_SOFTMAX_TILE_H
#define FA_SOFTMAX_TILE_H

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <stddef.h>

#if __HVX_ARCH__ < 79
#error "fa-softmax-tile.h needs HVX v79 or later"
#endif

#define FA_INLINE static inline __attribute__((always_inline))

// 2^x for x <= 0, x in qf16.  order 3 or 2: minimax polynomial on [-0.5, 0.5] (fit_exp2.py), fp16 coefficients.
// The hf -> int16 conversion truncates toward zero, so trunc(x - 0.5) is the nearest integer for x <= 0.
FA_INLINE HVX_Vector fa_exp2_qf16(HVX_Vector x_qf16, const int order) {
    const HVX_Vector zero_v = Q6_V_vzero();
    HVX_Vector k_v = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(x_qf16, Q6_Vh_vsplat_R(0x3800))));
    HVX_Vector f   = Q6_Vqf16_vsub_Vqf16Vhf(x_qf16, Q6_Vhf_equals_Vh(k_v));

    HVX_Vector y;
    if (order == 3) {
        y = Q6_Vqf16_vmpy_Vqf16Vhf(f, Q6_Vh_vsplat_R(0x2b10));   // 0.055171
        y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x33c3));   // 0.242611
        y = Q6_Vqf16_vmpy_Vqf16Vqf16(y, f);
        y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x398c));   // 0.693261
    } else {
        y = Q6_Vqf16_vmpy_Vqf16Vhf(f, Q6_Vh_vsplat_R(0x33a1));   // 0.238426
        y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x39a1));   // 0.703443
    }
    y = Q6_Vqf16_vmpy_Vqf16Vqf16(y, f);
    y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x3c00));       // 1.0

    // result = y * 2^k: add k to the exponent field; below the normal range -> 0 (same as hvx_exp2_hf)
    y                          = Q6_Vhf_equals_Vqf16(y);
    HVX_Vector y_exp           = Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y, 1), 11);
    y_exp                      = Q6_Vh_vadd_VhVh(k_v, y_exp);
    HVX_VectorPred q_underflow = Q6_Q_vcmp_gt_VhVh(zero_v, y_exp);
    y                          = Q6_Vh_vaslacc_VhVhR(y, k_v, 10);
    return Q6_V_vmux_QVV(q_underflow, zero_v, y);
}

// The integer exponential returns 2^FA_EXP2_UP times the weight: the row sums carry the same factor, the division by them takes it out,
// and weights down to 2^-15 of the row's largest one count (fp16 has no normal number below 2^-14; 5,280 keys have long tails).
#define FA_EXP2_UP 1

// 2^(s - m) for s <= m, IEEE fp16 in and out, integer arithmetic after one subtraction and one conversion:
// t = trunc(2048 * (s - m)), k = t >> 11, f = t & 2047, result = 2^k * 2^(f / 2048).  The 10-bit mantissa of
// 2^(f / 2048) is a fixed-point cubic (fit_exp2_int.py: at most 0.62 mantissa steps off) and the fp16 bits are assembled.
FA_INLINE HVX_Vector fa_exp2_int(HVX_Vector s, HVX_Vector m) {
    const HVX_Vector zero_v = Q6_V_vzero();
    HVX_Vector d = Q6_Vhf_vsub_VhfVhf(s, m);
    d            = Q6_Vuh_vmin_VuhVuh(d, Q6_Vh_vsplat_R(0xcbff));   // clamp at -15.99; below -15 the result is 0 anyway
    d            = Q6_Vh_vadd_VhVh(d, Q6_Vh_vsplat_R(0x2c00));      // times 2048: add 11 to the exponent field
    HVX_Vector t = Q6_Vh_equals_Vhf(d);                             // truncates toward zero, |t| < 32768
    HVX_Vector k = Q6_Vh_vasr_VhR(t, 11);
    HVX_Vector f = Q6_V_vand_VV(t, Q6_Vh_vsplat_R(0x07ff));
    HVX_Vector u = Q6_Vh_vasl_VhR(f, 4);
    HVX_Vector y = Q6_Vh_vmpy_VhVh_s1_rnd_sat(u, Q6_Vh_vsplat_R(0x04fa));
    y            = Q6_Vh_vadd_VhVh(y, Q6_Vh_vsplat_R(0x0e80));
    y            = Q6_Vh_vmpy_VhVh_s1_rnd_sat(y, u);
    y            = Q6_Vh_vadd_VhVh(y, Q6_Vh_vsplat_R(0x2c83));
    HVX_Vector g = Q6_Vh_vmpy_VhVh_s1_rnd_sat(y, f);                // mantissa, 0..1023
    HVX_Vector e = Q6_Vh_vadd_VhVh(k, Q6_Vh_vsplat_R(15 + FA_EXP2_UP));  // biased exponent
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(e, zero_v), Q6_Vh_vaslacc_VhVhR(g, e, 10), zero_v);
}

// Lanes lane_off and lane_off + 1 (lane_off even) of a 64-lane vector, repeated across the vector (even lanes = lane_off).
FA_INLINE HVX_Vector fa_pair_splat(HVX_Vector lanes, int lane_off) {
    return Q6_V_vsplat_R(Q6_R_vextract_VR(lanes, lane_off * 2));
}

// mode 2: order-3 qf16 exp2.  mode 3: order-2 qf16 exp2 (lossy).  mode 4: integer exp2.
// mode 5: mode 4 without the row sums (the matrix unit keeps them, variant 14; alone: timing ceiling, output wrong).
// mode 6: mode 5, and the scores of the row pair are read from the fast memory once (kept in a local buffer between the
// row-maximum pass and the exponential pass): a vector access to the fast memory costs about 6 cycles.
FA_INLINE HVX_Vector fa_p_tile(HVX_Vector s, HVX_Vector v_m, const int mode) {
    if (mode == 4 || mode == 5 || mode == 6) {
        return fa_exp2_int(s, v_m);
    }
    return fa_exp2_qf16(Q6_Vqf16_vsub_VhfVhf(s, v_m), mode == 3 ? 2 : 3);
}

// Softmax numerator for rows r and r+1 (r even) of one KV block, working directly in tile layout:
// one vector of a 32-column tile holds the two rows interleaved (even lanes = row r, odd lanes = row r+1),
// so nothing is unpacked into row buffers and nothing is packed back.
//   s, p     : first vector of the row pair in column tile 0 (S in, P out); column tile t is 16 vectors further
//   n_ct     : column tiles in this block; q_tail = valid lanes of the last one (4 bytes per column)
//   v_m_prev : running max of the two rows, alternating (even lanes = row r)
//   m_out    : max(m_prev, row max), alternating, hf
//   sum_out  : row sums of P, alternating, hf
// Row sums: f32 (modes 2, 4) or fp16 (mode 3, lossy).  mode 9: timing ceiling only (P = S; output wrong on purpose).
// Four tiles per pass: the four exp chains are independent, so the core can overlap them (one chain per pass was
// slower than the original loop, which handles two rows per pass).
FA_INLINE void fa_softmax_rowpair_tile(const HVX_Vector * s,
                                       HVX_Vector *       p,
                                       size_t             n_ct,
                                       HVX_VectorPred     q_tail,
                                       HVX_Vector         v_m_prev,
                                       HVX_Vector *       m_out,
                                       HVX_Vector *       sum_out,
                                       const int          mode) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one     = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);

    if (mode == 9) {
        for (size_t t = 0; t < n_ct; ++t) {
            p[t * 16] = s[t * 16];
        }
        *m_out   = v_m_prev;
        *sum_out = v_one;
        return;
    }

    // row max: lane-wise max over the tiles, then fold lanes at even distances so the two rows stay apart
    HVX_Vector       sbuf[64];
    const bool       keep   = mode == 6 && n_ct <= 64;
    const HVX_Vector s_last = s[(n_ct - 1) * 16];
    HVX_Vector       v_max  = Q6_V_vmux_QVV(q_tail, s_last, v_neg_inf);
    if (keep) {
        sbuf[n_ct - 1] = s_last;
        for (size_t t = 0; t + 1 < n_ct; ++t) {
            const HVX_Vector x = s[t * 16];
            sbuf[t]            = x;
            v_max              = Q6_Vhf_vmax_VhfVhf(v_max, x);
        }
    } else {
        for (size_t t = 0; t + 1 < n_ct; ++t) {
            v_max = Q6_Vhf_vmax_VhfVhf(v_max, s[t * 16]);
        }
    }
#define FA_S(t_) (keep ? sbuf[t_] : s[(t_) * 16])
    for (int sh = 64; sh >= 4; sh >>= 1) {
        v_max = Q6_Vhf_vmax_VhfVhf(v_max, Q6_V_vror_VR(v_max, sh));
    }
    const HVX_Vector v_m = Q6_Vhf_vmax_VhfVhf(v_m_prev, v_max);
    *m_out               = v_m;

    HVX_Vector sum_e = v_zero, sum_o = v_zero;  // f32: even lanes of P (row r), odd lanes (row r+1)
    HVX_Vector sum16 = v_zero;                  // fp16, mode 3
    size_t     t     = 0;
    for (; t + 4 < n_ct; t += 4) {              // never reaches the last tile
        const HVX_Vector p0 = fa_p_tile(FA_S(t + 0), v_m, mode);
        const HVX_Vector p1 = fa_p_tile(FA_S(t + 1), v_m, mode);
        const HVX_Vector p2 = fa_p_tile(FA_S(t + 2), v_m, mode);
        const HVX_Vector p3 = fa_p_tile(FA_S(t + 3), v_m, mode);
        p[(t + 0) * 16]     = p0;
        p[(t + 1) * 16]     = p1;
        p[(t + 2) * 16]     = p2;
        p[(t + 3) * 16]     = p3;
        if (mode == 3) {
            sum16 = Q6_Vhf_vadd_VhfVhf(sum16, Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vadd_VhfVhf(p0, p1), Q6_Vhf_vadd_VhfVhf(p2, p3)));
        } else if (mode != 5 && mode != 6) {
            // widening multiply by 1.0: lo = even lanes (row r), hi = odd lanes (row r+1)
            const HVX_VectorPair w0 = Q6_Wsf_vmpy_VhfVhf(p0, v_one), w1 = Q6_Wsf_vmpy_VhfVhf(p1, v_one);
            const HVX_VectorPair w2 = Q6_Wsf_vmpy_VhfVhf(p2, v_one), w3 = Q6_Wsf_vmpy_VhfVhf(p3, v_one);
            sum_e = Q6_Vsf_vadd_VsfVsf(sum_e, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w0), Q6_V_lo_W(w1)),
                                                                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w2), Q6_V_lo_W(w3))));
            sum_o = Q6_Vsf_vadd_VsfVsf(sum_o, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w0), Q6_V_hi_W(w1)),
                                                                Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(w2), Q6_V_hi_W(w3))));
        }
    }
    for (; t < n_ct; ++t) {                     // the remaining 1 to 4 tiles; the last one has the tail lanes cleared
        HVX_Vector pv = fa_p_tile(FA_S(t), v_m, mode);
        if (t + 1 == n_ct) {
            pv = Q6_V_vmux_QVV(q_tail, pv, v_zero);
        }
        p[t * 16] = pv;
        if (mode == 3) {
            sum16 = Q6_Vhf_vadd_VhfVhf(sum16, pv);
        } else if (mode != 5 && mode != 6) {
            const HVX_VectorPair w = Q6_Wsf_vmpy_VhfVhf(pv, v_one);
            sum_e                  = Q6_Vsf_vadd_VsfVsf(sum_e, Q6_V_lo_W(w));
            sum_o                  = Q6_Vsf_vadd_VsfVsf(sum_o, Q6_V_hi_W(w));
        }
    }

    // fold the lanes at even distances (rows stay apart)
#undef FA_S
    if (mode == 5 || mode == 6) {
        *sum_out = v_one;
        return;
    }
    if (mode == 3) {
        for (int sh = 64; sh >= 4; sh >>= 1) {
            sum16 = Q6_Vhf_vadd_VhfVhf(sum16, Q6_V_vror_VR(sum16, sh));
        }
        *sum_out = sum16;
    } else {
        for (int sh = 64; sh >= 4; sh >>= 1) {
            sum_e = Q6_Vsf_vadd_VsfVsf(sum_e, Q6_V_vror_VR(sum_e, sh));
            sum_o = Q6_Vsf_vadd_VsfVsf(sum_o, Q6_V_vror_VR(sum_o, sh));
        }
        // f32 -> fp16, even lanes from sum_e: same idiom as hvx_vec_f32_to_f16_shuff in hvx-base.h
#if __HVX_ARCH__ >= 81
        *sum_out = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_equals_Vsf(sum_o), Q6_Vqf32_equals_Vsf(sum_e)));
#else
        *sum_out = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(sum_o, v_zero), Q6_Vqf32_vadd_VsfVsf(sum_e, v_zero)));
#endif
    }
}

// Strip-major softmax numerator (experiment 2026-12-14, variants 18-22): grp row pairs (4, 8 or 16) of one row tile at a
// time. Both passes walk the column tiles in address order and touch grp neighbouring vectors in each, where the
// row-pair loop above touches one vector per tile, 2 KB apart. The grp row maxima stay in registers between the passes.
//   s, p   : first vector of the group in column tile 0 (S in, P out)
//   m_prev : running maxima of the grp row pairs, each alternating (even lanes = even row);  m_out: the new maxima
// mode 5: integer exp2, no row sums (the matrix unit keeps them).  mode 9: timing ceiling (P = S, output wrong on purpose).
// mode 8: timing probe, the maxima pass and then P = S.
// mode 4 (grp 4 only): mode 5 with the row sums kept here, in f32, one widening multiply and two adds per P vector;
//   sum_out: the grp row-pair sums, each alternating (even lanes = even row), fp16.
// mode 7 (grp 4 only): as mode 4 with the sums in fp16, one add per P vector (26 adds deep per lane, then 5 folds).
FA_INLINE void fa_softmax_strip_tile(const HVX_Vector * restrict s,
                                     HVX_Vector * restrict       p,
                                     size_t                      n_ct,
                                     HVX_VectorPred              q_tail,
                                     const HVX_Vector *          m_prev,
                                     HVX_Vector *                m_out,
                                     HVX_Vector *                sum_out,
                                     const int                   grp,
                                     const int                   mode) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one     = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector       se[4]     = { v_zero, v_zero, v_zero, v_zero }, so[4] = { v_zero, v_zero, v_zero, v_zero };  // f32 lane sums, even / odd rows
    HVX_Vector       sh[4]     = { v_zero, v_zero, v_zero, v_zero };                                             // mode 7: fp16 lane sums
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);

    if (mode == 11) {  // timing probe: mode 10 with the sums kept in qf16 between the adds (one conversion less per vector)
        HVX_Vector       c     = v_zero;
        const HVX_Vector c_inc = Q6_Vh_vsplat_R(1);
        HVX_Vector       aq[4];
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            aq[j] = Q6_Vqf16_vadd_VhfVhf(v_zero, v_zero);
        }
        for (size_t t = 0; t < n_ct; ++t) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                aq[j] = Q6_Vqf16_vadd_Vqf16Vhf(aq[j], fa_exp2_int(Q6_V_vxor_VV(m_prev[j], c), m_prev[j]));
            }
            c = Q6_Vh_vadd_VhVh(c, c_inc);
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            m_out[j]   = m_prev[j];
            sum_out[j] = Q6_Vhf_equals_Vqf16(aq[j]);
        }
        return;
    }
    if (mode == 12) {  // timing probe: mode 10 with eight exponentials per step (two column tiles)
        HVX_Vector       c     = v_zero;
        const HVX_Vector c_one = Q6_Vh_vsplat_R(1), c_two = Q6_Vh_vsplat_R(2);
        for (size_t t = 0; t < n_ct; t += 2) {
            const HVX_Vector c1 = Q6_Vh_vadd_VhVh(c, c_one);
            HVX_Vector       e[8];
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                e[j]     = fa_exp2_int(Q6_V_vxor_VV(m_prev[j], c), m_prev[j]);
                e[j + 4] = fa_exp2_int(Q6_V_vxor_VV(m_prev[j], c1), m_prev[j]);
            }
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                sh[j] = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vadd_VhfVhf(sh[j], e[j]), e[j + 4]);
            }
            c = Q6_Vh_vadd_VhVh(c, c_two);
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            m_out[j]   = m_prev[j];
            sum_out[j] = sh[j];
        }
        return;
    }
    if (mode == 10) {  // timing probe: the exponentials and the sums of a strip on register values, no score read, no P written
        HVX_Vector       c     = v_zero;
        const HVX_Vector c_inc = Q6_Vh_vsplat_R(1);
        for (size_t t = 0; t < n_ct; ++t) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                sh[j] = Q6_Vhf_vadd_VhfVhf(sh[j], fa_exp2_int(Q6_V_vxor_VV(m_prev[j], c), m_prev[j]));
            }
            c = Q6_Vh_vadd_VhVh(c, c_inc);
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            m_out[j]   = m_prev[j];
            sum_out[j] = sh[j];
        }
        return;
    }
    if (mode == 9) {
        for (size_t t = 0; t < n_ct; ++t) {
#pragma clang loop unroll(full)
            for (int j = 0; j < grp; ++j) {
                p[t * 16 + j] = Q6_V_vxor_VV(s[t * 16 + j], v_zero);  // keeps the compiler from calling memcpy
            }
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < grp; ++j) {
            m_out[j] = m_prev[j];
        }
        return;
    }

    HVX_Vector               mx[16];
    const HVX_Vector * const sl = s + (n_ct - 1) * 16;  // last tile: its tail lanes do not count
#pragma clang loop unroll(full)
    for (int j = 0; j < grp; ++j) {
        mx[j] = Q6_V_vmux_QVV(q_tail, sl[j], v_neg_inf);
    }
    for (size_t t = 0; t + 1 < n_ct; ++t) {
        const HVX_Vector * const st = s + t * 16;
#pragma clang loop unroll(full)
        for (int j = 0; j < grp; ++j) {
            mx[j] = Q6_Vhf_vmax_VhfVhf(mx[j], st[j]);
        }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < grp; ++j) {
        HVX_Vector v = mx[j];
        for (int sh = 64; sh >= 4; sh >>= 1) {  // fold lanes at even distances so the two rows stay apart
            v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, sh));
        }
        mx[j]    = Q6_Vhf_vmax_VhfVhf(m_prev[j], v);
        m_out[j] = mx[j];
    }

    if (mode == 8) {  // timing probe: the row maxima, then P = S (output wrong on purpose)
        for (size_t t = 0; t < n_ct; ++t) {
#pragma clang loop unroll(full)
            for (int j = 0; j < grp; ++j) {
                p[t * 16 + j] = Q6_V_vxor_VV(s[t * 16 + j], v_zero);
            }
        }
        return;
    }

    for (size_t t = 0; t + 1 < n_ct; ++t) {
        const HVX_Vector * const st = s + t * 16;
        HVX_Vector * const       pt = p + t * 16;
#pragma clang loop unroll(full)
        for (int j = 0; j < grp; j += 4) {      // four independent exp chains per step, as in the row-pair loop
            const HVX_Vector p0 = fa_exp2_int(st[j + 0], mx[j + 0]);
            const HVX_Vector p1 = fa_exp2_int(st[j + 1], mx[j + 1]);
            const HVX_Vector p2 = fa_exp2_int(st[j + 2], mx[j + 2]);
            const HVX_Vector p3 = fa_exp2_int(st[j + 3], mx[j + 3]);
            pt[j + 0]           = p0;
            pt[j + 1]           = p1;
            pt[j + 2]           = p2;
            pt[j + 3]           = p3;
            if (mode == 4 && grp == 4) {
                // widening multiply by 1.0: lo = even lanes (even row), hi = odd lanes
                const HVX_VectorPair w0 = Q6_Wsf_vmpy_VhfVhf(p0, v_one), w1 = Q6_Wsf_vmpy_VhfVhf(p1, v_one);
                const HVX_VectorPair w2 = Q6_Wsf_vmpy_VhfVhf(p2, v_one), w3 = Q6_Wsf_vmpy_VhfVhf(p3, v_one);
                se[0] = Q6_Vsf_vadd_VsfVsf(se[0], Q6_V_lo_W(w0)), so[0] = Q6_Vsf_vadd_VsfVsf(so[0], Q6_V_hi_W(w0));
                se[1] = Q6_Vsf_vadd_VsfVsf(se[1], Q6_V_lo_W(w1)), so[1] = Q6_Vsf_vadd_VsfVsf(so[1], Q6_V_hi_W(w1));
                se[2] = Q6_Vsf_vadd_VsfVsf(se[2], Q6_V_lo_W(w2)), so[2] = Q6_Vsf_vadd_VsfVsf(so[2], Q6_V_hi_W(w2));
                se[3] = Q6_Vsf_vadd_VsfVsf(se[3], Q6_V_lo_W(w3)), so[3] = Q6_Vsf_vadd_VsfVsf(so[3], Q6_V_hi_W(w3));
            } else if (mode == 7 && grp == 4) {
                sh[0] = Q6_Vhf_vadd_VhfVhf(sh[0], p0), sh[1] = Q6_Vhf_vadd_VhfVhf(sh[1], p1);
                sh[2] = Q6_Vhf_vadd_VhfVhf(sh[2], p2), sh[3] = Q6_Vhf_vadd_VhfVhf(sh[3], p3);
            }
        }
    }
    HVX_Vector * const pl = p + (n_ct - 1) * 16;
#pragma clang loop unroll(full)
    for (int j = 0; j < grp; ++j) {
        const HVX_Vector pv = Q6_V_vmux_QVV(q_tail, fa_exp2_int(sl[j], mx[j]), v_zero);
        pl[j]               = pv;
        if (mode == 7 && grp == 4) {
            HVX_Vector t = Q6_Vhf_vadd_VhfVhf(sh[j], pv);
            for (int r = 64; r >= 4; r >>= 1) {  // steps of two lanes: even lanes end with the even row's total, odd with the odd row's
                t = Q6_Vhf_vadd_VhfVhf(t, Q6_V_vror_VR(t, r));
            }
            sum_out[j] = t;
        }
        if (mode == 4 && grp == 4) {
            const HVX_VectorPair w = Q6_Wsf_vmpy_VhfVhf(pv, v_one);
            HVX_Vector           e = Q6_Vsf_vadd_VsfVsf(se[j], Q6_V_lo_W(w)), o = Q6_Vsf_vadd_VsfVsf(so[j], Q6_V_hi_W(w));
            for (int sh = 64; sh >= 4; sh >>= 1) {  // every lane ends up with the row's total
                e = Q6_Vsf_vadd_VsfVsf(e, Q6_V_vror_VR(e, sh));
                o = Q6_Vsf_vadd_VsfVsf(o, Q6_V_vror_VR(o, sh));
            }
#if __HVX_ARCH__ >= 81
            sum_out[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_equals_Vsf(o), Q6_Vqf32_equals_Vsf(e)));
#else
            sum_out[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(o, v_zero), Q6_Vqf32_vadd_VsfVsf(e, v_zero)));
#endif
        }
    }
}

#endif

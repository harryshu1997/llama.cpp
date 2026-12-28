// wm-conv.h: a 3 x 3 convolution on the matrix unit (wm-linear.h, layout bit 2048 alone), for the decoders of the world models.
//   dst [n, W * H] = conv(x), zero border, stride 1; x holds kt pictures (oldest first), so kt = 3 is a causal 3 x 3 x 3
//   convolution for one output picture and kt = 1 a plain 3 x 3 one
// Pictures are F16 in tile order, one matrix row per pixel: x [c, kt * W * H], W a multiple of 32. The weights are the matrix
// of the same product after an explicit unfold: F16 in tile order [kt * 9 * c, n], inputs ordered (picture, dy, dx, channel).
// op params: [1] W, [2] H, [3] kt, [4] 1, 2 = the fast algorithms below, [5] steps fused with them, [11] output channels per pass over the picture.
//
// Nothing is unfolded in memory. A row or a picture up or down is another tile address; only a step to the left or right
// moves pixels inside a tile, so fast memory holds every input tile three times (shifted by -1, 0, +1 pixels). A ring of
// WC_R picture rows slides down the picture: rows y - 1 .. y + 1 are read by the matrix unit, y + 2 is being shifted by the
// vector threads, y + 3 is on its way from memory. The weights (0.5 - 2.7 MB per pass) stay in fast memory for the pass.
// shortcut: the direct form has no fused steps; W a multiple of 32 (44 x 80 pictures need padding); add when a decoder is wired up.
#ifndef WM_CONV_H
#define WM_CONV_H

#include <stdatomic.h>

#define WC_R 5

typedef struct {
    __fp16 *       c;
    const __fp16 * a[3];  // the ring rows of dy = -1, 0, +1; NULL outside the picture (zeros add nothing)
    const __fp16 * b;
    const __fp16 * scales;
    uint32_t       wt, kt, nt, run;  // row tiles per picture row, pictures, output column tiles, input tiles per (picture, dy)
} wc_job_t;

static void wc_job_fn(void * data) {
    const wc_job_t * job = (const wc_job_t *) data;
    const uint32_t   wt = job->wt, kt = job->kt, nt = job->nt, run = job->run;
    const uint64_t   t0 = hex_get_cycles();
    Q6_bias_mxmem2_A((void *) job->scales);
    for (uint32_t i = 0; i < wt; ++i) {
        for (uint32_t j = 0; j < nt; ++j) {
            Q6_mxclracc_hf();
            const __fp16 * w = job->b + (size_t) j * kt * 3 * run * WM_ELMS;
            for (uint32_t t = 0; t < kt; ++t) {
                for (uint32_t dy = 0; dy < 3; ++dy, w += (size_t) run * WM_ELMS) {
                    if (!job->a[dy]) {
                        continue;
                    }
                    const __fp16 * a = job->a[dy] + (size_t) (t * wt + i) * run * WM_ELMS;
                    for (uint32_t k = 0, kb; k < run; k += kb) {
                        kb                   = hex_smin(run - k, 32);
                        const uint32_t range = 2048u * kb - 1;
                        Q6_activation_hf_mxmem_RR_deep((unsigned int) (a + (size_t) k * WM_ELMS), range);
                        Q6_weight_hf_mxmem_RR((unsigned int) (w + (size_t) k * WM_ELMS), range);
                    }
                }
            }
            Q6_mxmem_AR_after_hf(job->c + ((size_t) i * nt + j) * WM_ELMS, 0);
        }
    }
    g_wm_ph[1] += hex_get_cycles() - t0;
}

// One ring row, [picture][row tile][shift][channel tile]: the tiles shifted by one pixel to both sides from the middle ones.
// Vector j of a tile holds rows (pixels) 2 j and 2 j + 1 as the halves of its words, so a shift takes the upper halves of one
// vector and the lower halves of the next; the left neighbours of pixels 2 j + 2, 2 j + 3 are the right neighbours of 2 j, 2 j + 1.
typedef struct {
    HVX_Vector * a;
    uint32_t     wt, kt, ct;
} wc_shift_t;

static void wc_shift_fn(unsigned int n, unsigned int i, void * data) {
    const wc_shift_t * s    = (const wc_shift_t *) data;
    const uint32_t     ct = s->ct, wt = s->wt, all = s->kt * wt * ct;
    const size_t       step = (size_t) 3 * ct * 16;  // vectors from one row tile to the next
    for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
        const uint32_t     c = u % ct, x = u / ct % wt;
        HVX_Vector *       l = s->a + (size_t) (u / ct) * step + (size_t) c * 16, * r = l + (size_t) 2 * ct * 16;
        const HVX_Vector * m = l + (size_t) ct * 16;
        HVX_Vector         prev = x ? m[15 - (ptrdiff_t) step] : Q6_V_vzero();
        for (int j = 0; j < 16; ++j) {
            const HVX_Vector v = Q6_V_vor_VV(Q6_Vw_vasl_VwR(m[j], 16), Q6_Vuw_vlsr_VuwR(prev, 16));
            l[j] = v;
            if (j) {
                r[j - 1] = v;
            }
            prev = m[j];
        }
        r[15] = Q6_V_vor_VV(Q6_Vw_vasl_VwR(x + 1 < wt ? m[step] : Q6_V_vzero(), 16), Q6_Vuw_vlsr_VuwR(prev, 16));
    }
}

// The same convolution with half the products (op param [4] = 1): the fast algorithm F(4,3) along the picture row only. Rows and
// pictures cost nothing as addresses, so they stay direct; along the row the direct kernel has to write shifted copies anyway,
// and six sums per four pixels are fewer vectors than three copies. Exact in real arithmetic; in fp16 the sums and the
// products are rounded once more (research_dev/wm/README.md, step 23). For d = pixels -1 .. 4 around a block of four:
//   v0 = 4 d0 - 5 d2 + d4        v1, v2 = (d4 - 4 d2) +- (d3 - 4 d1)      v3, v4 = (d4 - d2) +- 2 (d3 - d1)      v5 = 4 d1 - 5 d3 + d5
//   y0 = m0 + (m1 + m2) + (m3 + m4)   y1 = (m1 - m2) + 2 (m3 - m4)   y2 = (m1 + m2) + 4 (m3 + m4)   y3 = (m1 - m2) + 8 (m3 - m4) + m5
// One matrix row = one block of four pixels, so a tile covers 128 pixels (shortcut: widths that are no multiple of 128 fill
// the last tile partly: 320 pixels cost 384). Weights: F16 in tile order [6 * kt * 3 * c, n], transformed by the caller,
// inputs ordered (point, dy, picture, channel). Fast memory: WX_R rows of sums, two raw rows, products, results.
// op param [4] = 2: two output pictures at once (x holds 4 pictures, dst 2) and the fast algorithm F(2,3) along time as well, a
// third of the products. A video decoder makes its pictures in groups, so the pair is there. Time sums of pictures p0 .. p3:
//   e0 = p0 - p2   e1 = p1 + p2   e2 = p2 - p1   e3 = p3 - p1;   first picture q0 + q1 + q2, second q1 - q2 + q3
// Weights [6 * 4 * 3 * c, n], inputs ordered (point along the row, time sum, dy, channel).
//
// Fused steps of a decoder's residual block (op param [5], only with the fast forms), so that they need no pass over memory of
// their own: RMS norm over the channels of a pixel times gamma + SiLU on the input, bias and residual on the output.
//   1  the new pictures (the last 1 or 2 of x) come raw from src[3]; norm and SiLU run on them in fast memory, once, and the
//      result is written into x: the next output channels and the next pictures read it there (the decoder's picture cache)
//   2  every picture of x is raw and goes through norm and SiLU on the way in, nothing is written back (needs nc = n)
//   4  bias        8  dst += the last source (same shape)
// src[2] = F16 [c + n]: gamma of the c inputs, bias of the n outputs (read with any of 1, 2, 4).
#define WX_R 4

static const uint16_t wx_silu[3][64] __attribute__((aligned(128))) = {  // a, b, c: research_dev/wm/silu_table.py
    { 0x0000, 0x0000, 0xb20a, 0x0000, 0xb44e, 0x0000, 0xb461, 0x0000, 0xb3a1, 0x0000, 0xb212, 0x0000, 0xb08e, 0x0000, 0xae91, 0x0000,
      0xac9b, 0x0000, 0xaa54, 0x0000, 0xa849, 0x0000, 0xa5bb, 0x0000, 0xa399, 0x0000, 0xa0ff, 0x0000, 0x9e88, 0x0000, 0x9c3f, 0x0000 },
    { 0xb400, 0x0000, 0xb030, 0x0000, 0xa8c8, 0x0000, 0x2507, 0x0000, 0x29bb, 0x0000, 0x2a53, 0x0000, 0x29a0, 0x0000, 0x2880, 0x0000,
      0x26c1, 0x0000, 0x24de, 0x0000, 0x22d2, 0x0000, 0x20af, 0x0000, 0x1e57, 0x0000, 0x1c3e, 0x0000, 0x199f, 0x0000, 0x1765, 0x0000 },
    { 0x2bf7, 0x0000, 0x2b08, 0x0000, 0x28d6, 0x0000, 0x2507, 0x0000, 0x1e8a, 0x0000, 0x93ed, 0x0000, 0x9c16, 0x0000, 0x9cb2, 0x0000,
      0x9c31, 0x0000, 0x9aae, 0x0000, 0x98ff, 0x0000, 0x972f, 0x0000, 0x9507, 0x0000, 0x92e5, 0x0000, 0x90aa, 0x0000, 0x8e3c, 0x0000 },
};

#define WX_EACH(n) _Pragma("clang loop unroll(full)") for (int j = 0; j < (n); ++j)

// Norm and SiLU of vectors 8 g .. 8 g + 7 (rows 16 g .. 16 g + 15) of one row tile, in place:
//   t = x * gamma / rms(x over the channels);  SiLU(t) = max(t, 0) + a[i] + d (b[i] + d c[i]), i = round(2 |t|), d = 2 |t| - i
static inline void wx_act_rows(HVX_Vector * t, uint32_t ct, uint32_t g, const HVX_Vector * gamma, HVX_Vector inv) {
    HVX_Vector s[16], k[8];
    WX_EACH(16) s[j] = Q6_V_vzero();
    t += 8 * g;
    for (uint32_t c = 0; c < ct; ++c) {
        HVX_VectorPair q[8];
        WX_EACH(8) q[j] = Q6_Wqf32_vmpy_VhfVhf(t[c * 16 + j], t[c * 16 + j]);  // low half: the even row, high half: the odd one
        WX_EACH(8) s[2 * j]     = Q6_Vqf32_vadd_Vqf32Vqf32(s[2 * j], Q6_V_lo_W(q[j]));
        WX_EACH(8) s[2 * j + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(s[2 * j + 1], Q6_V_hi_W(q[j]));
    }
    // 16 rows of 32 values to 16 sums side by side (twice in the vector)
#define WX_FOLD(n, step)                                                                    \
    WX_EACH(n) {                                                                            \
        const HVX_VectorPair q = Q6_W_vshuff_VVR(s[2 * j + 1], s[2 * j], step);             \
        s[j]                   = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q), Q6_V_hi_W(q));      \
    }
    WX_FOLD(8, 4)
    WX_FOLD(4, 8)
    WX_FOLD(2, 16)
    WX_FOLD(1, 32)
#undef WX_FOLD
    s[0] = Q6_Vqf32_vadd_Vqf32Vqf32(s[0], Q6_V_vror_VR(s[0], 64));
    // y = 1 / rms: two Newton steps from the usual first guess (5e-6), fp16 needs no third
    const HVX_Vector m = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(s[0]), inv), hvx_vec_splat_f32(1e-7f)));
    const HVX_Vector zero = Q6_V_vzero(), h = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(m, hvx_vec_splat_f32(0.5f)), zero);
    HVX_Vector       y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(RSQRT_CONST), Q6_Vw_vasr_VwR(m, 1));
    WX_EACH(2) {
        const HVX_Vector y2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(y, y), zero);
        const HVX_Vector e  = Q6_Vqf32_vsub_VsfVsf(hvx_vec_splat_f32(1.5f), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(h, y2)));
        y                   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, Q6_Vsf_equals_Vqf32(e)));
    }
    y = Q6_Vqf32_vadd_VsfVsf(y, zero);
    // a vector of (row, row + 1) factors for each of the 8 vectors
    HVX_Vector w = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(y, y)));
    w            = Q6_V_lo_W(Q6_W_vshuff_VVR(w, w, -4));
    s[0]         = Q6_V_lo_W(Q6_W_vshuff_VVR(w, w, -4));
#define WX_SPREAD(n, to, from)                                                              \
    WX_EACH(n) {                                                                            \
        const HVX_VectorPair q = Q6_W_vshuff_VVR(from[j], from[j], -4);                     \
        to[2 * j] = Q6_V_lo_W(q), to[2 * j + 1] = Q6_V_hi_W(q);                             \
    }
    HVX_Vector s2[2], s4[4];
    WX_SPREAD(1, s2, s)
    WX_SPREAD(2, s4, s2)
    WX_SPREAD(4, k, s4)
#undef WX_SPREAD

    const HVX_Vector ta = *(const HVX_Vector *) wx_silu[0], tb = *(const HVX_Vector *) wx_silu[1], tc = *(const HVX_Vector *) wx_silu[2];
    const HVX_Vector mag = Q6_Vh_vsplat_R(0x7fff), top = Q6_Vh_vsplat_R(0x4780), two = Q6_Vh_vsplat_R(0x4000), half = Q6_Vh_vsplat_R(0x3800);
    for (uint32_t v = 0; v < 2 * ct; ++v) {  // half a group of vectors at a time
        const uint32_t   c = v / 2, f = v % 2 * 4;
        const HVX_Vector g_ = gamma[c];
        HVX_Vector       x[4], u[4], i[4], e[4];
        // Stage by stage over four vectors: written vector by vector, every step waited for the one before it (3x slower).
        WX_EACH(4) x[j] = Q6_Vqf16_vmpy_VhfVhf(t[c * 16 + f + j], k[f + j]);
        WX_EACH(4) x[j] = Q6_Vqf16_vmpy_Vqf16Vhf(x[j], g_);
        WX_EACH(4) x[j] = Q6_Vhf_equals_Vqf16(x[j]);
        WX_EACH(4) u[j] = Q6_V_vand_VV(x[j], mag);
        WX_EACH(4) u[j] = Q6_Vhf_vmin_VhfVhf(u[j], top);
        WX_EACH(4) u[j] = Q6_Vqf16_vmpy_VhfVhf(u[j], two);
        WX_EACH(4) i[j] = Q6_Vqf16_vadd_Vqf16Vhf(u[j], half);
        WX_EACH(4) i[j] = Q6_Vhf_equals_Vqf16(i[j]);
        WX_EACH(4) i[j] = Q6_Vh_equals_Vhf(i[j]);
        WX_EACH(4) e[j] = Q6_Vhf_equals_Vh(i[j]);
        WX_EACH(4) u[j] = Q6_Vqf16_vsub_Vqf16Vhf(u[j], e[j]);
        WX_EACH(4) e[j] = Q6_Vqf16_vmpy_Vqf16Vhf(u[j], Q6_V_lo_W(Q6_Wh_vlut16_VbVhR(i[j], tc, 0)));
        WX_EACH(4) e[j] = Q6_Vqf16_vadd_Vqf16Vhf(e[j], Q6_V_lo_W(Q6_Wh_vlut16_VbVhR(i[j], tb, 0)));
        WX_EACH(4) e[j] = Q6_Vqf16_vmpy_Vqf16Vqf16(u[j], e[j]);
        WX_EACH(4) e[j] = Q6_Vqf16_vadd_Vqf16Vhf(e[j], Q6_V_lo_W(Q6_Wh_vlut16_VbVhR(i[j], ta, 0)));
        WX_EACH(4) x[j] = Q6_Vhf_vmax_VhfVhf(x[j], zero);
        WX_EACH(4) e[j] = Q6_Vqf16_vadd_Vqf16Vhf(e[j], x[j]);
        WX_EACH(4) t[c * 16 + f + j] = Q6_Vhf_equals_Vqf16(e[j]);
    }
}

typedef struct {
    const HVX_Vector * raw;   // [picture][row tile][channel tile], NULL = no input row this time
    HVX_Vector *       sums;  // [point][block tile][picture][channel tile]; pair: [point][time sum][block tile][channel tile]
    const HVX_Vector * prod;  // [point][block tile][output tile], pair: [point][time sum][block tile][output tile]; NULL = no output row
    HVX_Vector *       out;   // [picture][row tile][output tile]
    uint32_t           wt, wb, kt, ct, nt;
    bool               pair, res;    // res: out holds the residual, the results are added to it
    HVX_Vector *       act;          // [picture][row tile][channel tile] norm and SiLU in place, NULL = none
    uint32_t           n_act;        // pictures in act
    const HVX_Vector * gamma, * bias;  // per channel tile, a value twice in a row
    atomic_uint        n_done;         // threads through with their share of act: the sums read neighbour tiles
    void (*after_act)(void *);         // run once on the calling thread then
    void *             after_arg;
} wx_vec_t;

static void wx_vec_fn(unsigned int n, unsigned int i, void * data) {
    wx_vec_t *       a  = (wx_vec_t *) data;
    const uint32_t   wt = a->wt, ct = a->ct, nt = a->nt;
    const HVX_Vector c2 = Q6_Vh_vsplat_R(0x4000), c4 = Q6_Vh_vsplat_R(0x4400), c8 = Q6_Vh_vsplat_R(0x4800);
#define QA(x, y) Q6_Vqf16_vadd_Vqf16Vqf16(x, y)
#define QS(x, y) Q6_Vqf16_vsub_Vqf16Vqf16(x, y)
#define HA(x, y) Q6_Vqf16_vadd_VhfVhf(x, y)
#define HS(x, y) Q6_Vqf16_vsub_VhfVhf(x, y)
#define HF(x)    Q6_Vhf_equals_Vqf16(x)
#define MQ(x, c) Q6_Vqf16_vmpy_Vqf16Vhf(x, c)
    // the sums along the row of one tile: C(M(v)) = vector v of the tile, PREV / NEXT = last / first vector of its neighbours.
    // Two blocks of vectors (j) side by side, stage by stage, as in wx_act_rows.
#define WX_SUMS(M, C, PREV, NEXT, o, ps)                                                                                    \
    do {                                                                                                                    \
        HVX_Vector a_[10];  /* [0] = the vector before the half tile, [1 + v] */                                            \
        a_[8] = PREV, a_[9] = C(M(0));                                                                                      \
        _Pragma("clang loop unroll(full)") for (int h = 0; h < 2; ++h) {                                                    \
            HVX_Vector d0[2], d1[2], d2[2], d3[2], d4[2], d5[2], p[2], q[2], r[2], t[2], y[2], z[2];                        \
            a_[0] = a_[8], a_[1] = a_[9];                                                                                   \
            WX_EACH(7) a_[2 + j] = M(8 * h + 1 + j);                                                                        \
            WX_EACH(7) a_[2 + j] = C(a_[2 + j]);                                                                            \
            a_[9] = h ? NEXT : C(M(8));                                                                                     \
            WX_EACH(2) d0[j] = Q6_Vh_vshuffo_VhVh(a_[4 * j + 2], a_[4 * j]);                                                \
            WX_EACH(2) d1[j] = Q6_Vh_vshuffe_VhVh(a_[4 * j + 3], a_[4 * j + 1]);                                            \
            WX_EACH(2) d2[j] = Q6_Vh_vshuffo_VhVh(a_[4 * j + 3], a_[4 * j + 1]);                                            \
            WX_EACH(2) d3[j] = Q6_Vh_vshuffe_VhVh(a_[4 * j + 4], a_[4 * j + 2]);                                            \
            WX_EACH(2) d4[j] = Q6_Vh_vshuffo_VhVh(a_[4 * j + 4], a_[4 * j + 2]);                                            \
            WX_EACH(2) d5[j] = Q6_Vh_vshuffe_VhVh(a_[4 * j + 5], a_[4 * j + 3]);                                            \
            WX_EACH(2) r[j] = HS(d4[j], d2[j]);                                                                             \
            WX_EACH(2) t[j] = HS(d3[j], d1[j]);                                                                             \
            WX_EACH(2) y[j] = HS(d0[j], d2[j]);                                                                             \
            WX_EACH(2) p[j] = Q6_Vqf16_vmpy_VhfVhf(d2[j], m4);                                                              \
            WX_EACH(2) q[j] = Q6_Vqf16_vmpy_VhfVhf(d1[j], m4);                                                              \
            WX_EACH(2) z[j] = HS(d1[j], d3[j]);                                                                             \
            WX_EACH(2) d5[j] = HS(d5[j], d3[j]);                                                                            \
            WX_EACH(2) t[j] = MQ(t[j], c2);                                                                                 \
            WX_EACH(2) y[j] = MQ(y[j], c4);                                                                                 \
            WX_EACH(2) p[j] = Q6_Vqf16_vadd_Vqf16Vhf(p[j], d4[j]);                                                          \
            WX_EACH(2) q[j] = Q6_Vqf16_vadd_Vqf16Vhf(q[j], d3[j]);                                                          \
            WX_EACH(2) z[j] = MQ(z[j], c4);                                                                                 \
            WX_EACH(2) y[j] = QA(y[j], r[j]);                                                                               \
            WX_EACH(2) d1[j] = QA(p[j], q[j]);                                                                              \
            WX_EACH(2) d2[j] = QS(p[j], q[j]);                                                                              \
            WX_EACH(2) d3[j] = QA(r[j], t[j]);                                                                              \
            WX_EACH(2) d4[j] = QS(r[j], t[j]);                                                                              \
            WX_EACH(2) z[j] = QA(z[j], d5[j]);                                                                              \
            WX_EACH(2) (o)[2 * h + j] = HF(y[j]);                                                                           \
            WX_EACH(2) (o)[ps + 2 * h + j] = HF(d1[j]);                                                                     \
            WX_EACH(2) (o)[2 * ps + 2 * h + j] = HF(d2[j]);                                                                 \
            WX_EACH(2) (o)[3 * ps + 2 * h + j] = HF(d3[j]);                                                                 \
            WX_EACH(2) (o)[4 * ps + 2 * h + j] = HF(d4[j]);                                                                 \
            WX_EACH(2) (o)[5 * ps + 2 * h + j] = HF(z[j]);                                                                  \
        }                                                                                                                   \
    } while (0)
    // four pixel pairs times two blocks: the results of one tile from the six products C(M(point, j))
#define PUT(y, old) (a->res ? HF(HA(y, old)) : (y))
#define WX_RESULTS(M, C, o)                                                                                                 \
    do {                                                                                                                    \
        _Pragma("clang loop unroll(full)") for (int h = 0; h < 4; h += 2) {                                                 \
            HVX_Vector m0[2], m1[2], m2[2], m3[2], m4_[2], m5[2], p[2], q[2], r[2], t[2];                                   \
            WX_EACH(2) m0[j] = M(0, h + j);                                                                                 \
            WX_EACH(2) m1[j] = M(1, h + j);                                                                                 \
            WX_EACH(2) m2[j] = M(2, h + j);                                                                                 \
            WX_EACH(2) m3[j] = M(3, h + j);                                                                                 \
            WX_EACH(2) m4_[j] = M(4, h + j);                                                                                \
            WX_EACH(2) m5[j] = M(5, h + j);                                                                                 \
            WX_EACH(2) m0[j] = C(m0[j]);                                                                                    \
            WX_EACH(2) m1[j] = C(m1[j]);                                                                                    \
            WX_EACH(2) m2[j] = C(m2[j]);                                                                                    \
            WX_EACH(2) m3[j] = C(m3[j]);                                                                                    \
            WX_EACH(2) m4_[j] = C(m4_[j]);                                                                                  \
            WX_EACH(2) m5[j] = C(m5[j]);                                                                                    \
            WX_EACH(2) m1[j] = HA(m1[j], bias);  /* the bias reaches every y once */                                        \
            WX_EACH(2) q[j] = HA(m3[j], m4_[j]);                                                                            \
            WX_EACH(2) t[j] = HS(m3[j], m4_[j]);                                                                            \
            WX_EACH(2) p[j] = Q6_Vqf16_vadd_Vqf16Vhf(m1[j], m2[j]);                                                         \
            WX_EACH(2) r[j] = Q6_Vqf16_vsub_Vqf16Vhf(m1[j], m2[j]);                                                         \
            WX_EACH(2) m1[j] = MQ(t[j], c2);                                                                                \
            WX_EACH(2) m2[j] = MQ(q[j], c4);                                                                                \
            WX_EACH(2) m3[j] = MQ(t[j], c8);                                                                                \
            WX_EACH(2) q[j] = QA(p[j], q[j]);                                                                               \
            WX_EACH(2) m1[j] = QA(r[j], m1[j]);                                                                             \
            WX_EACH(2) m2[j] = QA(p[j], m2[j]);                                                                             \
            WX_EACH(2) m3[j] = QA(r[j], m3[j]);                                                                             \
            WX_EACH(2) m0[j] = Q6_Vqf16_vadd_Vqf16Vhf(q[j], m0[j]);                                                         \
            WX_EACH(2) m3[j] = Q6_Vqf16_vadd_Vqf16Vhf(m3[j], m5[j]);                                                        \
            WX_EACH(2) m0[j] = HF(m0[j]);                                                                                   \
            WX_EACH(2) m1[j] = HF(m1[j]);                                                                                   \
            WX_EACH(2) m2[j] = HF(m2[j]);                                                                                   \
            WX_EACH(2) m3[j] = HF(m3[j]);                                                                                   \
            WX_EACH(2) (o)[4 * (h + j)]     = PUT(Q6_Vh_vshuffe_VhVh(m1[j], m0[j]), (o)[4 * (h + j)]);                      \
            WX_EACH(2) (o)[4 * (h + j) + 1] = PUT(Q6_Vh_vshuffe_VhVh(m3[j], m2[j]), (o)[4 * (h + j) + 1]);                  \
            WX_EACH(2) (o)[4 * (h + j) + 2] = PUT(Q6_Vh_vshuffo_VhVh(m1[j], m0[j]), (o)[4 * (h + j) + 2]);                  \
            WX_EACH(2) (o)[4 * (h + j) + 3] = PUT(Q6_Vh_vshuffo_VhVh(m3[j], m2[j]), (o)[4 * (h + j) + 3]);                  \
        }                                                                                                                   \
    } while (0)
#define ID(x) (x)
    const HVX_Vector m4 = Q6_Vh_vsplat_R(0xc400), zero = Q6_V_vzero();
    const ptrdiff_t  nb = (ptrdiff_t) ct * 16;  // vectors to the same channels of the next row tile
    if (a->act) {  // units of 16 pixels: narrow pictures have few row tiles
        const uint32_t   all = a->n_act * wt * 2;
        const HVX_Vector inv = hvx_vec_splat_f32(1.0f / (float) (ct * 32));
        for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
            wx_act_rows(a->act + (size_t) (u / 2) * nb, ct, u % 2, a->gamma, inv);
        }
        atomic_fetch_add(&a->n_done, 1);
    }
    if (a->prod && !a->pair) {
        const uint32_t all = wt * nt;
        const size_t   ps  = (size_t) a->wb * nt * 16;
        for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
            const uint32_t     x = u / nt;
            const HVX_Vector * m = a->prod + ((size_t) (x / 4) * nt + u % nt) * 16 + (x % 4) * 4;
            HVX_Vector *       o = a->out + (size_t) u * 16;
            const HVX_Vector   bias = a->bias[u % nt];
#define M(p_, j) m[(p_) * ps + (j)]
            WX_RESULTS(M, ID, o);
#undef M
        }
    } else if (a->prod) {
        const uint32_t all = 2 * wt * nt;
        const size_t   ts = (size_t) a->wb * nt * 16, ps = 4 * ts;
        for (uint32_t k = all * i / n; k < all * (i + 1) / n; ++k) {
            const uint32_t     u = k % (wt * nt), x = u / nt;
            const HVX_Vector * m = a->prod + ((size_t) (x / 4) * nt + u % nt) * 16 + (x % 4) * 4;
            HVX_Vector *       o = a->out + (size_t) k * 16;
            const HVX_Vector   bias = a->bias[u % nt];
#define M(p_, j) Q6_Vqf16_vadd_Vqf16Vhf(HA(m[(p_) * ps + (j)], m[(p_) * ps + ts + (j)]), m[(p_) * ps + 2 * ts + (j)])
#define D(p_, j) Q6_Vqf16_vadd_Vqf16Vhf(HS(m[(p_) * ps + ts + (j)], m[(p_) * ps + 2 * ts + (j)]), m[(p_) * ps + 3 * ts + (j)])
            if (k < wt * nt) {
                WX_RESULTS(M, HF, o);
            } else {
                WX_RESULTS(D, HF, o);
            }
#undef M
#undef D
        }
    }
    if (a->act) {
        while (atomic_load(&a->n_done) < n) {
            hex_pause();
        }
        if (i == 0 && a->after_act) {
            a->after_act(a->after_arg);
        }
    }
    if (a->raw && !a->pair) {
        const uint32_t all = a->kt * wt * ct;
        const size_t   ps  = (size_t) a->wb * a->kt * ct * 16;  // vectors from one point to the next
        for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
            const uint32_t     c = u % ct, x = u / ct % wt, t = u / ct / wt;
            const HVX_Vector * m = a->raw + (size_t) u * 16;
            HVX_Vector *       o = a->sums + ((size_t) (x / 4) * a->kt * ct + t * ct + c) * 16 + (x % 4) * 4;
#define M(v) m[v]
            WX_SUMS(M, ID, x ? m[15 - nb] : zero, x + 1 < wt ? m[nb] : zero, o, ps);
#undef M
        }
    } else if (a->raw) {
        const uint32_t all = 4 * wt * ct;
        const size_t   ts = (size_t) a->wb * ct * 16, ps = 4 * ts, pic = (size_t) wt * ct * 16;
        for (uint32_t k = all * i / n; k < all * (i + 1) / n; ++k) {
            const uint32_t     u = k % 4, c = k / 4 % ct, x = k / 4 / ct;
            const HVX_Vector * m = a->raw + (size_t) (k / 4) * 16;
            // e = first + second or first - second picture
            const HVX_Vector * f = m + (u == 0 ? 0 : u == 1 ? 1 : u == 2 ? 2 : 3) * pic, * g = m + (u < 2 ? 2 : 1) * pic;
            HVX_Vector *       o = a->sums + u * ts + ((size_t) (x / 4) * ct + c) * 16 + (x % 4) * 4;
#define M(v) HA(f[v], g[v])
#define D(v) HS(f[v], g[v])
            if (u == 1) {
                WX_SUMS(M, HF, x ? HF(M(15 - nb)) : zero, x + 1 < wt ? HF(M(nb)) : zero, o, ps);
            } else {
                WX_SUMS(D, HF, x ? HF(D(15 - nb)) : zero, x + 1 < wt ? HF(D(nb)) : zero, o, ps);
            }
#undef M
#undef D
        }
    }
#undef WX_SUMS
#undef WX_RESULTS
#undef PUT
#undef ID
#undef QA
#undef QS
#undef HA
#undef HS
#undef HF
#undef MQ
}

typedef struct {
    __fp16 *       c;     // [point][block tile][output tile]
    const __fp16 * a[3];  // sums of rows y - 1, y, y + 1; NULL outside the picture
    const __fp16 * b;
    const __fp16 * scales;
    uint32_t       np, wb, nt, run;  // np = products per output (6, pair: 24), run = input tiles per (point, dy)
} wx_job_t;

static void wx_job_fn(void * data) {
    const wx_job_t * job = (const wx_job_t *) data;
    const uint32_t   np = job->np, wb = job->wb, nt = job->nt, run = job->run;
    const uint64_t   t0 = hex_get_cycles();
    Q6_bias_mxmem2_A((void *) job->scales);
    for (uint32_t p = 0; p < np; ++p) {
        for (uint32_t x = 0; x < wb; ++x) {
            const size_t at = (size_t) (p * wb + x) * run * WM_ELMS;
            for (uint32_t j = 0; j < nt; ++j) {
                Q6_mxclracc_hf();
                for (uint32_t dy = 0; dy < 3; ++dy) {
                    if (!job->a[dy]) {
                        continue;
                    }
                    const __fp16 * a = job->a[dy] + at, * w = job->b + (size_t) ((j * np + p) * 3 + dy) * run * WM_ELMS;
                    for (uint32_t k = 0, kb; k < run; k += kb) {
                        kb                   = hex_smin(run - k, 32);
                        const uint32_t range = 2048u * kb - 1;
                        Q6_activation_hf_mxmem_RR_deep((unsigned int) (a + (size_t) k * WM_ELMS), range);
                        Q6_weight_hf_mxmem_RR((unsigned int) (w + (size_t) k * WM_ELMS), range);
                    }
                }
                Q6_mxmem_AR_after_hf(job->c + (size_t) ((p * wb + x) * nt + j) * WM_ELMS, 0);
            }
        }
    }
    g_wm_ph[1] += hex_get_cycles() - t0;
}

typedef struct {
    wm_dma_t * d;
    uint8_t *  dst;
    void *     src;
    size_t     pic, row;
    uint32_t   n;
    uint32_t * seq;
} wx_back_t;

static void wx_back_fn(void * p) {
    const wx_back_t * b = (const wx_back_t *) p;
    *b->seq = wm_push(b->d, b->dst, b->src, b->pic, b->row, b->row, b->n);
}

static int wm_conv_x4(struct htp_ops_context * octx, uint32_t W, uint32_t H, uint32_t kt, uint32_t c, uint32_t n, uint32_t nc, bool pair, uint32_t fuse) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t wt = W / 32, wbt = hmx_ceil_div(W, 128), ct = c / 32, nt = n / 32, run = pair ? ct : kt * ct, np = pair ? 24 : 6, K = np * 3 * run;
    const uint32_t pics = pair ? 4 : kt, opics = pair ? 2 : 1;  // pictures read and made
    const uint32_t n_act = (fuse & 2) ? pics : (fuse & 1) ? opics : 0, old = pics - n_act;
    const uint8_t * const rd = (fuse & 1) ? (const uint8_t *) octx->src[3]->data : NULL, * const res = (fuse & 8) ? (const uint8_t *) octx->src[(fuse & 1) ? 4 : 3]->data : NULL;
    const size_t   row = (size_t) wt * ct * WM_TILE, slot = (size_t) np * wbt * run * WM_TILE, p_size = (size_t) np * wbt * (nc / 32) * WM_TILE, o_size = (size_t) opics * wt * (nc / 32) * WM_TILE;
    uint8_t *       p      = (uint8_t *) ctx->vtcm_base;
    uint8_t * const ring   = vtcm_seq_alloc(&p, WX_R * slot);
    uint8_t * const raw    = vtcm_seq_alloc(&p, 2 * pics * row);
    __fp16 * const  wb_    = (__fp16 *) vtcm_seq_alloc(&p, (size_t) (nc / 32) * K * WM_TILE);
    uint8_t * const prod   = vtcm_seq_alloc(&p, 2 * p_size);
    uint8_t * const out    = vtcm_seq_alloc(&p, 2 * o_size);
    __fp16 * const  scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    HVX_Vector * const gb  = (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) (ct + nt) * 128);
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-conv: fast memory overflow: used %zu budget %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base), (size_t) ctx->vtcm_size);
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    for (uint32_t i = 0; i < (ct + nt) * 32; ++i) {
        ((__fp16 *) gb)[2 * i] = ((__fp16 *) gb)[2 * i + 1] = (i < c ? (fuse & 3) : (fuse & 4)) ? ((const __fp16 *) octx->src[2]->data)[i] : (__fp16) 0;
    }
    wm_dma_t        d  = { ctx->dma[0], 0, 0 };
    const uint8_t * xd = (const uint8_t *) x->data;
    wx_job_t        job[2];
    uint32_t        in_seq[2] = { 0, 0 }, out_seq[2] = { 0, 0 }, act_seq = 0;
    bool            act = false, back = false;  // this pass: norm and SiLU on the input, and written back
    wx_back_t       wb;
    worker_pool_set_spin(ctx->worker_pool, 400);  // the next pass comes within microseconds

#define WX_SLOT(y) (ring + (size_t) ((y) % WX_R) * slot)
#define WX_RAW(y)  (raw + (size_t) ((y) % 2) * pics * row)
#define WX_ROW(y)  ((y) < H ? (const __fp16 *) WX_SLOT(y) : NULL)  /* y = -1 wraps to a large number */
#define WX_FETCH(y)                                                                                                                 \
    do {                                                                                                                            \
        const uint32_t from_x = back ? old : pics;                                                                                  \
        if (back) {                                                                                                                 \
            if ((y) >= 2) {                                                                                                         \
                wm_wait(&d, act_seq);  /* row y - 2 is still being written back from this place */                                  \
            }                                                                                                                       \
            in_seq[(y) % 2] = wm_push(&d, WX_RAW(y) + old * row, rd + (size_t) (y) * row, row, (size_t) H * row, row, n_act);       \
        }                                                                                                                           \
        if (from_x) {                                                                                                               \
            in_seq[(y) % 2] = wm_push(&d, WX_RAW(y), xd + (size_t) (y) * row, row, (size_t) H * row, row, from_x);                  \
        }                                                                                                                           \
    } while (0)
// the sums of input row yi (if inside the picture) and the results of output row yo (if any), in one pass of the vector
// threads (norm and SiLU of row yi first)
#define WX_VEC(yi, yo, cols)                                                                                                        \
    do {                                                                                                                            \
        WM_LAP(5);                                                                                                                  \
        if ((yi) < H) {                                                                                                             \
            wm_wait(&d, in_seq[(yi) % 2]);                                                                                          \
        }                                                                                                                           \
        if ((yo) < H && ((yo) >= 2 || res)) {                                                                                       \
            wm_wait(&d, out_seq[(yo) % 2]);                                                                                         \
        }                                                                                                                           \
        WM_LAP(2);                                                                                                                  \
        wx_vec_t v_ = { (yi) < H ? (const HVX_Vector *) WX_RAW(yi) : NULL, (HVX_Vector *) WX_SLOT(yi),                               \
                        (yo) < H ? (const HVX_Vector *) (prod + (size_t) ((yo) % 2) * p_size) : NULL, (HVX_Vector *) (out + (size_t) ((yo) % 2) * o_size), \
                        wt, wbt, kt, ct, (cols), pair, res != NULL, NULL, n_act, gb, gb + ct + n0 / 32, 0, NULL, NULL };                             \
        if (act && (yi) < H) {                                                                                                      \
            v_.act = (HVX_Vector *) (WX_RAW(yi) + old * row);                                                                       \
            if (back) {  /* the write-back starts while the sums are being made */                                                  \
                wb = (wx_back_t) { &d, (uint8_t *) x->data + ((size_t) old * H + (yi)) * row, v_.act, (size_t) H * row, row, n_act, &act_seq }; \
                v_.after_act = wx_back_fn, v_.after_arg = &wb;                                                                      \
            }                                                                                                                       \
        }                                                                                                                           \
        worker_pool_run_func(ctx->worker_pool, wx_vec_fn, &v_, octx->n_threads);                                                    \
        WM_LAP(0);                                                                                                                  \
    } while (0)

#define WX_RES(y)                                                                                                                   \
    for (uint32_t t = 0; t < opics; ++t) {                                                                                          \
        out_seq[(y) % 2] = (t ? wm_push : wm_push_after)(&d, out + (size_t) ((y) % 2) * o_size + (size_t) t * wt * cols * WM_TILE,                        \
                                   res + ((size_t) (t * H + (y)) * wt * nt + n0 / 32) * WM_TILE, (size_t) cols * WM_TILE,           \
                                   (size_t) nt * WM_TILE, (size_t) cols * WM_TILE, wt);                                             \
    }

    wm_lap_t = hex_get_cycles();
    for (uint32_t n0 = 0; n0 < n; n0 += nc) {
        const uint32_t cols = hex_smin(n - n0, nc) / 32;
        const uint32_t w_seq = wm_fetch(&d, wb_, (const uint8_t *) w->data, K, n0 / 32, cols, 0, K);
        act = n_act && !n0, back = act && (fuse & 1);
        for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
            WX_FETCH(y);
        }
        for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
            WX_VEC(y, H, cols);
            if (y + 2 < H) {
                WX_FETCH(y + 2);
            }
        }
        if (res) {
            WX_RES(0);
        }
        wm_wait(&d, w_seq);
        for (uint32_t y = 0; y <= H; ++y) {  // job y goes in, job y - 1 comes out
            if (y < H) {
                job[y % 2] = (wx_job_t) { (__fp16 *) (prod + (size_t) (y % 2) * p_size), { WX_ROW(y - 1), WX_ROW(y), WX_ROW(y + 1) }, wb_, scales, np, wbt, cols, run };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wx_job_fn, &job[y % 2]));
            }
            if (y) {
                WM_LAP(5);
                hmx_queue_pop(ctx->hmx_queue);
                WM_LAP(3);
            }
            if (y || y + 2 < H) {
                WX_VEC(y + 2, y - 1, cols);  // its ring row was row y - 2, last read by job y - 1
            }
            if (y) {
                for (uint32_t t = 0; t < opics; ++t) {
                    out_seq[(y - 1) % 2] = wm_push(&d, (uint8_t *) dst->data + ((size_t) (t * H + y - 1) * wt * nt + n0 / 32) * WM_TILE,
                                                   out + (size_t) ((y - 1) % 2) * o_size + (size_t) t * wt * cols * WM_TILE, (size_t) nt * WM_TILE,
                                                   (size_t) cols * WM_TILE, (size_t) cols * WM_TILE, wt);
                }
            }
            if (res && y + 1 < H) {  // the residual of row y + 1 goes where the results of row y - 1 are on their way out
                WX_RES(y + 1);
            }
            if (y + 4 < H) {
                WX_FETCH(y + 4);
            }
        }
        wm_drain(&d);
        WM_LAP(2);
    }
#undef WX_SLOT
#undef WX_RAW
#undef WX_ROW
#undef WX_FETCH
#undef WX_VEC
#undef WX_RES
    worker_pool_set_spin(ctx->worker_pool, 0);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    WM_LAP(5);
    return 0;
}

static int wm_conv(struct htp_ops_context * octx) {
    extern int g_mm_nc;
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t W = (uint32_t) octx->op_params[1], H = (uint32_t) octx->op_params[2], kt = (uint32_t) octx->op_params[3], nc = (uint32_t) g_mm_nc;
    if (!w || !x || w->type != HTP_TYPE_F16 || !w->data || w->data % 128 || !W || W % 32 || !H || (kt != 1 && kt != 3) || !nc || nc % 32) {
        WM_FAIL("wm-conv: weights F16 in tile order, W a multiple of 32, 1 or 3 pictures");
    }
    const uint32_t c = x->ne[0], n = dst->ne[0];
    const uint32_t fast = (uint32_t) octx->op_params[4], pics = fast == 2 ? 4 : kt, opics = fast == 2 ? 2 : 1;
    if (!wm_tensor_ok(x, true, c) || !wm_tensor_ok(dst, true, n) || c % 32 || n % 32 || nc > n || fast > 2 || (fast == 2 && kt != 3) || x->ne[1] != pics * W * H ||
        dst->ne[1] != opics * W * H || w->ne[0] != (fast == 2 ? 72 : kt * (fast ? 18 : 9)) * c || w->ne[1] != n) {
        WM_FAIL("wm-conv: shapes do not fit: c %u n %u W %u H %u kt %u nc %u", c, n, W, H, kt, nc);
    }
    const uint32_t fuse = (uint32_t) octx->op_params[5];
    if (fuse) {
        const struct htp_tensor * const gb = octx->src[2], * const raw = (fuse & 1) ? octx->src[3] : NULL, * const res = (fuse & 8) ? octx->src[(fuse & 1) ? 4 : 3] : NULL;
        if (!fast || fuse > 15 || (fuse & 3) == 3 || ((fuse & 2) && nc != n) || !gb || !gb->data || gb->type != HTP_TYPE_F16 || gb->ne[0] != c + n ||
            ((fuse & 1) && (!wm_tensor_ok(raw, true, c) || raw->ne[1] != opics * W * H)) || ((fuse & 8) && (!wm_tensor_ok(res, true, n) || res->ne[1] != dst->ne[1]))) {
            WM_FAIL("wm-conv: fused steps %u do not fit", fuse);
        }
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    if (fast) {
        return wm_conv_x4(octx, W, H, kt, c, n, nc, fast == 2, fuse);
    }
    const uint32_t wt = W / 32, ct = c / 32, nt = n / 32, K = kt * 9 * ct;
    const size_t   row = (size_t) wt * ct * WM_TILE, slot = (size_t) kt * 3 * row, o_size = (size_t) wt * (nc / 32) * WM_TILE;
    uint8_t *      p      = (uint8_t *) ctx->vtcm_base;
    uint8_t * const ring  = vtcm_seq_alloc(&p, WC_R * slot);
    __fp16 * const wb     = (__fp16 *) vtcm_seq_alloc(&p, (size_t) (nc / 32) * K * WM_TILE);
    uint8_t * const out   = vtcm_seq_alloc(&p, 3 * o_size);
    __fp16 * const scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-conv: fast memory overflow: used %zu budget %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base), (size_t) ctx->vtcm_size);
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    wm_dma_t        d  = { ctx->dma[0], 0, 0 };
    const uint8_t * xd = (const uint8_t *) x->data;
    wc_job_t        job[2];
    uint32_t        in_seq[WC_R], out_seq[3];

#define WC_SLOT(y) (ring + (size_t) ((y) % WC_R) * slot)
#define WC_ROW(y)  ((y) < H ? (const __fp16 *) WC_SLOT(y) : NULL)  /* y = -1 wraps to a large number */
#define WC_FETCH(y)                                                                                                                     \
    do {                                                                                                                                \
        for (uint32_t t_ = 0; t_ < kt; ++t_) {                                                                                          \
            in_seq[(y) % WC_R] = wm_push(&d, WC_SLOT(y) + (size_t) t_ * 3 * row + (size_t) ct * WM_TILE, xd + ((size_t) t_ * H + (y)) * row, \
                                         (size_t) 3 * ct * WM_TILE, (size_t) ct * WM_TILE, (size_t) ct * WM_TILE, wt);                  \
        }                                                                                                                               \
    } while (0)
#define WC_SHIFT(y)                                                                              \
    do {                                                                                         \
        WM_LAP(5);                                                                               \
        wm_wait(&d, in_seq[(y) % WC_R]);                                                         \
        WM_LAP(2);                                                                               \
        wc_shift_t s_ = { (HVX_Vector *) WC_SLOT(y), wt, kt, ct };                                \
        worker_pool_run_func(ctx->worker_pool, wc_shift_fn, &s_, octx->n_threads);               \
        WM_LAP(0);                                                                               \
    } while (0)

    wm_lap_t = hex_get_cycles();
    for (uint32_t n0 = 0; n0 < n; n0 += nc) {
        const uint32_t cols = hex_smin(n - n0, nc) / 32;
        const uint32_t w_seq = wm_fetch(&d, wb, (const uint8_t *) w->data, K, n0 / 32, cols, 0, K);
        for (uint32_t y = 0; y < hex_smin(H, 3); ++y) {
            WC_FETCH(y);
        }
        for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
            WC_SHIFT(y);
        }
        wm_wait(&d, w_seq);
        for (uint32_t y = 0; y <= H; ++y) {  // job y goes in, job y - 1 comes out
            if (y < H) {
                if (y >= 3) {
                    WM_LAP(5);
                    wm_wait(&d, out_seq[y % 3]);  // the output buffer's last row has left
                    WM_LAP(2);
                }
                job[y % 2] = (wc_job_t) { (__fp16 *) (out + (size_t) (y % 3) * o_size), { WC_ROW(y - 1), WC_ROW(y), WC_ROW(y + 1) }, wb, scales, wt, kt, cols, 3 * ct };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wc_job_fn, &job[y % 2]));
            }
            if (y) {
                WM_LAP(5);
                hmx_queue_pop(ctx->hmx_queue);
                WM_LAP(3);
                out_seq[(y - 1) % 3] = wm_push(&d, (uint8_t *) dst->data + ((size_t) (y - 1) * wt * nt + n0 / 32) * WM_TILE, out + (size_t) ((y - 1) % 3) * o_size,
                                               (size_t) nt * WM_TILE, (size_t) cols * WM_TILE, (size_t) cols * WM_TILE, wt);
            }
            if (y + 3 < H) {
                WC_FETCH(y + 3);  // its ring row was row y - 2, last read by job y - 1
            }
            if (y + 2 < H) {
                WC_SHIFT(y + 2);
            }
        }
        wm_drain(&d);
        WM_LAP(2);
    }
#undef WC_SLOT
#undef WC_ROW
#undef WC_FETCH
#undef WC_SHIFT
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    WM_LAP(5);
    return 0;
}

#endif

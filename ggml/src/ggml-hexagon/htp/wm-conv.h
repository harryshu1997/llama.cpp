// wm-conv.h: a 3 x 3 convolution on the matrix unit (wm-linear.h, layout bit 2048 alone), for the decoders of the world models.
//   dst [n, W * H] = conv(x), zero border, stride 1; x holds kt pictures (oldest first), so kt = 3 is a causal 3 x 3 x 3
//   convolution for one output picture and kt = 1 a plain 3 x 3 one
// Pictures are F16 in tile order, one matrix row per pixel: x [c, kt * W * H], W a multiple of 32. The weights are the matrix
// of the same product after an explicit unfold: F16 in tile order [kt * 9 * c, n], inputs ordered (picture, dy, dx, channel).
// op params: [1] W, [2] H, [3] kt, [4] 1, 2 = the fast algorithms below, 3 = 1 x 1, 4 = packing, 5, 6 = 1, 2 with other passes, 7 = behind 2x upsampling, [5] steps fused with them, [11] output channels per pass over the picture.
//
// Nothing is unfolded in memory. A row or a picture up or down is another tile address; only a step to the left or right
// moves pixels inside a tile, so fast memory holds every input tile three times (shifted by -1, 0, +1 pixels). A ring of
// WC_R picture rows slides down the picture: rows y - 1 .. y + 1 are read by the matrix unit, y + 2 is being shifted by the
// vector threads, y + 3 is on its way from memory. The weights (0.5 - 2.7 MB per pass) stay in fast memory for the pass.
// shortcut: the direct form has no fused steps, ring or upsampling; add if a decoder ever needs it (vae_export.py uses the fast forms).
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
    hmx_job_begin(job->scales);
    for (uint32_t i = 0; i < wt; ++i) {
        for (uint32_t j = 0; j < nt; ++j) {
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
            hmx_store_hf(job->c + ((size_t) i * nt + j) * WM_ELMS);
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
//   4  bias        8  dst += the last source (same shape; dst itself is allowed)
//   16 x is half as wide and high: nearest 2x upsampling in front of the convolution (kt = 1, no norm)
// op param [6]: x is a ring of ne[1] / (W H) pictures and the oldest one read is picture [6] of it. The new pictures of a video
// decoder overwrite the oldest ones; with one pass over the output channels (nc = n) the ring may be as short as 2 pictures.
// op param [7]: picture width without its padding (0 = W): results beyond it are written as zeros, so a padded picture has the
// zero border the convolution expects (norm and SiLU keep zeros).
// src[2] = F16 [c + n]: gamma of the c inputs, bias of the n outputs (read with any of 1, 2, 4).
#define WX_R 4

static const uint16_t wx_silu[3][64] __attribute__((aligned(128))) = {  // a, -b, c: research_dev/wm/silu_table.py
    { 0x0000, 0x0000, 0xb20a, 0x0000, 0xb44e, 0x0000, 0xb461, 0x0000, 0xb3a1, 0x0000, 0xb212, 0x0000, 0xb08e, 0x0000, 0xae91, 0x0000,
      0xac9b, 0x0000, 0xaa54, 0x0000, 0xa849, 0x0000, 0xa5bb, 0x0000, 0xa399, 0x0000, 0xa0ff, 0x0000, 0x9e88, 0x0000, 0x9c3f, 0x0000 },
    { 0x3800, 0x0000, 0x3430, 0x0000, 0x2cc8, 0x0000, 0xa907, 0x0000, 0xadbb, 0x0000, 0xae53, 0x0000, 0xada0, 0x0000, 0xac80, 0x0000,
      0xaac1, 0x0000, 0xa8de, 0x0000, 0xa6d2, 0x0000, 0xa4af, 0x0000, 0xa257, 0x0000, 0xa03e, 0x0000, 0x9d9f, 0x0000, 0x9b65, 0x0000 },
    { 0x33f7, 0x0000, 0x3308, 0x0000, 0x30d6, 0x0000, 0x2d07, 0x0000, 0x268a, 0x0000, 0x9bed, 0x0000, 0xa416, 0x0000, 0xa4b2, 0x0000,
      0xa431, 0x0000, 0xa2ae, 0x0000, 0xa0ff, 0x0000, 0x9f2f, 0x0000, 0x9d07, 0x0000, 0x9ae5, 0x0000, 0x98aa, 0x0000, 0x963c, 0x0000 },
};

#define WX_EACH(n) _Pragma("clang loop unroll(full)") for (int j = 0; j < (n); ++j)

// Norm and SiLU of vectors 8 g .. 8 g + 7 (rows 16 g .. 16 g + 15) of one row tile, in place:
//   t = x * gamma / rms(x over the channels);  SiLU(t) = max(t, 0) + a[i] + d (b[i] + d c[i]), i = round(2 |t|), d = |t| - i / 2
//   |t| + 512 in fp16 has a last bit worth 0.5: i is its low byte, and minus 512 it is i / 2. The loop has -d, hence -b in the table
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
    const HVX_Vector mag = Q6_Vh_vsplat_R(0x7fff), top = Q6_Vh_vsplat_R(0x4780), big = Q6_Vh_vsplat_R(0x6000);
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
        WX_EACH(4) i[j] = Q6_Vqf16_vadd_VhfVhf(u[j], big);
        WX_EACH(4) i[j] = Q6_Vhf_equals_Vqf16(i[j]);
        WX_EACH(4) e[j] = Q6_Vqf16_vsub_VhfVhf(i[j], big);
        WX_EACH(4) u[j] = Q6_Vqf16_vsub_Vqf16Vhf(e[j], u[j]);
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
    bool               up;             // raw holds half as many pixels per row, every one is used twice
    uint32_t           cut;            // vectors of the last row tile that belong to the picture
    const HVX_Vector * raw2;           // wm_conv_split: the sums are those of raw + raw2 (sub: raw - raw2), or NULL
    bool               sub;
    HVX_Vector *       out2;           // wm_conv_split: out = base + result, out2 = base - result, or NULL
    const HVX_Vector * base;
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
#define PUT(o, k, y) (o)[k] = a->res ? HF(HA(y, (o)[k])) : (y)
#define WX_RESULTS(M, C, o, PUT)                                                                                                 \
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
            WX_EACH(2) PUT(o, 4 * (h + j), Q6_Vh_vshuffe_VhVh(m1[j], m0[j]));                                               \
            WX_EACH(2) PUT(o, 4 * (h + j) + 1, Q6_Vh_vshuffe_VhVh(m3[j], m2[j]));                                           \
            WX_EACH(2) PUT(o, 4 * (h + j) + 2, Q6_Vh_vshuffo_VhVh(m1[j], m0[j]));                                           \
            WX_EACH(2) PUT(o, 4 * (h + j) + 3, Q6_Vh_vshuffo_VhVh(m3[j], m2[j]));                                           \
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
            if (a->out2) {  // the products belong to both pictures: base + y and base - y, each on top of its residual
                HVX_Vector *       o2 = a->out2 + (size_t) u * 16;
                const HVX_Vector * b  = a->base + (size_t) u * 16;
#define PUT2(o, k, y)                                                                             \
    do {                                                                                          \
        const HVX_Vector y_ = y, p_ = HA(b[k], y_), q_ = HS(b[k], y_);                            \
        (o)[k] = HF(a->res ? Q6_Vqf16_vadd_Vqf16Vhf(p_, (o)[k]) : p_);                            \
        o2[k]  = HF(a->res ? Q6_Vqf16_vadd_Vqf16Vhf(q_, o2[k]) : q_);                             \
    } while (0)
                WX_RESULTS(M, ID, o, PUT2);
#undef PUT2
                for (uint32_t j = x + 1 == wt ? a->cut : 16; j < 16; ++j) {
                    o2[j] = zero;
                }
            } else {
                WX_RESULTS(M, ID, o, PUT);
            }
#undef M
            for (uint32_t j = x + 1 == wt ? a->cut : 16; j < 16; ++j) {
                o[j] = zero;
            }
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
                WX_RESULTS(M, HF, o, PUT);
            } else {
                WX_RESULTS(D, HF, o, PUT);
            }
#undef M
#undef D
            for (uint32_t j = x + 1 == wt ? a->cut : 16; j < 16; ++j) {
                o[j] = zero;
            }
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
    if (a->raw && a->up) {  // vector v of row tile x = pixel 16 x + v of the small picture, twice
        const uint32_t all = wt * ct;
        const size_t   ps  = (size_t) a->wb * ct * 16;
        for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
            const uint32_t     c = u % ct, x = u / ct;
            const HVX_Vector * m = a->raw + (size_t) ((x / 2) * ct + c) * 16 + (x % 2) * 8;
            const HVX_Vector * q = x % 2 ? m - 1 : m + 15 - nb, * e = x % 2 ? m - 8 + nb : m + 8;  // vectors before and after
            HVX_Vector *       o = a->sums + ((size_t) (x / 4) * ct + c) * 16 + (x % 4) * 4;
#define M(v) ((v) & 1 ? Q6_Vh_vshuffo_VhVh(m[(v) >> 1], m[(v) >> 1]) : Q6_Vh_vshuffe_VhVh(m[(v) >> 1], m[(v) >> 1]))
            WX_SUMS(M, ID, x ? Q6_Vh_vshuffo_VhVh(*q, *q) : zero, x + 1 < wt ? Q6_Vh_vshuffe_VhVh(*e, *e) : zero, o, ps);
#undef M
        }
    } else if (a->raw && !a->pair) {
        const uint32_t all = a->kt * wt * ct;
        const size_t   ps  = (size_t) a->wb * a->kt * ct * 16;  // vectors from one point to the next
        for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
            const uint32_t     c = u % ct, x = u / ct % wt, t = u / ct / wt;
            const HVX_Vector * m = a->raw + (size_t) u * 16;
            HVX_Vector *       o = a->sums + ((size_t) (x / 4) * a->kt * ct + t * ct + c) * 16 + (x % 4) * 4;
            const HVX_Vector * g = a->raw2 + (size_t) u * 16;
#define M(v) m[v]
#define A(v) HA(m[v], g[v])
#define D(v) HS(m[v], g[v])
            if (!a->raw2) {
                WX_SUMS(M, ID, x ? m[15 - nb] : zero, x + 1 < wt ? m[nb] : zero, o, ps);
            } else if (a->sub) {
                WX_SUMS(D, HF, x ? HF(D(15 - nb)) : zero, x + 1 < wt ? HF(D(nb)) : zero, o, ps);
            } else {
                WX_SUMS(A, HF, x ? HF(A(15 - nb)) : zero, x + 1 < wt ? HF(A(nb)) : zero, o, ps);
            }
#undef M
#undef A
#undef D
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
    uint32_t       np, wb, nt, run, ny;  // np = products per output (6, pair: 24), run = input tiles per (point, dy), ny = rows dy
} wx_job_t;

static void wx_job_fn(void * data) {
    const wx_job_t * job = (const wx_job_t *) data;
    const uint32_t   np = job->np, wb = job->wb, nt = job->nt, run = job->run, ny = job->ny;
    const uint64_t   t0 = hex_get_cycles();
    hmx_job_begin(job->scales);
    for (uint32_t p = 0; p < np; ++p) {
        for (uint32_t x = 0; x < wb; ++x) {
            const size_t at = (size_t) (p * wb + x) * run * WM_ELMS;
            for (uint32_t j = 0; j < nt; ++j) {
                for (uint32_t dy = 0; dy < ny; ++dy) {
                    if (!job->a[dy]) {
                        continue;
                    }
                    const __fp16 * a = job->a[dy] + at, * w = job->b + (size_t) ((j * np + p) * ny + dy) * run * WM_ELMS;
                    for (uint32_t k = 0, kb; k < run; k += kb) {
                        kb                   = hex_smin(run - k, 32);
                        const uint32_t range = 2048u * kb - 1;
                        Q6_activation_hf_mxmem_RR_deep((unsigned int) (a + (size_t) k * WM_ELMS), range);
                        Q6_weight_hf_mxmem_RR((unsigned int) (w + (size_t) k * WM_ELMS), range);
                    }
                }
                hmx_store_hf(job->c + (size_t) ((p * wb + x) * nt + j) * WM_ELMS);
            }
        }
    }
    g_wm_ph[1] += hex_get_cycles() - t0;
}

// n pictures' rows between fast memory (side by side) and a ring of R pictures, from picture first on
static uint32_t wx_ring(wm_dma_t * d, uint8_t * fast, uint8_t * ring, uint32_t first, uint32_t R, uint32_t n, size_t pic, size_t row, bool back) {
    uint32_t seq = 0;
    for (uint32_t i = 0, k; i < n; i += k) {
        const uint32_t at = (first + i) % R;
        k                 = pic >> 24 ? 1 : hex_smin(n - i, R - at);  // the engine's strides have 24 bits
        seq = back ? wm_push(d, ring + at * pic, fast + i * row, pic, row, row, k) : wm_push(d, fast + i * row, ring + at * pic, row, pic, row, k);
    }
    return seq;
}

typedef struct {
    wm_dma_t * d;
    uint8_t *  dst;
    void *     src;
    size_t     pic, row;
    uint32_t   first, R, n;
    uint32_t * seq;
} wx_back_t;

static void wx_back_fn(void * p) {
    const wx_back_t * b = (const wx_back_t *) p;
    *b->seq = wx_ring(b->d, (uint8_t *) b->src, b->dst, b->first, b->R, b->n, b->pic, b->row, true);
}

static int wm_conv_x4(struct htp_ops_context * octx, uint32_t W, uint32_t H, uint32_t kt, uint32_t c, uint32_t n, uint32_t nc, bool pair, uint32_t fuse) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t wt = W / 32, wbt = hmx_ceil_div(W, 128), ct = c / 32, nt = n / 32, run = pair ? ct : kt * ct, np = pair ? 24 : 6, K = np * 3 * run;
    const uint32_t pics = pair ? 4 : kt, opics = pair ? 2 : 1;  // pictures read and made
    const uint32_t n_act = (fuse & 2) ? pics : (fuse & 1) ? opics : 0, old = pics - n_act;
    const uint8_t * const rd = (fuse & 1) ? (const uint8_t *) octx->src[3]->data : NULL, * const res = (fuse & 8) ? (const uint8_t *) octx->src[(fuse & 1) ? 4 : 3]->data : NULL;
    const bool     up = fuse & 16;
    const uint32_t swt = up ? hmx_ceil_div(W / 2, 32) : wt, sh = up ? H / 2 : H;  // the pictures of x: row tiles and rows
    const size_t   row = (size_t) swt * ct * WM_TILE, pic = sh * row;
    const uint32_t R = x->ne[1] / (swt * 32 * sh), first = (uint32_t) octx->op_params[6], valid = octx->op_params[7] ? (uint32_t) octx->op_params[7] : W;
    const size_t   slot = (size_t) np * wbt * run * WM_TILE, p_size = (size_t) np * wbt * (nc / 32) * WM_TILE, o_size = (size_t) opics * wt * (nc / 32) * WM_TILE;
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
    uint8_t * const xd = (uint8_t *) x->data;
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
            in_seq[(y) % 2] = wx_ring(&d, WX_RAW(y) + old * row, (uint8_t *) rd + (size_t) (y) * row, 0, n_act, n_act, pic, row, false); \
        }                                                                                                                           \
        if (from_x) {                                                                                                               \
            in_seq[(y) % 2] = wx_ring(&d, WX_RAW(y), xd + (size_t) (up ? (y) / 2 : (y)) * row, first, R, from_x, pic, row, false);  \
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
                        wt, wbt, kt, ct, (cols), pair, res != NULL, NULL, n_act, gb, gb + ct + n0 / 32, 0, NULL, NULL, up, hmx_ceil_div(valid % 32 ? valid % 32 : 32, 2) };                             \
        if (act && (yi) < H) {                                                                                                      \
            v_.act = (HVX_Vector *) (WX_RAW(yi) + old * row);                                                                       \
            if (back) {  /* the write-back starts while the sums are being made */                                                  \
                wb = (wx_back_t) { &d, xd + (size_t) (yi) * row, v_.act, pic, row, first + old, R, n_act, &act_seq }; \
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
        const uint32_t w_seq = wm_fetch_w(&d, wb_, (const uint8_t *) w->data, K, n0 / 32, cols, 0, K);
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
                job[y % 2] = (wx_job_t) { (__fp16 *) (prod + (size_t) (y % 2) * p_size), { WX_ROW(y - 1), WX_ROW(y), WX_ROW(y + 1) }, wb_, scales, np, wbt, cols, run, 3 };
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

// The fast forms with the passes over the picture split by time instead of by output channels (op param [4] = 5: 1 with kt = 3, 6: 2). For many
// channels on a small picture: with all their weights in fast memory only 64 of 384 outputs fit into one pass, so every pass read and
// transformed the same pictures again. The products of one time sum (6) or one picture (5) need a quarter or a third of the weights: all outputs
// fit, a pass reads two pictures or one, and the results add up in dst. Weights [18 c, passes * n], inputs ordered (point, dy, channel), the
// outputs of a pass together, passes in the order below. With norm and residual, pass 0 of (6) leaves q1 where the first raw picture was.
typedef struct {
    int8_t f, g;    // the pass takes picture f, plus or minus picture g (-1: none)
    bool   sub;
    bool   fresh;   // f is new: raw in front of this pass, written back after norm and SiLU
    int8_t to;      // output picture the results are added to; -1: first pass (nothing there yet), 2: both, q1 + results and q1 - results
} ws_pass_t;

static const ws_pass_t ws_pair[4] = { { 2, 1, false, true, -1 }, { 2, 1, true, false, 2 }, { 0, 2, true, false, 0 }, { 3, 1, true, true, 1 } };
static const ws_pass_t ws_row[3]  = { { 0, -1, false, false, -1 }, { 1, -1, false, false, 0 }, { 2, -1, false, true, 0 } };

static int wm_conv_split(struct htp_ops_context * octx, uint32_t W, uint32_t H, uint32_t c, uint32_t n, bool pair, uint32_t fuse) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t wt = W / 32, wbt = hmx_ceil_div(W, 128), ct = c / 32, nt = n / 32, np = 6, K = np * 3 * ct, passes = pair ? 4 : 3, planes = pair ? 3 : 1;
    const size_t   row = (size_t) wt * ct * WM_TILE, pic = H * row, o_row = (size_t) wt * nt * WM_TILE, o_pic = H * o_row;
    uint8_t * const rd = (fuse & 1) ? (uint8_t *) octx->src[3]->data : NULL, * const res = (fuse & 8) ? (uint8_t *) octx->src[(fuse & 1) ? 4 : 3]->data : NULL;
    uint8_t * const xd = (uint8_t *) x->data, * const od = (uint8_t *) dst->data, * const q1 = res ? rd : od;
    const uint32_t R = x->ne[1] / (W * H), first = (uint32_t) octx->op_params[6], valid = octx->op_params[7] ? (uint32_t) octx->op_params[7] : W;
    const size_t   slot = (size_t) np * wbt * ct * WM_TILE, p_size = (size_t) np * wbt * nt * WM_TILE;
    uint8_t *       p      = (uint8_t *) ctx->vtcm_base;
    uint8_t * const ring   = vtcm_seq_alloc(&p, WX_R * slot);
    uint8_t * const raw    = vtcm_seq_alloc(&p, 2 * (pair ? 2 : 1) * row);
    __fp16 * const  wb_    = (__fp16 *) vtcm_seq_alloc(&p, (size_t) nt * K * WM_TILE);
    uint8_t * const prod   = vtcm_seq_alloc(&p, 2 * p_size);
    uint8_t * const out    = vtcm_seq_alloc(&p, 2 * planes * o_row);
    __fp16 * const  scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    HVX_Vector * const gb  = (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) (ct + 2 * nt) * 128);  // gamma, bias, zeros
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-conv: split: fast memory overflow: used %zu budget %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base), (size_t) ctx->vtcm_size);
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    for (uint32_t i = 0; i < (ct + 2 * nt) * 32; ++i) {
        ((__fp16 *) gb)[2 * i] = ((__fp16 *) gb)[2 * i + 1] = (i < c ? (fuse & 1) : i < c + n ? (fuse & 4) : 0) ? ((const __fp16 *) octx->src[2]->data)[i] : (__fp16) 0;
    }
    wm_dma_t  d = { ctx->dma[0], 0, 0 };
    wx_job_t  job[2];
    uint32_t  in_seq[2] = { 0, 0 }, out_seq[2] = { 0, 0 }, act_seq = 0;
    wx_back_t wb;
    worker_pool_set_spin(ctx->worker_pool, 400);

#define WS_SLOT(y) (ring + (size_t) ((y) % WX_R) * slot)
#define WS_RAW(y)  (raw + (size_t) ((y) % 2) * (pair ? 2 : 1) * row)
#define WS_OUT(y)  (out + (size_t) ((y) % 2) * planes * o_row)
#define WS_ROW(y)  ((y) < H ? (const __fp16 *) WS_SLOT(y) : NULL)  /* y = -1 wraps to a large number */
#define WS_GET(to_, from_) wm_push(&d, to_, from_, row, row, row, 1)
#define WS_FETCH(y)                                                                                                          \
    do {                                                                                                                     \
        if (act && (y) >= 2) {                                                                                               \
            wm_wait(&d, act_seq);  /* row y - 2 is still being written back from this place */                               \
        }                                                                                                                    \
        in_seq[(y) % 2] = WS_GET(WS_RAW(y), act ? rd + (s->f - 2) * pic + (y) * row : xd + (first + s->f) % R * pic + (y) * row); \
        if (s->g >= 0) {                                                                                                     \
            in_seq[(y) % 2] = WS_GET(WS_RAW(y) + row, xd + (first + s->g) % R * pic + (y) * row);                            \
        }                                                                                                                    \
    } while (0)
// what the results of row y are added to goes where those of row y - 2 are on their way out
#define WS_OLD(y)                                                                                                            \
    do {                                                                                                                     \
        const uint8_t * o0_ = s->to == 2 || (s->to < 0 && !pair) ? res : s->to >= 0 ? od + s->to * o_pic : NULL;             \
        if (o0_) {                                                                                                           \
            out_seq[(y) % 2] = wm_push_after(&d, WS_OUT(y), o0_ + (y) * o_row, o_row, o_row, o_row, 1);                      \
        }                                                                                                                    \
        if (s->to == 2) {                                                                                                    \
            out_seq[(y) % 2] = (o0_ ? wm_push : wm_push_after)(&d, WS_OUT(y) + 2 * o_row, q1 + (y) * o_row, o_row, o_row, o_row, 1); \
            if (res) {                                                                                                       \
                out_seq[(y) % 2] = wm_push(&d, WS_OUT(y) + o_row, res + o_pic + (y) * o_row, o_row, o_row, o_row, 1);        \
            }                                                                                                                \
        }                                                                                                                    \
    } while (0)
#define WS_VEC(yi, yo)                                                                                                       \
    do {                                                                                                                     \
        WM_LAP(5);                                                                                                           \
        if ((yi) < H) {                                                                                                      \
            wm_wait(&d, in_seq[(yi) % 2]);                                                                                   \
        }                                                                                                                    \
        if ((yo) < H) {                                                                                                      \
            wm_wait(&d, out_seq[(yo) % 2]);                                                                                  \
        }                                                                                                                    \
        WM_LAP(2);                                                                                                           \
        wx_vec_t v_ = { .raw = (yi) < H ? (const HVX_Vector *) WS_RAW(yi) : NULL, .sums = (HVX_Vector *) WS_SLOT(yi),         \
                        .prod = (yo) < H ? (const HVX_Vector *) (prod + (size_t) ((yo) % 2) * p_size) : NULL, .out = (HVX_Vector *) WS_OUT(yo), \
                        .wt = wt, .wb = wbt, .kt = 1, .ct = ct, .nt = nt, .res = s->to == 2 || (s->to < 0 && !pair) ? res != NULL : s->to >= 0, \
                        .n_act = 1, .gamma = gb, .bias = gb + ct + (s->to < 0 ? 0 : nt),                                      \
                        .cut = hmx_ceil_div(valid % 32 ? valid % 32 : 32, 2), .raw2 = s->g >= 0 ? (const HVX_Vector *) (WS_RAW(yi) + row) : NULL, .sub = s->sub, \
                        .out2 = s->to == 2 ? (HVX_Vector *) (WS_OUT(yo) + o_row) : NULL, .base = (const HVX_Vector *) (WS_OUT(yo) + 2 * o_row) }; \
        if (act && (yi) < H) {                                                                                               \
            v_.act = (HVX_Vector *) WS_RAW(yi);                                                                              \
            wb = (wx_back_t) { &d, xd + (size_t) (yi) * row, v_.act, pic, row, first + s->f, R, 1, &act_seq };               \
            v_.after_act = wx_back_fn, v_.after_arg = &wb;                                                                   \
        }                                                                                                                    \
        worker_pool_run_func(ctx->worker_pool, wx_vec_fn, &v_, octx->n_threads);                                             \
        WM_LAP(0);                                                                                                           \
    } while (0)

    wm_lap_t = hex_get_cycles();
    for (uint32_t i = 0; i < passes; ++i) {
        const ws_pass_t * const s   = (pair ? ws_pair : ws_row) + i;
        const bool              act = s->fresh && (fuse & 1);
        for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
            WS_FETCH(y);
        }
        const uint32_t w_seq = wm_fetch_w(&d, wb_, (const uint8_t *) w->data, K, i * nt, nt, 0, K);
        for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
            WS_VEC(y, H);
            if (y + 2 < H) {
                WS_FETCH(y + 2);
            }
        }
        WS_OLD(0);
        WM_LAP(5);
        wm_wait(&d, w_seq);
        WM_LAP(2);
        for (uint32_t y = 0; y <= H; ++y) {  // job y goes in, job y - 1 comes out
            if (y < H) {
                job[y % 2] = (wx_job_t) { (__fp16 *) (prod + (size_t) (y % 2) * p_size), { WS_ROW(y - 1), WS_ROW(y), WS_ROW(y + 1) }, wb_, scales, np, wbt, nt, ct, 3 };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wx_job_fn, &job[y % 2]));
            }
            if (y) {
                WM_LAP(5);
                hmx_queue_pop(ctx->hmx_queue);
                WM_LAP(3);
            }
            if (y || y + 2 < H) {
                WS_VEC(y + 2, y - 1);
            }
            if (y) {
                uint8_t * const o = s->to < 0 ? (pair ? q1 : od) : s->to == 2 ? od : od + s->to * o_pic;
                out_seq[(y - 1) % 2] = wm_push(&d, o + (size_t) (y - 1) * o_row, WS_OUT(y - 1), o_row, o_row, o_row, 1);
                if (s->to == 2) {
                    out_seq[(y - 1) % 2] = wm_push(&d, od + o_pic + (size_t) (y - 1) * o_row, WS_OUT(y - 1) + o_row, o_row, o_row, o_row, 1);
                }
            }
            if (y + 1 < H) {
                WS_OLD(y + 1);
            }
            if (y + 4 < H) {
                WS_FETCH(y + 4);
            }
        }
        wm_drain(&d);
        WM_LAP(2);
    }
#undef WS_SLOT
#undef WS_RAW
#undef WS_OUT
#undef WS_ROW
#undef WS_GET
#undef WS_FETCH
#undef WS_OLD
#undef WS_VEC
    worker_pool_set_spin(ctx->worker_pool, 0);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    WM_LAP(5);
    return 0;
}

// Nearest 2x upsampling and the 3 x 3 convolution behind it (op param [4] = 7), with bias. The pixels of a pair are equal, so for a small row s
//   out[2 i] = S s[i] + w- (s[i - 1] - s[i])      out[2 i + 1] = S s[i] + w+ (s[i + 1] - s[i])      S = w- + w0 + w+
// three products for two outputs, along the columns as well: 9 for 4 pixels, half of what F(4,3) along the row needs, with no factors but 1.
// One matrix row = one pixel of the small picture. x [c, W' * H / 2], W' = W / 2 up to a multiple of 32, zeros in the padding. Weights
// [9 c, n], inputs ordered (row S - +, column S - +, channel).
typedef struct {
    const HVX_Vector * m[3];  // rows y - 1, y, y + 1 of the small picture, [row tile][channel tile]; m[1] = NULL: no input row this time
    HVX_Vector *       sums;  // [row S - +][column S - +][row tile][channel tile]
    const HVX_Vector * prod;  // the same with output tiles, NULL = no output rows
    HVX_Vector *       out;   // [2 rows][row tile][output tile]
    uint32_t           wt, wo, ct, nt;  // row tiles: small, large picture
    const HVX_Vector * bias;
} wu_vec_t;

static void wu_vec_fn(unsigned int n, unsigned int i, void * data) {
    const wu_vec_t * a  = (const wu_vec_t *) data;
    const uint32_t   wt = a->wt, ct = a->ct, nt = a->nt;
    const HVX_Vector zero = Q6_V_vzero();
#define HF(x) Q6_Vhf_equals_Vqf16(x)
    if (a->prod) {
        const size_t ps = (size_t) wt * nt * 16;
        for (uint32_t u = wt * nt * i / n; u < wt * nt * (i + 1) / n; ++u) {
            const uint32_t     x = u / nt, c = u % nt;
            const HVX_Vector * m = a->prod + (size_t) u * 16, bias = a->bias[c];
            HVX_Vector *       o = a->out + (size_t) (2 * x * nt + c) * 16;
            const size_t       right = (size_t) nt * 16, below = (size_t) a->wo * nt * 16;
            for (uint32_t t = 0; t < 16; t += 2) {  // two output vectors of each row side by side
                HVX_Vector v[9][2], e[2][2][2];
                _Pragma("clang loop unroll(full)") for (int k = 0; k < 9; ++k) WX_EACH(2) v[k][j] = m[k * ps + t + j];
                WX_EACH(2) v[0][j] = Q6_Vqf16_vadd_VhfVhf(v[0][j], bias);
                _Pragma("clang loop unroll(full)") for (int b = 0; b < 2; ++b) {
                    WX_EACH(2) e[0][b][j] = Q6_Vqf16_vadd_Vqf16Vhf(v[0][j], v[1 + b][j]);
                }
                _Pragma("clang loop unroll(full)") for (int b = 1; b >= 0; --b) {
                    HVX_Vector r[2][2];
                    WX_EACH(2) r[0][j] = Q6_Vqf16_vadd_VhfVhf(v[3][j], v[4 + b][j]);
                    WX_EACH(2) r[1][j] = Q6_Vqf16_vadd_VhfVhf(v[6][j], v[7 + b][j]);
                    WX_EACH(2) e[1][b][j] = HF(Q6_Vqf16_vadd_Vqf16Vqf16(e[0][b][j], r[1][j]));
                    WX_EACH(2) e[0][b][j] = HF(Q6_Vqf16_vadd_Vqf16Vqf16(e[0][b][j], r[0][j]));
                }
                HVX_Vector * q = t < 8 ? o + 2 * t : 2 * x + 1 < a->wo ? o + right + 2 * t - 16 : NULL;
                if (q) {
                    _Pragma("clang loop unroll(full)") for (int r = 0; r < 2; ++r) {
                        WX_EACH(2) q[r * below + 2 * j]     = Q6_Vh_vshuffe_VhVh(e[r][1][j], e[r][0][j]);
                        WX_EACH(2) q[r * below + 2 * j + 1] = Q6_Vh_vshuffo_VhVh(e[r][1][j], e[r][0][j]);
                    }
                }
            }
        }
    }
    if (a->m[1]) {
        const size_t    ps = (size_t) wt * ct * 16;
        const ptrdiff_t nb = (ptrdiff_t) ct * 16;
        for (uint32_t u = wt * ct * i / n; u < wt * ct * (i + 1) / n; ++u) {
            const uint32_t     x = u / ct;
            const HVX_Vector * m = a->m[1] + (size_t) u * 16;
            for (int r = 0; r < 3; ++r) {
                const HVX_Vector * d = r ? a->m[r == 1 ? 0 : 2] + (size_t) u * 16 : NULL;
                HVX_Vector *       o = a->sums + (size_t) (r * 3) * ps + (size_t) u * 16;
#define M(v) (d ? HF(Q6_Vqf16_vsub_VhfVhf(d[v], m[v])) : m[v])
                // the pixel in front of each of the two of a vector, which is also the one behind each of the vector before
                HVX_Vector cur = M(0), front = Q6_Vh_vshuffe_VhVh(cur, x ? Q6_Vuw_vlsr_VuwR(M(15 - nb), 16) : zero);
                for (int j = 0; j < 16; ++j) {
                    const HVX_Vector next = j < 15 ? M(j + 1) : x + 1 < wt ? M(nb) : zero, back = Q6_Vh_vshuffe_VhVh(next, Q6_Vuw_vlsr_VuwR(cur, 16));
                    o[j]          = cur;
                    o[ps + j]     = HF(Q6_Vqf16_vsub_VhfVhf(front, cur));
                    o[2 * ps + j] = HF(Q6_Vqf16_vsub_VhfVhf(back, cur));
                    cur = next, front = back;
                }
#undef M
            }
        }
    }
#undef HF
}

#define WU_R 5
static int wm_conv_up(struct htp_ops_context * octx, uint32_t W, uint32_t H, uint32_t c, uint32_t n) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t  wo = W / 32, wt = hmx_ceil_div(W, 64), ct = c / 32, nt = n / 32, h = H / 2, K = 9 * ct;
    const size_t    row = (size_t) wt * ct * WM_TILE, p_size = (size_t) 9 * wt * nt * WM_TILE, o_row = (size_t) wo * nt * WM_TILE;
    uint8_t *       p      = (uint8_t *) ctx->vtcm_base;
    uint8_t * const raw    = vtcm_seq_alloc(&p, (WU_R + 1) * row);  // the last one: zeros
    uint8_t * const sums   = vtcm_seq_alloc(&p, 2 * 9 * row);
    __fp16 * const  wb     = (__fp16 *) vtcm_seq_alloc(&p, (size_t) nt * K * WM_TILE);
    uint8_t * const prod   = vtcm_seq_alloc(&p, 2 * p_size);
    uint8_t * const out    = vtcm_seq_alloc(&p, 2 * 2 * o_row);
    __fp16 * const  scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    HVX_Vector * const bias = (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) nt * 128);
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-conv: upsampling: fast memory overflow: used %zu budget %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base), (size_t) ctx->vtcm_size);
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    memset(raw + WU_R * row, 0, row);
    for (uint32_t i = 0; i < n; ++i) {
        ((__fp16 *) bias)[2 * i] = ((__fp16 *) bias)[2 * i + 1] = ((const __fp16 *) octx->src[2]->data)[c + i];
    }
    wm_dma_t d = { ctx->dma[0], 0, 0 };
    wx_job_t job[2];
    uint32_t in_seq[WU_R] = { 0 }, out_seq[2] = { 0, 0 };
    worker_pool_set_spin(ctx->worker_pool, 400);
#define WU_ROW(y)   ((const HVX_Vector *) (raw + (size_t) ((y) < h ? (y) % WU_R : WU_R) * row))  /* y = -1 wraps to a large number */
#define WU_FETCH(y) in_seq[(y) % WU_R] = wm_push(&d, raw + (size_t) ((y) % WU_R) * row, (const uint8_t *) x->data + (size_t) (y) * row, row, row, row, 1)
#define WU_VEC(yi, yo)                                                                                                                          \
    do {                                                                                                                                        \
        WM_LAP(5);                                                                                                                              \
        if ((yi) < h) {                                                                                                                         \
            wm_wait(&d, in_seq[hex_smin((yi) + 1, h - 1) % WU_R]);                                                                              \
        }                                                                                                                                       \
        if ((yo) < h) {                                                                                                                         \
            wm_wait(&d, out_seq[(yo) % 2]);                                                                                                     \
        }                                                                                                                                       \
        WM_LAP(2);                                                                                                                              \
        wu_vec_t v_ = { { WU_ROW((yi) - 1), (yi) < h ? WU_ROW(yi) : NULL, WU_ROW((yi) + 1) }, (HVX_Vector *) (sums + (size_t) ((yi) % 2) * 9 * row), \
                        (yo) < h ? (const HVX_Vector *) (prod + (size_t) ((yo) % 2) * p_size) : NULL, (HVX_Vector *) (out + (size_t) ((yo) % 2) * 2 * o_row), \
                        wt, wo, ct, nt, bias };                                                                                                 \
        worker_pool_run_func(ctx->worker_pool, wu_vec_fn, &v_, octx->n_threads);                                                                \
        WM_LAP(0);                                                                                                                              \
    } while (0)
    wm_lap_t = hex_get_cycles();
    for (uint32_t y = 0; y < hex_smin(h, 2); ++y) {
        WU_FETCH(y);
    }
    const uint32_t w_seq = wm_fetch_w(&d, wb, (const uint8_t *) w->data, K, 0, nt, 0, K);
    for (uint32_t y = 2; y < hex_smin(h, 4); ++y) {
        WU_FETCH(y);
    }
    WU_VEC(0, h);
    wm_wait(&d, w_seq);
    WM_LAP(2);
    for (uint32_t y = 0; y <= h; ++y) {  // job y goes in, job y - 1 comes out
        if (y < h) {
            job[y % 2] = (wx_job_t) { (__fp16 *) (prod + (size_t) (y % 2) * p_size), { (const __fp16 *) (sums + (size_t) (y % 2) * 9 * row) }, wb, scales, 9, wt, nt, ct, 1 };
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wx_job_fn, &job[y % 2]));
        }
        if (y) {
            WM_LAP(5);
            hmx_queue_pop(ctx->hmx_queue);
            WM_LAP(3);
        }
        if (y || y + 1 < h) {
            WU_VEC(y + 1, y - 1);
        }
        if (y) {
            out_seq[(y - 1) % 2] = wm_push(&d, (uint8_t *) dst->data + (size_t) (2 * (y - 1)) * o_row, out + (size_t) ((y - 1) % 2) * 2 * o_row, o_row, o_row, o_row, 2);
        }
        if (y + 4 < h) {
            WU_FETCH(y + 4);  // in the place of row y - 1
        }
    }
    wm_drain(&d);
    WM_LAP(2);
#undef WU_ROW
#undef WU_FETCH
#undef WU_VEC
    worker_pool_set_spin(ctx->worker_pool, 0);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    WM_LAP(5);
    return 0;
}

// 1 x 1 convolution over kt pictures of a ring (op param [4] = 3), with bias: every output pixel = W . (its channels in the kt
// pictures, 1). Weights [kt * c + 32, n], the last 32 inputs are the bias tile (its first input holds the bias). When n is a
// multiple of the channels of dst, the outputs are that many pictures one after the other (a time convolution that doubles the
// number of pictures).
typedef struct {
    __fp16 *       c;
    const __fp16 * a, * one, * b, * scales;
    uint32_t       wt, kt, ct, nt;
} w1_job_t;

static void w1_job_fn(void * data) {
    const w1_job_t * job = (const w1_job_t *) data;
    const uint32_t   ct = job->ct, range = 2048u * ct - 1;
    hmx_job_begin(job->scales);
    for (uint32_t i = 0; i < job->wt; ++i) {
        const __fp16 * w = job->b;
        for (uint32_t j = 0; j < job->nt; ++j) {
            for (uint32_t t = 0; t < job->kt; ++t, w += (size_t) ct * WM_ELMS) {
                Q6_activation_hf_mxmem_RR_deep((unsigned int) (job->a + (size_t) (t * job->wt + i) * ct * WM_ELMS), range);
                Q6_weight_hf_mxmem_RR((unsigned int) w, range);
            }
            Q6_activation_hf_mxmem_RR_deep((unsigned int) job->one, 2047);
            Q6_weight_hf_mxmem_RR((unsigned int) w, 2047);
            w += WM_ELMS;
            hmx_store_hf(job->c + (size_t) (i * job->nt + j) * WM_ELMS);
        }
    }
}

static int wm_conv_1(struct htp_ops_context * octx, uint32_t W, uint32_t H, uint32_t kt) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t c = x->ne[0], n = w->ne[1], nd = dst->ne[0], wt = W / 32, ct = c / 32, nt = n / 32, K = kt * ct + 1;
    if (!wm_tensor_ok(x, true, c) || !wm_tensor_ok(dst, true, nd) || c % 32 || nd % 32 || n % nd || ct > 32 || w->ne[0] != K * 32 || x->ne[1] % (W * H) ||
        x->ne[1] < kt * W * H || dst->ne[1] != n / nd * W * H) {
        WM_FAIL("wm-conv: 1 x 1: shapes do not fit: c %u n %u W %u H %u kt %u", c, n, W, H, kt);
    }
    const size_t    row = (size_t) wt * ct * WM_TILE, o_size = (size_t) wt * nt * WM_TILE, o_row = (size_t) nd / 32 * WM_TILE;
    uint8_t *       p      = (uint8_t *) ctx->vtcm_base;
    __fp16 * const  wv     = (__fp16 *) vtcm_seq_alloc(&p, (size_t) nt * K * WM_TILE);
    uint8_t * const raw    = vtcm_seq_alloc(&p, 2 * kt * row);
    uint8_t * const out    = vtcm_seq_alloc(&p, 2 * o_size);
    __fp16 * const  one    = (__fp16 *) vtcm_seq_alloc(&p, WM_TILE);
    __fp16 * const  scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-conv: 1 x 1: fast memory overflow");
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    for (uint32_t j = 0; j < 16; ++j) {  // rows of (1, 0, 0, ..)
        ((HVX_Vector *) one)[j] = Q6_V_vand_QR(Q6_Q_vsetq_R(4), 0x3c003c00);
    }
    wm_dma_t        d      = { ctx->dma[0], 0, 0 };
    const uint32_t  first = (uint32_t) octx->op_params[6], R = x->ne[1] / (W * H);
    uint32_t        in_seq[2] = { 0, 0 }, out_seq[2] = { 0, 0 };
#define W1_FETCH(y) in_seq[(y) % 2] = wx_ring(&d, raw + (size_t) ((y) % 2) * kt * row, (uint8_t *) x->data + (size_t) (y) * row, first, R, kt, (size_t) H * row, row, false)
    const uint32_t w_seq = wm_fetch_w(&d, wv, (const uint8_t *) w->data, K, 0, nt, 0, K);
    for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
        W1_FETCH(y);
    }
    wm_wait(&d, w_seq);
    for (uint32_t y = 0; y < H; ++y) {
        uint8_t * const o   = out + (size_t) (y % 2) * o_size;
        w1_job_t        job = { (__fp16 *) o, (const __fp16 *) (raw + (size_t) (y % 2) * kt * row), one, wv, scales, wt, kt, ct, nt };
        wm_wait(&d, in_seq[y % 2]);
        if (y >= 2) {
            wm_wait(&d, out_seq[y % 2]);
        }
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(w1_job_fn, &job));
        hmx_queue_pop(ctx->hmx_queue);
        for (uint32_t t = 0; t < n / nd; ++t) {
            out_seq[y % 2] = wm_push(&d, (uint8_t *) dst->data + (size_t) (t * H + y) * wt * o_row, o + t * o_row, o_row, (size_t) nt * WM_TILE, o_row, wt);
        }
        if (y + 2 < H) {
            W1_FETCH(y + 2);
        }
    }
#undef W1_FETCH
    wm_drain(&d);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    return 0;
}

// Rows of a picture padded from [7] to W pixels to rows without padding (op param [4] = 4), or back with zeros in the padding ([5] = 1).
// src[0] = F16 [c] is added on the way (packing only). Steps of 16 pixels = half a tile, so [7] must be a multiple of 16; the
// whole picture goes through fast memory at once.
typedef struct {
    const HVX_Vector * in;
    HVX_Vector *       out;
    const HVX_Vector * add;
    uint32_t           H, hp, hv, ct;  // half tiles per row: padded, valid
    bool               back;
} wp_t;

static void wp_fn(unsigned int n, unsigned int i, void * data) {
    const wp_t * a = (const wp_t *) data;
    for (uint32_t y = a->H * i / n; y < a->H * (i + 1) / n; ++y) {
        for (uint32_t h = 0; h < (a->back ? a->hp : a->hv); ++h) {
            const uint32_t pad = y * a->hp + h, tight = y * a->hv + h, from = a->back ? tight : pad, to = a->back ? pad : tight;
            for (uint32_t c = 0; c < a->ct; ++c) {
                const HVX_Vector * s = a->in + (size_t) (from / 2 * a->ct + c) * 16 + from % 2 * 8;
                HVX_Vector *       o = a->out + (size_t) (to / 2 * a->ct + c) * 16 + to % 2 * 8;
                for (int j = 0; j < 8; ++j) {
                    o[j] = h >= a->hv ? Q6_V_vzero() : a->back ? s[j] : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(s[j], a->add[c]));
                }
            }
        }
    }
}

static int wm_repack(struct htp_ops_context * octx, uint32_t W, uint32_t H) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const add = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t c = x->ne[0], ct = c / 32, valid = (uint32_t) octx->op_params[7];
    const bool     back = octx->op_params[5] == 1;
    const uint32_t tight = hex_align_up(valid * H, 32), n_in = back ? tight : W * H, n_out = back ? W * H : tight;
    const size_t   in_size = (size_t) n_in * c * 2, out_size = (size_t) n_out * c * 2;
    if (!wm_tensor_ok(x, true, c) || !wm_tensor_ok(dst, true, c) || c % 32 || x->ne[1] != n_in || dst->ne[1] != n_out || !valid || valid % 16 || valid > W ||
        !add->data || add->type != HTP_TYPE_F16 || add->ne[0] != c || in_size + out_size + (size_t) ct * 128 > ctx->vtcm_size) {
        WM_FAIL("wm-conv: packing: shapes do not fit: c %u W %u H %u valid %u", c, W, H, valid);
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    uint8_t *          p   = (uint8_t *) ctx->vtcm_base;
    uint8_t * const    in  = vtcm_seq_alloc(&p, in_size), * const out = vtcm_seq_alloc(&p, out_size);
    HVX_Vector * const av  = (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) ct * 128);
    for (uint32_t i = 0; i < c; ++i) {
        ((__fp16 *) av)[2 * i] = ((__fp16 *) av)[2 * i + 1] = ((const __fp16 *) add->data)[i];
    }
    if (tight != valid * H) {  // the rows that fill the last tile
        memset(out + out_size - (size_t) ct * WM_TILE, 0, (size_t) ct * WM_TILE);
    }
    wm_dma_t     d   = { ctx->dma[0], 0, 0 };
    const size_t row = (size_t) ct * WM_TILE;
    wm_wait(&d, wm_push(&d, in, (const uint8_t *) x->data, row, row, row, n_in / 32));
    wp_t a = { (const HVX_Vector *) in, (HVX_Vector *) out, av, H, W / 16, valid / 16, ct, back };
    worker_pool_run_func(ctx->worker_pool, wp_fn, &a, octx->n_threads);
    wm_wait(&d, wm_push(&d, (uint8_t *) dst->data, out, row, row, row, n_out / 32));
    return 0;
}

static int wm_conv(struct htp_ops_context * octx) {
    extern int g_mm_nc;
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t W = (uint32_t) octx->op_params[1], H = (uint32_t) octx->op_params[2], kt = (uint32_t) octx->op_params[3], nc = (uint32_t) g_mm_nc;
    if (!w || !x || w->type != HTP_TYPE_F16 || !(w->data | w->flags >> 24) || w->data % 128 || !W || W % 32 || !H || (kt != 1 && kt != 3) || !nc || nc % 32) {
        WM_FAIL("wm-conv: weights F16 in tile order, W a multiple of 32, 1 or 3 pictures");
    }
    if (octx->op_params[4] == 3) {
        return wm_conv_1(octx, W, H, kt);
    }
    if (octx->op_params[4] == 4) {
        return wm_repack(octx, W, H);
    }
    if (octx->op_params[4] == 7) {
        const uint32_t c_ = x->ne[0], n_ = dst->ne[0];
        if (!wm_tensor_ok(x, true, c_) || !wm_tensor_ok(dst, true, n_) || c_ % 32 || n_ % 32 || H % 2 || kt != 1 || x->ne[1] != hex_align_up(W / 2, 32) * (H / 2) || dst->ne[1] != W * H ||
            w->ne[0] != 9 * c_ || w->ne[1] != n_ || !octx->src[2] || !octx->src[2]->data || octx->src[2]->type != HTP_TYPE_F16 || octx->src[2]->ne[0] != c_ + n_) {
            WM_FAIL("wm-conv: upsampling: shapes do not fit: c %u n %u W %u H %u", c_, n_, W, H);
        }
        return octx->flags & HTP_OPFLAGS_SKIP_COMPUTE ? 0 : wm_conv_up(octx, W, H, c_, n_);
    }
    const uint32_t c = x->ne[0], n = dst->ne[0], split = octx->op_params[4] == 5 ? 3 : octx->op_params[4] == 6 ? 4 : 0;  // split: passes over the picture
    const uint32_t fast = split ? split - 2 : (uint32_t) octx->op_params[4], pics = fast == 2 ? 4 : kt, opics = fast == 2 ? 2 : 1;
    if (!wm_tensor_ok(x, true, c) || !wm_tensor_ok(dst, true, n) || c % 32 || n % 32 || nc > n || fast > 2 || (fast == 2 && kt != 3) || (!fast && x->ne[1] != pics * W * H) ||
        dst->ne[1] != opics * W * H || w->ne[0] != (split ? 18 : fast == 2 ? 72 : kt * (fast ? 18 : 9)) * c || w->ne[1] != (split ? split * n : n) ||
        (split && (kt != 3 || octx->op_params[5] & (2 | 16) || (octx->op_params[5] & 9) == 8 || (split == 4 && octx->op_params[5] & 8 && n > c)))) {
        WM_FAIL("wm-conv: shapes do not fit: c %u n %u W %u H %u kt %u nc %u", c, n, W, H, kt, nc);
    }
    const uint32_t fuse = (uint32_t) octx->op_params[5];
    if (fuse) {
        const struct htp_tensor * const gb = octx->src[2], * const raw = (fuse & 1) ? octx->src[3] : NULL, * const res = (fuse & 8) ? octx->src[(fuse & 1) ? 4 : 3] : NULL;
        if (!fast || fuse > 31 || (fuse & 3) == 3 || ((fuse & 2) && nc != n) || ((fuse & 16) && (fuse & 3 || kt != 1 || H % 2)) || !gb || !gb->data || gb->type != HTP_TYPE_F16 || gb->ne[0] != c + n ||
            ((fuse & 1) && (!wm_tensor_ok(raw, true, c) || raw->ne[1] != opics * W * H)) || ((fuse & 8) && (!wm_tensor_ok(res, true, n) || res->ne[1] != dst->ne[1]))) {
            WM_FAIL("wm-conv: fused steps %u do not fit", fuse);
        }
    }
    if (fast) {
        const uint32_t pic = fuse & 16 ? hex_align_up(W / 2, 32) * (H / 2) : W * H, R = x->ne[1] / pic, valid = (uint32_t) octx->op_params[7];
        if (x->ne[1] % pic || R < ((fuse & 1) && nc == n && !split ? pics - opics : pics) || octx->op_params[6] < 0 || valid > W || valid % 2 || (valid && valid + 32 <= W)) {
            WM_FAIL("wm-conv: a ring of %u pictures, %u needed, valid width %u of %u", R, pics, valid, W);
        }
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    if (split) {
        return wm_conv_split(octx, W, H, c, n, split == 4, fuse);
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
        const uint32_t w_seq = wm_fetch_w(&d, wb, (const uint8_t *) w->data, K, n0 / 32, cols, 0, K);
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

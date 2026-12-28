// wm-conv.h: a 3 x 3 convolution on the matrix unit (wm-linear.h, layout bit 2048 alone), for the decoders of the world models.
//   dst [n, W * H] = conv(x), zero border, stride 1; x holds kt pictures (oldest first), so kt = 3 is a causal 3 x 3 x 3
//   convolution for one output picture and kt = 1 a plain 3 x 3 one
// Pictures are F16 in tile order, one matrix row per pixel: x [c, kt * W * H], W a multiple of 32. The weights are the matrix
// of the same product after an explicit unfold: F16 in tile order [kt * 9 * c, n], inputs ordered (picture, dy, dx, channel).
// op params: [1] W, [2] H, [3] kt, [4] 1, 2 = the fast algorithms below, [11] output channels per pass over the picture.
//
// Nothing is unfolded in memory. A row or a picture up or down is another tile address; only a step to the left or right
// moves pixels inside a tile, so fast memory holds every input tile three times (shifted by -1, 0, +1 pixels). A ring of
// WC_R picture rows slides down the picture: rows y - 1 .. y + 1 are read by the matrix unit, y + 2 is being shifted by the
// vector threads, y + 3 is on its way from memory. The weights (0.5 - 2.7 MB per pass) stay in fast memory for the pass.
// shortcut: no bias, no fused norm / SiLU, W a multiple of 32 (44 x 80 pictures need padding); add when a decoder is wired up.
#ifndef WM_CONV_H
#define WM_CONV_H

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
#define WX_R 4

typedef struct {
    const HVX_Vector * raw;   // [picture][row tile][channel tile], NULL = no input row this time
    HVX_Vector *       sums;  // [point][block tile][picture][channel tile]; pair: [point][time sum][block tile][channel tile]
    const HVX_Vector * prod;  // [point][block tile][output tile], pair: [point][time sum][block tile][output tile]; NULL = no output row
    HVX_Vector *       out;   // [picture][row tile][output tile]
    uint32_t           wt, wb, kt, ct, nt;
    bool               pair;
} wx_vec_t;

static void wx_vec_fn(unsigned int n, unsigned int i, void * data) {
    const wx_vec_t * a  = (const wx_vec_t *) data;
    const uint32_t   wt = a->wt, ct = a->ct, nt = a->nt;
    const HVX_Vector c2 = Q6_Vh_vsplat_R(0x4000), c4 = Q6_Vh_vsplat_R(0x4400), c8 = Q6_Vh_vsplat_R(0x4800);
#define QA(x, y) Q6_Vqf16_vadd_Vqf16Vqf16(x, y)
#define QS(x, y) Q6_Vqf16_vsub_Vqf16Vqf16(x, y)
#define HA(x, y) Q6_Vqf16_vadd_VhfVhf(x, y)
#define HS(x, y) Q6_Vqf16_vsub_VhfVhf(x, y)
#define HF(x)    Q6_Vhf_equals_Vqf16(x)
#define MQ(x, c) Q6_Vqf16_vmpy_Vqf16Vhf(x, c)
    // the sums along the row of one tile: M(v) = vector v of the tile, PREV / NEXT = last / first vector of its neighbours
#define WX_SUMS(M, PREV, NEXT, o, ps)                                                                                                    \
    do {                                                                                                                                 \
        HVX_Vector prev = PREV, a0 = M(0);                                                                                               \
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {                                                                 \
            const HVX_Vector a1 = M(4 * j + 1), a2 = M(4 * j + 2), a3 = M(4 * j + 3), nx = j < 3 ? M(4 * j + 4) : NEXT;                    \
            const HVX_Vector d0 = Q6_Vh_vshuffo_VhVh(a1, prev), d1 = Q6_Vh_vshuffe_VhVh(a2, a0), d2 = Q6_Vh_vshuffo_VhVh(a2, a0);         \
            const HVX_Vector d3 = Q6_Vh_vshuffe_VhVh(a3, a1), d4 = Q6_Vh_vshuffo_VhVh(a3, a1), d5 = Q6_Vh_vshuffe_VhVh(nx, a2);           \
            const HVX_Vector r = HS(d4, d2), s = MQ(HS(d3, d1), c2);                                                                     \
            const HVX_Vector p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(d2, m4), d4);                                               \
            const HVX_Vector q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(d1, m4), d3);                                               \
            (o)[j]          = HF(QA(MQ(HS(d0, d2), c4), r));                                                                             \
            (o)[ps + j]     = HF(QA(p, q));                                                                                              \
            (o)[2 * ps + j] = HF(QS(p, q));                                                                                              \
            (o)[3 * ps + j] = HF(QA(r, s));                                                                                              \
            (o)[4 * ps + j] = HF(QS(r, s));                                                                                              \
            (o)[5 * ps + j] = HF(QA(MQ(HS(d1, d3), c4), HS(d5, d3)));                                                                    \
            prev = a3, a0 = nx;                                                                                                          \
        }                                                                                                                                \
    } while (0)
    // four pixel pairs times two blocks: the results of one tile from the six products M(point, j)
#define WX_RESULTS(M, o)                                                                                                                 \
    do {                                                                                                                                 \
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {                                                                 \
            const HVX_Vector m1 = M(1, j), m2 = M(2, j), m3 = M(3, j), m4_ = M(4, j);                                                     \
            const HVX_Vector p = HA(m1, m2), q = HA(m3, m4_), r = HS(m1, m2), s = HS(m3, m4_);                                           \
            const HVX_Vector y0 = HF(Q6_Vqf16_vadd_Vqf16Vhf(QA(p, q), M(0, j))), y1 = HF(QA(r, MQ(s, c2))), y2 = HF(QA(p, MQ(q, c4)));   \
            const HVX_Vector y3 = HF(Q6_Vqf16_vadd_Vqf16Vhf(QA(r, MQ(s, c8)), M(5, j)));                                                 \
            (o)[4 * j]     = Q6_Vh_vshuffe_VhVh(y1, y0);                                                                                 \
            (o)[4 * j + 1] = Q6_Vh_vshuffe_VhVh(y3, y2);                                                                                 \
            (o)[4 * j + 2] = Q6_Vh_vshuffo_VhVh(y1, y0);                                                                                 \
            (o)[4 * j + 3] = Q6_Vh_vshuffo_VhVh(y3, y2);                                                                                 \
        }                                                                                                                                \
    } while (0)
    const HVX_Vector m4 = Q6_Vh_vsplat_R(0xc400), zero = Q6_V_vzero();
    const ptrdiff_t  nb = (ptrdiff_t) ct * 16;  // vectors to the same channels of the next row tile
    if (a->raw && !a->pair) {
        const uint32_t all = a->kt * wt * ct;
        const size_t   ps  = (size_t) a->wb * a->kt * ct * 16;  // vectors from one point to the next
        for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
            const uint32_t     c = u % ct, x = u / ct % wt, t = u / ct / wt;
            const HVX_Vector * m = a->raw + (size_t) u * 16;
            HVX_Vector *       o = a->sums + ((size_t) (x / 4) * a->kt * ct + t * ct + c) * 16 + (x % 4) * 4;
#define M(v) m[v]
            WX_SUMS(M, x ? m[15 - nb] : zero, x + 1 < wt ? m[nb] : zero, o, ps);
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
#define M(v) HF(HA(f[v], g[v]))
#define D(v) HF(HS(f[v], g[v]))
            if (u == 1) {
                WX_SUMS(M, x ? M(15 - nb) : zero, x + 1 < wt ? M(nb) : zero, o, ps);
            } else {
                WX_SUMS(D, x ? D(15 - nb) : zero, x + 1 < wt ? D(nb) : zero, o, ps);
            }
#undef M
#undef D
        }
    }
    if (a->prod && !a->pair) {
        const uint32_t all = wt * nt;
        const size_t   ps  = (size_t) a->wb * nt * 16;
        for (uint32_t u = all * i / n; u < all * (i + 1) / n; ++u) {
            const uint32_t     x = u / nt;
            const HVX_Vector * m = a->prod + ((size_t) (x / 4) * nt + u % nt) * 16 + (x % 4) * 4;
            HVX_Vector *       o = a->out + (size_t) u * 16;
#define M(p_, j) m[(p_) * ps + (j)]
            WX_RESULTS(M, o);
#undef M
        }
    } else if (a->prod) {
        const uint32_t all = 2 * wt * nt;
        const size_t   ts = (size_t) a->wb * nt * 16, ps = 4 * ts;
        for (uint32_t k = all * i / n; k < all * (i + 1) / n; ++k) {
            const uint32_t     u = k % (wt * nt), x = u / nt;
            const HVX_Vector * m = a->prod + ((size_t) (x / 4) * nt + u % nt) * 16 + (x % 4) * 4;
            HVX_Vector *       o = a->out + (size_t) k * 16;
#define M(p_, j) HF(Q6_Vqf16_vadd_Vqf16Vhf(HA(m[(p_) * ps + (j)], m[(p_) * ps + ts + (j)]), m[(p_) * ps + 2 * ts + (j)]))
#define D(p_, j) HF(Q6_Vqf16_vadd_Vqf16Vhf(HS(m[(p_) * ps + ts + (j)], m[(p_) * ps + 2 * ts + (j)]), m[(p_) * ps + 3 * ts + (j)]))
            if (k < wt * nt) {
                WX_RESULTS(M, o);
            } else {
                WX_RESULTS(D, o);
            }
#undef M
#undef D
        }
    }
#undef WX_SUMS
#undef WX_RESULTS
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

static int wm_conv_x4(struct htp_ops_context * octx, uint32_t W, uint32_t H, uint32_t kt, uint32_t c, uint32_t n, uint32_t nc, bool pair) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t wt = W / 32, wb = hmx_ceil_div(W, 128), ct = c / 32, nt = n / 32, run = pair ? ct : kt * ct, np = pair ? 24 : 6, K = np * 3 * run;
    const uint32_t pics = pair ? 4 : kt, opics = pair ? 2 : 1;  // pictures read and made
    const size_t   row = (size_t) wt * ct * WM_TILE, slot = (size_t) np * wb * run * WM_TILE, p_size = (size_t) np * wb * (nc / 32) * WM_TILE, o_size = (size_t) opics * wt * (nc / 32) * WM_TILE;
    uint8_t *       p      = (uint8_t *) ctx->vtcm_base;
    uint8_t * const ring   = vtcm_seq_alloc(&p, WX_R * slot);
    uint8_t * const raw    = vtcm_seq_alloc(&p, 2 * pics * row);
    __fp16 * const  wb_    = (__fp16 *) vtcm_seq_alloc(&p, (size_t) (nc / 32) * K * WM_TILE);
    uint8_t * const prod   = vtcm_seq_alloc(&p, 2 * p_size);
    uint8_t * const out    = vtcm_seq_alloc(&p, 2 * o_size);
    __fp16 * const  scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-conv: fast memory overflow: used %zu budget %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base), (size_t) ctx->vtcm_size);
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    wm_dma_t        d  = { ctx->dma[0], 0, 0 };
    const uint8_t * xd = (const uint8_t *) x->data;
    wx_job_t        job[2];
    uint32_t        in_seq[2] = { 0, 0 }, out_seq[2] = { 0, 0 };
    worker_pool_set_spin(ctx->worker_pool, 400);  // the next pass comes within microseconds

#define WX_SLOT(y) (ring + (size_t) ((y) % WX_R) * slot)
#define WX_RAW(y)  (raw + (size_t) ((y) % 2) * pics * row)
#define WX_ROW(y)  ((y) < H ? (const __fp16 *) WX_SLOT(y) : NULL)  /* y = -1 wraps to a large number */
#define WX_FETCH(y)                                                                                                                 \
    do {                                                                                                                            \
        in_seq[(y) % 2] = wm_push(&d, WX_RAW(y), xd + (size_t) (y) * row, row, (size_t) H * row, row, pics);                        \
    } while (0)
// the sums of input row yi (if inside the picture) and the results of output row yo (if any), in one pass of the vector threads
#define WX_VEC(yi, yo, cols)                                                                                                        \
    do {                                                                                                                            \
        WM_LAP(5);                                                                                                                  \
        if ((yi) < H) {                                                                                                             \
            wm_wait(&d, in_seq[(yi) % 2]);                                                                                          \
        }                                                                                                                           \
        if ((yo) < H && (yo) >= 2) {                                                                                                \
            wm_wait(&d, out_seq[(yo) % 2]);                                                                                         \
        }                                                                                                                           \
        WM_LAP(2);                                                                                                                  \
        wx_vec_t v_ = { (yi) < H ? (const HVX_Vector *) WX_RAW(yi) : NULL, (HVX_Vector *) WX_SLOT(yi),                               \
                        (yo) < H ? (const HVX_Vector *) (prod + (size_t) ((yo) % 2) * p_size) : NULL, (HVX_Vector *) (out + (size_t) ((yo) % 2) * o_size), wt, wb, kt, ct, (cols), pair }; \
        worker_pool_run_func(ctx->worker_pool, wx_vec_fn, &v_, octx->n_threads);                                                    \
        WM_LAP(0);                                                                                                                  \
    } while (0)

    wm_lap_t = hex_get_cycles();
    for (uint32_t n0 = 0; n0 < n; n0 += nc) {
        const uint32_t cols = hex_smin(n - n0, nc) / 32;
        const uint32_t w_seq = wm_fetch(&d, wb_, (const uint8_t *) w->data, K, n0 / 32, cols, 0, K);
        for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
            WX_FETCH(y);
        }
        for (uint32_t y = 0; y < hex_smin(H, 2); ++y) {
            WX_VEC(y, H, cols);
            if (y + 2 < H) {
                WX_FETCH(y + 2);
            }
        }
        wm_wait(&d, w_seq);
        for (uint32_t y = 0; y <= H; ++y) {  // job y goes in, job y - 1 comes out
            if (y < H) {
                job[y % 2] = (wx_job_t) { (__fp16 *) (prod + (size_t) (y % 2) * p_size), { WX_ROW(y - 1), WX_ROW(y), WX_ROW(y + 1) }, wb_, scales, np, wb, cols, run };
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
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    if (fast) {
        return wm_conv_x4(octx, W, H, kt, c, n, nc, fast == 2);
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

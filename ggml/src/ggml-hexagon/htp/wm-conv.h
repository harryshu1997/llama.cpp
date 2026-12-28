// wm-conv.h: a 3 x 3 convolution on the matrix unit (wm-linear.h, layout bit 2048 alone), for the decoders of the world models.
//   dst [n, W * H] = conv(x), zero border, stride 1; x holds kt pictures (oldest first), so kt = 3 is a causal 3 x 3 x 3
//   convolution for one output picture and kt = 1 a plain 3 x 3 one
// Pictures are F16 in tile order, one matrix row per pixel: x [c, kt * W * H], W a multiple of 32. The weights are the matrix
// of the same product after an explicit unfold: F16 in tile order [kt * 9 * c, n], inputs ordered (picture, dy, dx, channel).
// op params: [1] W, [2] H, [3] kt, [11] output channels per pass over the picture.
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

static int wm_conv(struct htp_ops_context * octx) {
    extern int g_mm_nc;
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const uint32_t W = (uint32_t) octx->op_params[1], H = (uint32_t) octx->op_params[2], kt = (uint32_t) octx->op_params[3], nc = (uint32_t) g_mm_nc;
    if (!w || !x || w->type != HTP_TYPE_F16 || !w->data || w->data % 128 || !W || W % 32 || !H || (kt != 1 && kt != 3) || !nc || nc % 32) {
        WM_FAIL("wm-conv: weights F16 in tile order, W a multiple of 32, 1 or 3 pictures");
    }
    const uint32_t c = x->ne[0], n = dst->ne[0];
    if (!wm_tensor_ok(x, true, c) || !wm_tensor_ok(dst, true, n) || c % 32 || n % 32 || nc > n || x->ne[1] != kt * W * H || dst->ne[1] != W * H ||
        w->ne[0] != kt * 9 * c || w->ne[1] != n) {
        WM_FAIL("wm-conv: shapes do not fit: c %u n %u W %u H %u kt %u nc %u", c, n, W, H, kt, nc);
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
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

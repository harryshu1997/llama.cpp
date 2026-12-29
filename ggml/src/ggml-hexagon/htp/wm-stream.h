// wm-stream.h: two ops as one stream: an attention with few keys (vector threads only) and the projection of its result with the
// residual add (matrix unit only). One after the other each of them leaves half the NPU idle.
// Layout 16384 with a column block: sources q, k, v, [3] = weights in tile order, [4] = residual; op params [6] rows, [7] segments of keys,
// [10] position tiles (32 positions) per block, [11] column block of the projection and [1]
//   rows per frame: attention over the frames of a token. Row r = frame * [1] + position attends to the rows of its position in all frames;
//     q [heads * 64, rows], k, v [heads * 64, [7] segments of the same padded rows], 3 frames each
//   0: every row attends to the same WM_SF_K keys (rows 0 .. of k and v, v in ordinary tiles). Three row tiles then stand for a position's frames
//
// A block is a range of positions in all three frames, so its rows are finished while later positions are still being computed. Its
// heads come in WM_SF_G groups (a stage: one set of q, k, v in fast memory, two sets in turn). The vector threads take units (32 positions
// of a head) from one counter through all stages and never meet at a barrier; the calling thread moves the data, hands finished
// blocks to the matrix unit and computes units in between. The attention's result stays in fast memory.
//
// A frame may start in the middle of a row tile (880 = 27.5 x 32). Then a row tile at the seam of two blocks gets its halves from both and
// goes with the later one; the one where frame 0 ends and frame 1 starts gets them from the last block and the first.
#ifndef WM_STREAM_H
#define WM_STREAM_H

// Tiles of q, k and v are transposed (a vector: 2 columns of 32 rows), so 32 rows are computed at once and no lane is ever summed up.
#define WM_FRAME_TMP (32 + 5 * 32)  // vectors of fast memory per thread: a result, shifted frames of q, k, v
#define WM_SF_G   4   // head groups of a block
#define WM_SF_PB  8   // most position tiles per block
#define WM_SF_OUT 4   // output buffers of the projection
#define WM_SF_S   128 // most stages
#define WM_SF_K   6   // keys that all rows share

typedef struct {
    const HVX_Vector * a, * b;  // rows [first, + 32) of a head: from the upper half of a on when shifted
    bool               half;
} wm_rows_t;
// The 32 vectors in a row; shifted ones are put together in t
static inline const HVX_Vector * wm_rows_flat(HVX_Vector * t, const wm_rows_t * x) {
    for (uint32_t c = 0; x->half && c < 32; c += 4) {  // neighbours one after the other
        HVX_Vector d[4], e[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            d[i] = x->a[c + i];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            e[i] = x->b[c + i];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            t[c + i] = Q6_V_valign_VVR(e[i], d[i], 64);
        }
    }
    return x->half ? t : x->a;
}

// Products and sums in qf32. (The native IEEE multiply-accumulates of the v81 instruction set, which the compiler never emits, give 0 on this chip.)

// Scores of one frame of q against nk frames of keys, summed over the head's 32 vectors, four neighbours at a time
static __attribute__((always_inline)) inline void wm_frame_scores(HVX_Vector * s, const HVX_Vector * q, const HVX_Vector * const * k, const uint32_t nk) {
    HVX_Vector lo[6], hi[6];
#pragma clang loop unroll(full)
    for (uint32_t g = 0; g < nk; ++g) {
        lo[g] = hi[g] = Q6_V_vzero();
    }
    for (uint32_t c = 0; c < 32; c += 4) {
        const HVX_Vector x[4] = { q[c], q[c + 1], q[c + 2], q[c + 3] };
#pragma clang loop unroll(full)
        for (uint32_t g = 0; g < nk; ++g) {
            const HVX_Vector * y = k[g] + c;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const HVX_VectorPair r = Q6_Wqf32_vmpy_VhfVhf(x[i], y[i]);
                lo[g] = Q6_Vqf32_vadd_Vqf32Vqf32(lo[g], Q6_V_lo_W(r)), hi[g] = Q6_Vqf32_vadd_Vqf32Vqf32(hi[g], Q6_V_hi_W(r));
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint32_t g = 0; g < nk; ++g) {
        s[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(lo[g], hi[g]));
    }
}

// The values of nk frames weighted with w (fp16, twice per 32-bit lane), four neighbours at a time
static __attribute__((always_inline)) inline void wm_frame_values(HVX_Vector * o, const HVX_Vector * w, const HVX_Vector * const * v, const uint32_t nk) {
    HVX_Vector p[6];
#pragma clang loop unroll(full)
    for (uint32_t g = 0; g < nk; ++g) {
        p[g] = w[g];
    }
    for (uint32_t c = 0; c < 32; c += 4) {
        HVX_Vector lo[4], hi[4];
#pragma clang loop unroll(full)
        for (uint32_t g = 0; g < nk; ++g) {
            const HVX_Vector * y = v[g] + c;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const HVX_VectorPair r = Q6_Wqf32_vmpy_VhfVhf(y[i], p[g]);
                lo[i] = g ? Q6_Vqf32_vadd_Vqf32Vqf32(lo[i], Q6_V_lo_W(r)) : Q6_V_lo_W(r), hi[i] = g ? Q6_Vqf32_vadd_Vqf32Vqf32(hi[i], Q6_V_hi_W(r)) : Q6_V_hi_W(r);
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            o[c + i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi[i], lo[i]));
        }
    }
}

// One head, 32 positions (pairs row pairs of them real) in three frames: rows q[3] and nk keys for each position. The result of frame f goes to row pair r0[f]
// of the head's two column tiles at dst[f][0], and on in dst[f][1] from row pair 16. tmp: WM_FRAME_TMP vectors of fast memory
static __attribute__((always_inline)) inline void wm_frame_unit_n(const wm_rows_t * q, const wm_rows_t * k, const wm_rows_t * v, const uint32_t nk, uint32_t pairs,
                                                                  HVX_Vector * tmp, HVX_Vector * const dst[3][2], const uint32_t * r0) {
    const HVX_Vector   scale = hvx_vec_splat_f32(0.125f);  // 1 / sqrt(64)
    HVX_Vector * const o = tmp, * const flat = tmp + 32;
    const HVX_Vector * kf[6], * vf[6];
    for (uint32_t g = 0; g < nk; ++g) {  // at most one shifted frame in every three
        kf[g] = wm_rows_flat(flat + (1 + 2 * (g / 3)) * 32, &k[g]), vf[g] = wm_rows_flat(flat + (2 + 2 * (g / 3)) * 32, &v[g]);
    }
    for (uint32_t f = 0; f < 3; ++f) {
        HVX_Vector s[6];
        wm_frame_scores(s, wm_rows_flat(flat, &q[f]), kf, nk);
        HVX_Vector m = s[0], sum = Q6_V_vzero();
#pragma clang loop unroll(full)
        for (uint32_t g = 1; g < nk; ++g) {
            m = Q6_Vsf_vmax_VsfVsf(m, s[g]);
        }
#pragma clang loop unroll(full)
        for (uint32_t g = 0; g < nk; ++g) {
            s[g] = hvx_vec_exp_f32(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s[g], m), scale));
        }
#pragma clang loop unroll(full)
        for (uint32_t g = 0; g < nk; ++g) {
            sum = Q6_Vsf_vadd_VsfVsf(sum, s[g]);
        }
        sum = hvx_vec_inverse_f32(sum);
#pragma clang loop unroll(full)
        for (uint32_t g = 0; g < nk; ++g) {
            const HVX_Vector p = Q6_Vsf_vmpy_VsfVsf(s[g], sum);
            s[g]               = Q6_Vhf_vcvt_VsfVsf(p, p);  // for both columns of a vector
        }
        wm_frame_values(o, s, vf, nk);
        if (r0[f] == 0 && pairs == 16) {
            wm_transpose_pair(dst[f][0], o);
            continue;
        }
        wm_transpose_pair(o, o);
        for (uint32_t side = 0; side < 32; side += 16) {
            HVX_Vector *   d = dst[f][0] + side + r0[f], * e = dst[f][1] + side;
            const uint32_t n = hex_smin(pairs, 16 - r0[f]);
            for (uint32_t j = 0; j < n; ++j) {
                d[j] = o[side + j];
            }
            for (uint32_t j = n; j < pairs; ++j) {
                e[j - n] = o[side + j];
            }
        }
    }
}
static __attribute__((noinline)) void wm_frame_unit(const wm_rows_t * q, const wm_rows_t * k, const wm_rows_t * v, uint32_t nk, uint32_t pairs, HVX_Vector * tmp,
                                                    HVX_Vector * const dst[3][2], const uint32_t * r0) {
    if (nk == 6) {
        wm_frame_unit_n(q, k, v, 6, pairs, tmp, dst, r0);
    } else {
        wm_frame_unit_n(q, k, v, 3, pairs, tmp, dst, r0);
    }
}

typedef struct {
    uint32_t           pb, n_pos, heads, hg, segs, frame, half, n_units;  // tiles per block, position tiles, heads, heads per group, .., frame 1 starts half a tile in
    const HVX_Vector * tab;        // shared keys, then values: [heads][WM_SF_K][32], two columns in every pair of lanes; or NULL
    const HVX_Vector * set[2];     // q, then segs keys, then segs values, each [row tiles of the block][hg * 2 tiles]
    size_t             one_v;      // vectors of one of them
    HVX_Vector *       tmp;
    HVX_Vector *       row[2][3 * (WM_SF_PB + 1)];  // by parity of the block: where the result's row tiles are, per frame
    atomic_uint        next, ready;                 // next unit; stages whose sources are there and whose result has room
    atomic_uint        done[WM_SF_S];               // units finished, per stage
    struct htp_thread_trace * trace;
} wm_sf_t;
static wm_sf_t        wm_sf;
static const __fp16 * wm_sf_rows[2][3 * WM_SF_PB];  // the block's complete row tiles in the order of the projection

static inline uint32_t wm_sf_n(const wm_sf_t * a, uint32_t b) { return hex_smin(a->pb, a->n_pos - b * a->pb); }  // position tiles of block b
// First row tile of frame f of a block with n position tiles, in a set
static inline uint32_t wm_sf_off(const wm_sf_t * a, uint32_t n, uint32_t f) { return f * n + (f == 2 ? a->half : 0); }

static __attribute__((noinline)) void wm_sf_unit(wm_sf_t * a, uint32_t u, HVX_Vector * tmp) {
    const uint32_t b = u / (a->pb * a->heads), n = wm_sf_n(a, b), r = u - b * a->pb * a->heads, g = r / (n * a->hg), p = r % (n * a->hg) / a->hg, h = r % a->hg;
    const uint32_t s = b * WM_SF_G + g, row_v = a->hg * 32;
    while (atomic_load(&a->ready) <= s) {
        hex_pause();
    }
    const HVX_Vector * set = a->set[s % 2];
    wm_rows_t          q[3], k[6], v[6];
    HVX_Vector *       dst[3][2];
    uint32_t           r0[3];
    for (uint32_t f = 0; f < 3; ++f) {
        const size_t at = (size_t) (wm_sf_off(a, n, f) + p) * row_v + h * 32;
        const bool   hf = f == 1 && a->half;
        q[f] = (wm_rows_t) { set + at, set + at + row_v, hf };
        for (uint32_t x = 0; a->tab && x < WM_SF_K / 3; ++x) {
            const HVX_Vector * t = a->tab + ((size_t) (g * a->hg + h) * WM_SF_K + 3 * x + f) * 32;
            k[3 * x + f] = (wm_rows_t) { t, t, false }, v[3 * x + f] = (wm_rows_t) { t + (size_t) a->heads * WM_SF_K * 32, t, false };
        }
        for (uint32_t e = 0; e < a->segs; ++e) {
            const HVX_Vector * x = set + (1 + e) * a->one_v + at, * y = x + a->segs * a->one_v;
            k[3 * e + f] = (wm_rows_t) { x, x + row_v, hf }, v[3 * e + f] = (wm_rows_t) { y, y + row_v, hf };
        }
        const size_t c = (size_t) (g * a->hg + h) * 32;
        dst[f][0] = a->row[b % 2][f * (a->pb + 1) + p] + c, dst[f][1] = a->row[b % 2][f * (a->pb + 1) + p + 1] + c, r0[f] = hf ? 8 : 0;
    }
    wm_frame_unit(q, k, v, a->tab ? WM_SF_K : 3 * a->segs, a->tab ? 16 : hex_smin(16, a->frame / 2 - (b * a->pb + p) * 16), tmp, dst, r0);
    atomic_fetch_add(&a->done[s], 1);
}

static void wm_sf_fn(unsigned int n, unsigned int i, void * data) {
    wm_sf_t * a = (wm_sf_t *) data;
    for (uint32_t u; (u = atomic_fetch_add(&a->next, 1)) < a->n_units;) {
        htp_trace_event_start(&a->trace[i], HTP_TRACE_EVT_HVX_O_PROC, u);
        wm_sf_unit(a, u, a->tmp + (size_t) i * WM_FRAME_TMP);
        htp_trace_event_stop(&a->trace[i], HTP_TRACE_EVT_HVX_O_PROC, u);
    }
}

// The shared keys and values from tiles k (transposed) and v, one row tile each: every number in all lanes of a vector of its own
static __attribute__((noinline)) void wm_sf_table(HVX_Vector * t, const HVX_Vector * k, const HVX_Vector * v, uint32_t heads, HVX_Vector * x) {  // x: scratch, 32 vectors
    for (uint32_t h = 0; h < heads; ++h) {
        wm_transpose_pair(x, v + h * 32);
        for (uint32_t c = 0; c < 32; ++c) {
            for (uint32_t g = 0; g < WM_SF_K; ++g) {
                t[(h * WM_SF_K + g) * 32 + c]           = hvx_vec_repl4(Q6_V_vror_VR(k[h * 32 + c], 4 * g));
                t[((heads + h) * WM_SF_K + g) * 32 + c] = hvx_vec_repl4(Q6_V_vror_VR(x[c], 4 * g));
            }
        }
    }
}

static inline bool wm_dma_done(wm_dma_t * d, uint32_t seq) {  // as wm_wait, without waiting
    while ((int32_t) (d->popped - seq) <= 0) {
        dmpoll();
        if (!d->q->desc[d->q->pop_idx].done) {
            return false;
        }
        dma_queue_pop(d->q);
        d->popped++;
    }
    return true;
}

static int wm_frame_proj(struct htp_ops_context * octx) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const q = octx->src[0], * const w = octx->src[3], * const dst = octx->dst;
    const uint32_t cols = q->ne[0], rows = q->ne[1], frame = octx->op_params[1], m = octx->op_params[6], pb = octx->op_params[10], nc = octx->op_params[11];
    const uint32_t ct = cols / 32, n_rt = rows / 32, n = dst->ne[0], nct = nc / 32, cnt = hmx_ceil_div(n, nc), f0 = frame / 32;
    const uint32_t n_pos = frame ? hmx_ceil_div(frame, 32) : hmx_ceil_div(n_rt, 3), segs = frame ? octx->op_params[7] : 0;
    const uint32_t n_b = hmx_ceil_div(n_pos, pb ? pb : 1), n_s = n_b * WM_SF_G, hct = ct / WM_SF_G;
    bool ok = w && octx->src[4] && pb && pb <= WM_SF_PB && cols % (64 * WM_SF_G) == 0 && rows % 32 == 0 && hmx_ceil_div(m, 32) == n_rt && m % 2 == 0 &&
              (!frame || (frame % 16 == 0 && 3 * frame == m && segs >= 1 && segs <= 2)) && nc % 32 == 0 && n % nc == 0 && w->ne[0] == cols && w->ne[1] == n && dst->ne[1] == rows && n_s <= WM_SF_S;
    for (int i = 1; i < 3; ++i) {
        ok = ok && octx->src[i]->ne[0] == cols && octx->src[i]->ne[1] >= hex_smax(32, segs * rows);
    }
    if (!ok || wm_res_on(octx->src[4], dst, true, true)) {
        FARF(ERROR, "wm-frame-proj: shapes");
        return -1;
    }
    wm_sf_t * const a = &wm_sf;
    a->pb = pb, a->n_pos = n_pos, a->heads = ct / 2, a->hg = hct / 2, a->segs = segs, a->frame = frame, a->half = frame % 32 != 0, a->n_units = n_pos * a->heads;
    const size_t one = (size_t) (3 * pb + 1) * hct * WM_TILE, set = one * (1 + 2 * segs), row = (size_t) ct * WM_TILE, o_size = (size_t) 3 * pb * nct * WM_TILE;
    const size_t w_size = (size_t) nct * ct * WM_TILE;
    uint8_t *    p      = (uint8_t *) ctx->vtcm_base;
    for (int i = 0; i < 2; ++i) {
        a->set[i] = (const HVX_Vector *) vtcm_seq_alloc(&p, set);
    }
    uint8_t * const res = vtcm_seq_alloc(&p, 2 * 3 * pb * row), * const seam = vtcm_seq_alloc(&p, 4 * row);  // seam: three in turn, the last one stays
    uint8_t * const wv = vtcm_seq_alloc(&p, cnt * w_size), * const out = vtcm_seq_alloc(&p, WM_SF_OUT * o_size);
    __fp16 * const  eye = (__fp16 *) vtcm_seq_alloc(&p, WM_TILE), * const scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    a->tmp = (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) octx->n_threads * WM_FRAME_TMP * sizeof(HVX_Vector)), a->one_v = one / sizeof(HVX_Vector);
    HVX_Vector * const tab = frame ? NULL : (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) 2 * a->heads * WM_SF_K * 32 * sizeof(HVX_Vector));
    a->tab = tab;
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        FARF(ERROR, "wm-frame-proj: fast memory %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base));
        return -1;
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    wm_eye(eye);
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    a->trace = ctx->trace;
    atomic_store(&a->next, 0), atomic_store(&a->ready, 0);
    for (uint32_t s = 0; s < n_s; ++s) {
        atomic_store(&a->done[s], 0);
    }
    wm_dma_t        d = { ctx->dma[0], 0, 0 };
    static wm_job_t job[WM_SF_OUT];
    static uint32_t run[2][3][2], n_row[2];  // of a block: row tiles [first, + count) of the projection, one run per frame
    uint32_t        set_seq[2], w_seq[64], buf_seq[WM_SF_OUT];
    uint32_t        s_q = 0, s_r = 0, s_d = 0, w_q = 0;  // stages whose sets are queued, ready, done; weight chunks queued
    uint32_t        jf = 0, jg = 0, jp = 0;              // jobs whose residual is queued, handed to the matrix unit, done
    const uint32_t  n_job = n_b * cnt;
    uint64_t        t_unit = 0;
    const uint64_t  t0 = hex_get_cycles();
    // first row tile of block b in frame f, and how many there are
#define WM_SF_T(b, f) (frame ? (f) * f0 + ((f) == 2 ? a->half : 0) + (b) * pb : 3 * (b) * pb + (f) * wm_sf_n(a, b))
    // a chunk of a job's rows between memory and its output buffer
#define WM_SF_MOVE(j, base, in)                                                                                                                      \
    do {                                                                                                                                             \
        uint8_t * b_ = out + (size_t) ((j) % WM_SF_OUT) * o_size;                                                                                    \
        for (int f_ = 0; f_ < 3; ++f_) {                                                                                                             \
            const uint32_t * r_ = run[(j) / cnt % 2][f_];                                                                                            \
            uint8_t * const  m_ = (uint8_t *) dst->data + (base) + ((size_t) r_[0] * (n / 32) + (j) % cnt * nct) * WM_TILE;                           \
            const size_t     w_ = (size_t) nct * WM_TILE, l_ = (size_t) n / 32 * WM_TILE;                                                            \
            if (r_[1]) {                                                                                                                             \
                buf_seq[(j) % WM_SF_OUT] = (in) ? wm_push(&d, b_, m_, w_, l_, w_, r_[1]) : wm_push(&d, m_, b_, l_, w_, w_, r_[1]);                    \
            }                                                                                                                                        \
            b_ += r_[1] * w_;                                                                                                                        \
        }                                                                                                                                            \
    } while (0)

    if (tab) {  // over the output buffers, which are not in use yet
        wm_fetch(&d, out, (const uint8_t *) octx->src[1]->data, ct, 0, 1, 0, ct);
        wm_wait(&d, wm_fetch(&d, out + row, (const uint8_t *) octx->src[2]->data, ct, 0, 1, 0, ct));
    }
    worker_pool_start(ctx->worker_pool, wm_sf_fn, a, octx->n_threads);
    while (jp < n_job) {
        bool moved = false;
        while (s_d < n_s && atomic_load(&a->done[s_d]) == wm_sf_n(a, s_d / WM_SF_G) * a->hg) {
            ++s_d;
        }
        if (s_q < n_s && s_q < s_d + 2) {  // the set was last read by stage s_q - 2
            const uint32_t b = s_q / WM_SF_G, g = s_q % WM_SF_G, nb = wm_sf_n(a, b);
            for (uint32_t x = 0; x < 1 + 2 * segs; ++x) {
                const struct htp_tensor * t = octx->src[x == 0 ? 0 : x <= segs ? 1 : 2];
                for (uint32_t f = 0; f < 3; ++f) {
                    const uint32_t r = WM_SF_T(b, f);
                    set_seq[s_q % 2] = wm_fetch(&d, (uint8_t *) a->set[s_q % 2] + x * one + (size_t) wm_sf_off(a, nb, f) * hct * WM_TILE, (const uint8_t *) t->data, ct,
                                                (x ? (x - 1) % segs * n_rt : 0) + r, hex_smin(nb + (f == 1 ? a->half : 0), n_rt - r), g * hct, hct);
                }
            }
            ++s_q, moved = true;
            if (tab && s_q == 1) {
                wm_sf_table(tab, (const HVX_Vector *) out, (const HVX_Vector *) (out + row), a->heads, a->tmp);  // while the first set travels
            }
        }
        if (w_q < cnt && s_q >= hex_smin(2, n_s)) {  // behind the first two sets: the first job comes after a whole block
            w_seq[w_q] = wm_fetch_w(&d, wv + w_q * w_size, (const uint8_t *) w->data, ct, w_q * nct, nct, 0, ct);
            ++w_q, moved = true;
        }
        if (s_r < s_q && jp + cnt >= s_r / WM_SF_G * cnt && wm_dma_done(&d, set_seq[s_r % 2])) {  // the matrix unit is through with block b - 2
            const uint32_t b = s_r / WM_SF_G, nb = wm_sf_n(a, b);
            if (s_r % WM_SF_G == 0) {
                HVX_Vector ** const o = a->row[b % 2];
                uint32_t            i_r = 0;
                for (uint32_t f = 0; f < 3; ++f) {
                    const uint32_t t = WM_SF_T(b, f);  // row tile of the block's first position in this frame
                    uint32_t *     r = run[b % 2][f];
                    r[0] = t, r[1] = 0;
                    for (uint32_t i = 0; i <= nb; ++i) {
                        uint8_t * x = res + ((size_t) (b % 2) * 3 * pb + f * pb + i) * row;
                        if (a->half && ((f == 0 && t + i == f0) || (f == 1 && i == 0 && b == 0))) {
                            x = seam + 3 * row;
                        } else if (a->half && f == 1 && (i == 0 || i == nb)) {
                            x = seam + (size_t) ((b + (i ? 0 : 2)) % 3) * row;
                        }
                        o[f * (pb + 1) + i] = (HVX_Vector *) x;
                        if (i == nb || t + i >= n_rt || (a->half && f == 1 && i == 0 && b == 0)) {
                            r[0] += i == 0;  // goes with the last block, or with the next, or is not there
                            continue;
                        }
                        wm_sf_rows[b % 2][i_r++] = (const __fp16 *) x, ++r[1];
                    }
                }
                n_row[b % 2] = i_r;
            }
            atomic_store(&a->ready, ++s_r), moved = true;
        }
        if (jp < jg && atomic_load(&ctx->hmx_queue->desc[ctx->hmx_queue->idx_pop].done)) {
            hmx_queue_pop(ctx->hmx_queue);
            WM_SF_MOVE(jp, 0, false);
            ++jp, moved = true;
        }
        if (jf < n_job && jf < jp + WM_SF_OUT && jf / cnt * WM_SF_G < s_r && (jf < WM_SF_OUT || wm_dma_done(&d, buf_seq[jf % WM_SF_OUT]))) {
            WM_SF_MOVE(jf, g_mm_res, true);
            ++jf, moved = true;
        }
        if (jg < jf && jg < jp + 2 && s_d >= (jg / cnt + 1) * WM_SF_G && (jg >= cnt || (jg < w_q && wm_dma_done(&d, w_seq[jg]))) && wm_dma_done(&d, buf_seq[jg % WM_SF_OUT])) {
            __fp16 * const c = (__fp16 *) (out + (size_t) (jg % WM_SF_OUT) * o_size);
            for (uint32_t x = m / 2 % 16; jg == n_job - cnt && x % 16; ++x) {  // padding rows of the last tile
                for (uint32_t i = 0; i < ct; ++i) {
                    ((HVX_Vector *) wm_sf_rows[jg / cnt % 2][n_row[jg / cnt % 2] - 1])[i * 16 + x] = Q6_V_vzero();
                }
            }
            job[jg % WM_SF_OUT] = (wm_job_t) { .c = c, .b = (const __fp16 *) (wv + jg % cnt * w_size), .scales = scales, .eye = eye, .n_row_tiles = n_row[jg / cnt % 2],
                                               .n_col_tiles = nct, .n_dot_tiles = ct, .c_stride = nct, .zero_init = true, .res = c, .rows = wm_sf_rows[jg / cnt % 2] };
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_job_fn, &job[jg % WM_SF_OUT]));
            ++jg, moved = true;
        }
        if (!moved) {
            unsigned int   u = atomic_load(&a->next);
            const uint32_t b = u / (pb * a->heads);
            // only a unit that can start at once: this thread must not wait for itself
            if (u < a->n_units && b * WM_SF_G + (u - b * pb * a->heads) / (wm_sf_n(a, b) * a->hg) < s_r && atomic_compare_exchange_strong(&a->next, &u, u + 1)) {
                const uint64_t t1 = hex_get_cycles();
                htp_trace_event_start(&a->trace[0], HTP_TRACE_EVT_HVX_O_PROC, u);
                wm_sf_unit(a, u, a->tmp);
                htp_trace_event_stop(&a->trace[0], HTP_TRACE_EVT_HVX_O_PROC, u);
                t_unit += hex_get_cycles() - t1;
            } else {
                hex_pause();
            }
        }
    }
#undef WM_SF_MOVE
#undef WM_SF_T
    worker_pool_finish(ctx->worker_pool);
    wm_drain(&d);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    g_wm_ph[5] = t_unit, g_wm_ph[2] = hex_get_cycles() - t0 - t_unit;  // this thread: units computed, everything else
    g_op_direct = 1;
    return 0;
}

#endif

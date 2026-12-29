// wm-real.h: what a transformer layer with a model's real parameters needs beyond the projections (Matrix-Game 2.0,
// research_dev/wm/model_export.py). Included by wm-linear.h, fp16 tile order in and out.
//
// Extras of one linear layer: a tensor among its sources (op param [3] = which one) that starts with wm_ext_t. Offsets in
// bytes from the tensor's start, multiples of 128, 0 = not there:
//   off_s     f32 [k]: the input rows get LayerNorm (mean and variance, epsilon = op param [0]) times this scale (layout bit 256)
//   off_bias  fp16 [n_sets][n][high part, low part]: added to the sums. Row r takes set min(r / set_rows, n_sets - 1)
//   off_gate  uint32 [n], fp16 in the low half: factor of each output column, before the residual is added
//   part[]    the output columns [c0, c1) go to a tensor of their own: src = 0 the op's dst, else that source (which is written).
//             post & 1: root-mean-square norm over every nd columns, off_iw = fp16 [c1 - c0][2 x 1 / w], the weights w being already in
//             the matrix; & 2: rotary embedding; & 4: tiles transposed (keys of the attention); & 8: the columns are the queries of a
//             head's attention to n_keys keys that all rows share, the result takes their place
//   rope      source with the rotary tables, tile order: per row tile dh / 32 tiles of cos, then dh / 32 tiles of -sin | +sin
//   off_kk, off_kv  fp16 [n_keys][c1 - c0][twice]: keys and values of post & 8
#ifndef WM_REAL_H
#define WM_REAL_H

typedef struct {
    int32_t off_s, off_bias, n_sets, set_rows, off_gate, n_parts;
    struct {
        int32_t c0, c1, src, post, nd, off_iw;
    } part[3];
    int32_t rope, dh, off_kk, off_kv, n_keys;
} wm_ext_t;
#define WM_EXT(e, f) ((e)->f ? (const HVX_Vector *) ((const uint8_t *) (e) + (e)->f) : NULL)

static inline HVX_Vector wm_qsum(HVX_Vector v) {  // sum of the 32 qf32 lanes in every lane, f32
    return hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v));
}

// LayerNorm times a scale per column of the rows of one row tile, in place
static __attribute__((noinline)) void wm_ln_tiles(HVX_Vector * t, uint32_t k, float eps, const HVX_Vector * scale) {
    const uint32_t   nc  = k / 32;
    const HVX_Vector one = hvx_vec_splat_f16(1.0), inv = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) k)), e = hvx_vec_splat_f32(eps);
    const HVX_Vector zero = Q6_V_vzero();
    for (uint32_t j = 0; j < 16; ++j) {
        HVX_Vector s0 = zero, s1 = zero, m0 = zero, m1 = zero;
        for (uint32_t c = 0; c < nc; ++c) {
            const HVX_Vector     x = t[c * 16 + j];
            const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(x, x), w = Q6_Wqf32_vmpy_VhfVhf(x, one);
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_V_lo_W(q));
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_V_hi_W(q));
            m0 = Q6_Vqf32_vadd_Vqf32Vqf32(m0, Q6_V_lo_W(w));
            m1 = Q6_Vqf32_vadd_Vqf32Vqf32(m1, Q6_V_hi_W(w));
        }
        HVX_Vector kf[2], mf[2];
        const HVX_Vector ss[2] = { wm_qsum(s0), wm_qsum(s1) }, mm[2] = { wm_qsum(m0), wm_qsum(m1) };
        for (int r = 0; r < 2; ++r) {
            mf[r] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mm[r], inv));
            const HVX_Vector var = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(ss[r], inv), Q6_Vqf32_vmpy_VsfVsf(mf[r], mf[r]));
            kf[r] = hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(var, e)));
        }
        for (uint32_t c = 0; c < nc; ++c) {
            const HVX_VectorPair q  = Q6_Wqf32_vmpy_VhfVhf(t[c * 16 + j], one);
            const HVX_Vector     lo = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_V_lo_W(q), mf[0]), Q6_Vqf32_vmpy_VsfVsf(kf[0], scale[c]));
            const HVX_Vector     hi = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_V_hi_W(q), mf[1]), Q6_Vqf32_vmpy_VsfVsf(kf[1], scale[c]));
            t[c * 16 + j]           = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi, lo));
        }
    }
}

// Two rows of one attention over nf <= 6 frames, 64 columns in 2 tiles: o = sum_f softmax_f(q . k_f / 8) v_f. o may be q.
static inline void wm_frame_soft(HVX_Vector * o0, HVX_Vector * o1, HVX_Vector q0, HVX_Vector q1, const HVX_Vector * const (*k)[2],
                                 const HVX_Vector * const (*v)[2], int nf) {
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector       a[16];
    for (int f = 0; f < 8; ++f) {  // partial sums: a[f] of the even row, a[8 + f] of the odd row
        a[f] = a[8 + f] = zero;
        if (f < nf) {
            const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(q0, *k[f][0]), p1 = Q6_Wqf32_vmpy_VhfVhf(q1, *k[f][1]);
            a[f]     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_lo_W(p1)));
            a[8 + f] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_V_hi_W(p1)));
        }
    }
    for (int n = 8; n >= 1; n /= 2) {  // sums of 16 vectors in 16 lanes, twice in the vector; lane of input i = its 4 bits reversed
        for (int i = 0; i < n; ++i) {
            const HVX_VectorPair w = Q6_W_vshuff_VVR(a[2 * i + 1], a[2 * i], -4);
            a[i]                   = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w));
        }
    }
    HVX_Vector s = Q6_Vsf_vadd_VsfVsf(a[0], Q6_V_vror_VR(a[0], 64));
    s            = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s, hvx_vec_splat_f32(0.125f)));  // 1 / sqrt(64)
    // frame f sits in lanes 2 rev3(f) (even row) and + 1 (odd row)
    static const uint8_t rev[8] = { 0, 4, 2, 6, 1, 5, 3, 7 };
    uint32_t             on[32] __attribute__((aligned(128)));
    for (int f = 0; f < 8; ++f) {
        on[2 * rev[f]] = on[2 * rev[f] + 1] = on[16 + 2 * rev[f]] = on[17 + 2 * rev[f]] = f < nf ? 0xffffffffu : 0;
    }
    const HVX_Vector mask = *(const HVX_Vector *) on;
    HVX_Vector       m    = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(mask, zero), Q6_V_vsplat_R(0xff7fffff), s);
    const HVX_Vector sm   = m;
    for (int r = 8; r <= 32; r *= 2) {
        m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, r));
    }
    HVX_Vector e = hvx_vec_exp_f32(Q6_Vsf_vsub_VsfVsf(sm, m));
    e            = Q6_V_vand_VV(e, mask);
    HVX_Vector t = e;
    for (int r = 8; r <= 32; r *= 2) {
        t = Q6_Vsf_vadd_VsfVsf(t, Q6_V_vror_VR(t, r));
    }
    const HVX_Vector ps = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(e, hvx_vec_inverse_f32(t)));  // P
    // fp16, the even row's value and the odd row's next to each other: word 2 rev3(f) is what V of frame f is multiplied with
    uint32_t ph[32] __attribute__((aligned(128)));
    *(HVX_Vector *) ph = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(Q6_V_vror_VR(ps, 4), zero), Q6_Vqf32_vadd_VsfVsf(ps, zero)));
    HVX_Vector r0 = zero, r1 = zero, r2 = zero, r3 = zero;
    for (int f = 0; f < nf; ++f) {
        const HVX_Vector     w  = Q6_V_vsplat_R(((volatile uint32_t *) ph)[2 * rev[f]]);
        const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(*v[f][0], w), p1 = Q6_Wqf32_vmpy_VhfVhf(*v[f][1], w);
        r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_V_lo_W(p0));
        r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_V_hi_W(p0));
        r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_V_lo_W(p1));
        r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, Q6_V_hi_W(p1));
    }
    *o0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r1, r0));
    *o1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r3, r2));
}

// ---- pass over whole rows of output tiles in fast memory (post) ----
#define WM_MAX_UNIT 16
typedef struct {
    HVX_Vector *       buf[WM_MAX_UNIT];  // the unit's chunks: [n_rt][nct tiles]
    uint32_t           nct, n_ct, n_rt;   // column tiles of a chunk and of the unit, row tiles
    uint32_t           ndt, dht;          // column tiles per norm, per head
    int                post, n_keys;
    const HVX_Vector * iw;                // of the unit's first column tile
    const HVX_Vector * rope;              // of the first row tile
    const HVX_Vector * kk, * kv;          // [key][column tile of the unit's first column on], kstep vectors from key to key
    uint32_t           kstep;
} wm_post_job_t;

static __attribute__((noinline)) void wm_norm_rope(HVX_Vector * const * t, uint32_t ndt, const HVX_Vector * iw, const HVX_Vector * rope, uint32_t dht) {
    const HVX_Vector one = hvx_vec_splat_f16(1.0), inv = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) (32 * ndt))), e = hvx_vec_splat_f32(1e-6f);
    const HVX_Vector zero = Q6_V_vzero(), swap = Q6_V_vsplat_R(0x04040404);  // vdelta control: exchange neighbouring words
    for (uint32_t j = 0; j < 16; ++j) {
        HVX_Vector s0 = zero, s1 = zero;
        for (uint32_t c = 0; c < ndt; ++c) {
            HVX_Vector x = t[c][j];
            if (iw) {
                x = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, iw[c]));  // back to the values before w
            }
            const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(x, x);
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_V_lo_W(q));
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_V_hi_W(q));
        }
        s0 = Q6_Vqf32_vmpy_VsfVsf(wm_qsum(s0), inv);
        s1 = Q6_Vqf32_vmpy_VsfVsf(wm_qsum(s1), inv);
        const HVX_Vector k0 = Q6_Vqf32_vadd_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, e))), zero);
        const HVX_Vector k1 = Q6_Vqf32_vadd_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, e))), zero);
        for (uint32_t c = 0; c < ndt; ++c) {
            const HVX_Vector x = t[c][j];
            HVX_Vector       lo, hi;
            if (rope) {
                const HVX_Vector *   r = rope + (c % dht) * 16 + j;
                const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(x, r[0]), q = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vdelta_VV(x, swap), r[dht * 16]);
                lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_lo_W(q));
                hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p), Q6_V_hi_W(q));
            } else {
                const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(x, one);
                lo = Q6_V_lo_W(p), hi = Q6_V_hi_W(p);
            }
            t[c][j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_Vqf32Vqf32(hi, k1), Q6_Vqf32_vmpy_Vqf32Vqf32(lo, k0)));
        }
    }
}

static void wm_post_fn(unsigned int n, unsigned int i, void * data) {
    const wm_post_job_t * a = (const wm_post_job_t *) data;
    for (uint32_t r = i; r < a->n_rt; r += n) {
        HVX_Vector * t[WM_MAX_UNIT * 16];
        for (uint32_t c = 0; c < a->n_ct; ++c) {
            t[c] = a->buf[c / a->nct] + (size_t) (r * a->nct + c % a->nct) * 16;
        }
        const HVX_Vector * rope = (a->post & 2) ? a->rope + (size_t) r * 2 * a->dht * 16 : NULL;
        for (uint32_t u = 0; u < a->n_ct; u += a->ndt) {
            wm_norm_rope(t + u, a->ndt, a->iw ? a->iw + u : NULL, rope, a->dht);
        }
        if (a->post & 8) {
            for (uint32_t h = 0; h < a->n_ct; h += 2) {
                const HVX_Vector * k[8][2], * v[8][2];
                for (int f = 0; f < a->n_keys; ++f) {
                    for (int c = 0; c < 2; ++c) {
                        k[f][c] = a->kk + f * a->kstep + h + c, v[f][c] = a->kv + f * a->kstep + h + c;
                    }
                }
                for (int j = 0; j < 16; ++j) {
                    wm_frame_soft(t[h] + j, t[h + 1] + j, t[h][j], t[h + 1][j], (const HVX_Vector * const (*)[2]) k, (const HVX_Vector * const (*)[2]) v, a->n_keys);
                }
            }
        }
        if (a->post & 4) {
            for (uint32_t c = 0; c < a->n_ct; c += 2) {
                wm_transpose_pair(t[c], t[c]);
            }
        }
    }
}

// ---- state of one linear layer with extras ----
typedef struct {
    const wm_ext_t *         ext, * norm;  // norm: the extras when the input conversion needs them
    struct htp_ops_context * octx;
    __fp16 *                 bias[2], * ones, * gate, * tmp;
    uint32_t                 mc, nc, n, m;
} wm_real_t;

// Chunks of nc output columns that must be there before their rows can be finished; 0 = nothing to do on the outputs
static uint32_t wm_ext_unit(const wm_ext_t * e, uint32_t nc) {
    uint32_t u = 0;
    for (int p = 0; e && p < e->n_parts; ++p) {
        u = e->part[p].post ? hex_smax(u, hex_smax(1, (uint32_t) e->part[p].nd / nc)) : u;
    }
    return u;
}

static size_t wm_ext_size(const wm_ext_t * e, uint32_t mc, uint32_t nc, uint32_t n) {  // bytes of fast memory, whole tiles
    return !e ? 0 : (e->off_bias ? (size_t) (2 * nc / 32 + (e->n_sets > 1 ? 2 * mc / 32 : 1)) * WM_TILE : 0) +
                        (e->off_gate ? hex_align_up((size_t) n / 32 * 256, WM_TILE) + WM_TILE : 0);
}

static void wm_ext_init(wm_real_t * x, const wm_ext_t * e, struct htp_ops_context * octx, uint8_t * p, uint32_t mc, uint32_t nc, uint32_t n, uint32_t m) {
    memset(x, 0, sizeof(*x));
    if (!e) {
        return;
    }
    x->ext = e, x->norm = e->off_s ? e : NULL, x->octx = octx, x->mc = mc, x->nc = nc, x->n = n, x->m = m;
    if (e->off_bias) {
        const uint32_t nt = 2 * nc / 32;
        x->bias[0] = (__fp16 *) p, x->bias[1] = x->bias[0] + (size_t) nt / 2 * WM_ELMS;
        for (uint32_t v = 0; v < nt * 16; ++v) {
            ((HVX_Vector *) p)[v] = Q6_V_vzero();
        }
        x->ones = x->bias[0] + (size_t) nt * WM_ELMS;
        for (uint32_t v = 0; v < 16; ++v) {  // one set: depths 0 and 1 are 1 in every row
            ((HVX_Vector *) x->ones)[v] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(8), Q6_Vh_vsplat_R(0x3c00), Q6_V_vzero());
        }
        p += (size_t) (nt + (e->n_sets > 1 ? 2 * mc / 32 : 1)) * WM_TILE;
    }
    if (e->off_gate) {
        const HVX_Vector * g = WM_EXT(e, off_gate);
        x->gate              = (__fp16 *) p;
        for (uint32_t c = 0; c < n / 32; ++c) {
            ((HVX_Vector *) p)[2 * c] = g[c], ((HVX_Vector *) p)[2 * c + 1] = Q6_V_vzero();
        }
        x->tmp = (__fp16 *) (p + hex_align_up((size_t) n / 32 * 256, WM_TILE));
    }
}

// The bias and gate of a job on column chunk i of the row block that starts at row mr (the block'th one); its slot is free
static __attribute__((noinline)) void wm_ext_job(wm_real_t * x, wm_job_t * job, uint32_t slot, uint32_t block, uint32_t mr, uint32_t n_rt, uint32_t i) {
    const wm_ext_t * const e = x->ext;
    const uint32_t         c0 = i * x->nc / 32;
    if (e->off_bias) {
        const HVX_Vector * b = WM_EXT(e, off_bias) + c0;
        HVX_Vector *       t = (HVX_Vector *) x->bias[slot];
        for (uint32_t c = 0; c < job->n_col_tiles; ++c) {
            for (int s = 0; s < e->n_sets; ++s) {
                t[c * 16 + s] = b[s * (x->n / 32) + c];
            }
        }
        job->bias = x->bias[slot], job->ones = x->ones;
        if (e->n_sets > 1) {
            job->ones        = x->ones + (size_t) (block % 2) * (x->mc / 32) * WM_ELMS;
            job->ones_stride = 1;
            for (uint32_t v = 0; i == 0 && v < n_rt * 16; ++v) {  // one row pair per vector
                const int s = hex_smin((mr + 2 * v) / e->set_rows, e->n_sets - 1);
                ((HVX_Vector *) job->ones)[v] = Q6_V_vmux_QVV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(8 * s + 8), Q6_Q_vsetq_R(8 * s)), Q6_Vh_vsplat_R(0x3c00), Q6_V_vzero());
            }
        }
    }
    if (e->off_gate) {
        job->gate = x->gate + (size_t) c0 * 128, job->tmp = x->tmp;
    }
}

// Column chunk i of the block that starts at row mr is done, in output buffer o (n_out buffers of o_size bytes, used in turn): the pass
// over whole rows when this chunk completes its unit, then the store of what is finished
static __attribute__((noinline)) void wm_ext_store(wm_real_t * x, wm_dma_t * d, int n_threads, __fp16 * out, size_t o_size, uint32_t n_out, uint32_t * o_seq,
                                                   uint32_t o, uint32_t mr, uint32_t n_rows, uint32_t i) {
    const wm_ext_t * const e = x->ext;
    const uint32_t         c = i * x->nc, n_rt = hmx_ceil_div(n_rows, 32), nct = x->nc / 32;
    int                    p = 0;
    while (p + 1 < e->n_parts && c >= (uint32_t) e->part[p].c1) {
        ++p;
    }
    const struct htp_tensor * dst = e->part[p].src ? x->octx->src[e->part[p].src] : x->octx->dst;
    const uint32_t            ci = (c - e->part[p].c0) / x->nc, row_t = dst->nb[1] / 64;
    const uint32_t            U = e->part[p].post ? hex_smax(1, (uint32_t) e->part[p].nd / x->nc) : 1;
    if (ci % U != U - 1) {
        return;
    }
#define WM_XB(q) ((o + n_out - (U - 1) + (q)) % n_out)
    if (e->part[p].post) {
        wm_post_job_t j;
        const uint32_t f = (ci + 1 - U) * nct;  // first column tile of the unit in its part
        for (uint32_t q = 0; q < U; ++q) {
            j.buf[q] = (HVX_Vector *) ((uint8_t *) out + (size_t) WM_XB(q) * o_size);
        }
        j.nct = nct, j.n_ct = U * nct, j.n_rt = n_rt, j.ndt = e->part[p].nd / 32, j.dht = e->dh / 32, j.post = e->part[p].post, j.n_keys = e->n_keys;
        j.iw   = e->part[p].off_iw ? WM_EXT(e, part[p].off_iw) + f : NULL;
        j.rope = e->rope ? (const HVX_Vector *) x->octx->src[e->rope]->data + (size_t) (mr / 32) * 2 * j.dht * 16 : NULL;
        j.kstep = (e->part[p].c1 - e->part[p].c0) / 32;
        j.kk = e->off_kk ? WM_EXT(e, off_kk) + f : NULL, j.kv = e->off_kv ? WM_EXT(e, off_kv) + f : NULL;
        worker_pool_run_func(x->octx->ctx->worker_pool, wm_post_fn, &j, hex_smin(n_threads, (int) n_rt));
    }
    for (uint32_t q = 0; q < U; ++q) {
        const uint32_t b = WM_XB(q);
        wm_push(d, (uint8_t *) dst->data + ((size_t) (mr / 32) * row_t + (ci + 1 - U + q) * nct) * WM_TILE, (uint8_t *) out + (size_t) b * o_size,
                (size_t) row_t * WM_TILE, (size_t) nct * WM_TILE, (size_t) nct * WM_TILE, n_rt);
        o_seq[b] = d->pushed - 1;
    }
#undef WM_XB
}

// ---- attention over the frames of a token (layout 16384): q, keys and values in tile order, 64 columns per head ----
// Row r = frame * op_params[1] + position; every row attends to the rows of its position in all frames. Sources q [heads * 64, rows],
// k, v [heads * 64, op_params[7] segments of the same padded rows], 3 frames each; op_params[6] = rows without padding.
// Two heads at a time in fast memory, the next two are fetched meanwhile.
typedef struct {
    const HVX_Vector * q, * k, * v;
    HVX_Vector *       o;
    uint32_t           hct, seg_v, segs, frame;  // column tiles per group, vectors per segment, segments, rows per frame
} wm_frame_job_t;

static void wm_frame_fn(unsigned int n, unsigned int i, void * data) {
    const wm_frame_job_t * a = (const wm_frame_job_t *) data;
    const uint32_t         pairs = a->frame / 2, p1 = pairs * (i + 1) / n;
#define WM_FV(p) ((size_t) ((p) / 16) * a->hct * 16 + (p) % 16)  // vector of row pair p in the first column tile
    for (uint32_t p = pairs * i / n; p < p1; ++p) {
        for (uint32_t h = 0; h < a->hct; h += 2) {
            const HVX_Vector * k[8][2], * v[8][2];
            for (uint32_t f = 0; f < 3 * a->segs; ++f) {
                const size_t at = (f / 3) * a->seg_v + WM_FV((f % 3) * pairs + p) + h * 16;
                k[f][0] = a->k + at, k[f][1] = a->k + at + 16, v[f][0] = a->v + at, v[f][1] = a->v + at + 16;
            }
            for (uint32_t f = 0; f < 3; ++f) {
                const size_t at = WM_FV(f * pairs + p) + h * 16;
                wm_frame_soft(a->o + at, a->o + at + 16, a->q[at], a->q[at + 16], (const HVX_Vector * const (*)[2]) k, (const HVX_Vector * const (*)[2]) v, 3 * a->segs);
            }
        }
    }
#undef WM_FV
}

static int wm_frame_attn(struct htp_ops_context * octx) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const q = octx->src[0], * const k = octx->src[1], * const v = octx->src[2], * const dst = octx->dst;
    const uint32_t cols = q->ne[0], rows = q->ne[1], frame = octx->op_params[1], segs = octx->op_params[7], hct = 4;
    if (cols % (32 * hct) || rows % 32 || frame % 2 || 3 * frame > rows || segs < 1 || segs > 2 || k->ne[0] != cols || v->ne[0] != cols || k->ne[1] < segs * rows ||
        v->ne[1] < segs * rows || dst->ne[0] != cols || dst->ne[1] != rows) {
        FARF(ERROR, "wm-frame-attn: shapes");
        return -1;
    }
    const uint32_t n_rt = rows / 32, ct = cols / 32, n_g = ct / hct;
    const size_t   one = (size_t) n_rt * hct * WM_TILE, set = one * (2 + 2 * segs);
    if (2 * set > ctx->vtcm_size) {
        FARF(ERROR, "wm-frame-attn: fast memory");
        return -1;
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    wm_dma_t d = { ctx->dma[0], 0, 0 };
    uint32_t seq[2];
#define WM_FA_FETCH(g)                                                                                                                  \
    do {                                                                                                                                \
        uint8_t * b_ = (uint8_t *) ctx->vtcm_base + ((g) % 2) * set;                                                                    \
        wm_fetch(&d, b_, (const uint8_t *) q->data, ct, 0, n_rt, (g) * hct, hct);                                                       \
        wm_fetch(&d, b_ + one, (const uint8_t *) k->data, ct, 0, segs * n_rt, (g) * hct, hct);                                          \
        seq[(g) % 2] = wm_fetch(&d, b_ + (1 + segs) * one, (const uint8_t *) v->data, ct, 0, segs * n_rt, (g) * hct, hct);              \
    } while (0)
    WM_FA_FETCH(0);
    for (uint32_t g = 0; g < n_g; ++g) {
        uint8_t * const b = (uint8_t *) ctx->vtcm_base + (g % 2) * set, * const o = b + (1 + 2 * segs) * one;
        if (g + 1 < n_g) {
            WM_FA_FETCH(g + 1);  // behind the store of group g - 1, whose result buffer is written again only after these have arrived
        }
        wm_wait(&d, seq[g % 2]);
        for (uint32_t x = 3 * frame / 2; x < rows / 2; ++x) {  // padding rows of the result
            for (uint32_t c = 0; c < hct; ++c) {
                ((HVX_Vector *) o)[(size_t) (x / 16 * hct + c) * 16 + x % 16] = Q6_V_vzero();
            }
        }
        wm_frame_job_t j = { (const HVX_Vector *) b, (const HVX_Vector *) (b + one), (const HVX_Vector *) (b + (1 + segs) * one), (HVX_Vector *) o,
                             hct, (uint32_t) (one / sizeof(HVX_Vector)), segs, frame };
        worker_pool_run_func(ctx->worker_pool, wm_frame_fn, &j, octx->n_threads);
        wm_push(&d, (uint8_t *) dst->data + (size_t) g * hct * WM_TILE, o, (size_t) ct * WM_TILE, (size_t) hct * WM_TILE, (size_t) hct * WM_TILE, n_rt);
    }
#undef WM_FA_FETCH
    wm_drain(&d);
    g_op_direct = 1;
    return 0;
}

#endif

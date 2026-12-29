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
//             the matrix; & 2 (with 1): rotary embedding; & 4: tiles transposed (keys of the attention); & 8 (with 3, nd = dh = 64, no off_iw):
//             norm and rotary on transposed tiles, the tables of rope are transposed too
//   rope      source with the rotary tables, tile order: per row tile dh / 32 tiles of cos, then dh / 32 tiles of -sin | +sin
#ifndef WM_REAL_H
#define WM_REAL_H

typedef struct {
    int32_t off_s, off_bias, n_sets, set_rows, off_gate, n_parts;
    struct {
        int32_t c0, c1, src, post, nd, off_iw;
    } part[3];
    int32_t rope, dh;
} wm_ext_t;
#define WM_EXT(e, f) ((e)->f ? (const HVX_Vector *) ((const uint8_t *) (e) + (e)->f) : NULL)

// The lane sums of a[0 .. 7] (f32) in one vector, each in four lanes; wm_spread8 is the way back: a[i] = value i in every lane
static inline HVX_Vector wm_sum8(HVX_Vector * a) {
    for (int n = 4; n >= 1; n /= 2) {
        for (int i = 0; i < n; ++i) {
            const HVX_VectorPair w = Q6_W_vshuff_VVR(a[2 * i + 1], a[2 * i], -4);
            a[i]                   = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w));
        }
    }
    const HVX_Vector h = Q6_Vsf_vadd_VsfVsf(a[0], Q6_V_vror_VR(a[0], 64));
    return Q6_Vsf_vadd_VsfVsf(h, Q6_V_vror_VR(h, 32));
}

static inline void wm_spread8(HVX_Vector * a, HVX_Vector v) {
    a[0] = v;
    for (int n = 1; n < 8; n *= 2) {
        for (int i = n - 1; i >= 0; --i) {
            const HVX_VectorPair w = Q6_W_vdeal_VVR(a[i], a[i], -4);
            a[2 * i + 1] = Q6_V_hi_W(w), a[2 * i] = Q6_V_lo_W(w);
        }
    }
}

// The vector threads read fast memory at one vector per packet (2 cycles) in address order. It has 4 banks, 128 bytes each in turn: vectors a
// multiple of 512 bytes apart, one after the other, cost 8 - 16 cycles. So the loops below take 4 neighbours of a tile, then the next tile.
// Sums stay in qf32 until they are complete.

// LayerNorm times a scale per column of the rows of one row tile, in place, four row pairs at a time
static __attribute__((noinline)) void wm_ln_tiles(HVX_Vector * t, uint32_t k, float eps, const HVX_Vector * scale) {
    const uint32_t   nc  = k / 32;
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), inv = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) k)), e = hvx_vec_splat_f32(eps), zero = Q6_V_vzero();
    for (uint32_t j = 0; j < 16; j += 4) {
        HVX_Vector s[8], m[8];
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            s[i] = m[i] = zero;
        }
        for (uint32_t c = 0; c < nc; ++c) {
            const HVX_Vector * x = t + c * 16 + j;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(x[i], x[i]), w = Q6_Wqf32_vmpy_VhfVhf(x[i], one);
                s[2 * i]     = Q6_Vqf32_vadd_Vqf32Vqf32(s[2 * i], Q6_V_lo_W(q));
                s[2 * i + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(s[2 * i + 1], Q6_V_hi_W(q));
                m[2 * i]     = Q6_Vqf32_vadd_Vqf32Vqf32(m[2 * i], Q6_V_lo_W(w));
                m[2 * i + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(m[2 * i + 1], Q6_V_hi_W(w));
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            s[i] = Q6_Vsf_equals_Vqf32(s[i]), m[i] = Q6_Vsf_equals_Vqf32(m[i]);
        }
        const HVX_Vector mf  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(wm_sum8(m), inv));
        const HVX_Vector var = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(wm_sum8(s), inv), Q6_Vqf32_vmpy_VsfVsf(mf, mf));
        wm_spread8(s, hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(var, e))));
        wm_spread8(m, mf);
        for (uint32_t c = 0; c < nc; ++c) {
            HVX_Vector *     x  = t + c * 16 + j;
            const HVX_Vector sc = scale[c];
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const HVX_VectorPair q  = Q6_Wqf32_vmpy_VhfVhf(x[i], one);
                const HVX_Vector     lo = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_V_lo_W(q), m[2 * i]), Q6_Vqf32_vmpy_VsfVsf(s[2 * i], sc));
                const HVX_Vector     hi = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(Q6_V_hi_W(q), m[2 * i + 1]), Q6_Vqf32_vmpy_VsfVsf(s[2 * i + 1], sc));
                x[i]                    = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(hi, lo));
            }
        }
    }
}

// ---- pass over whole rows of output tiles in fast memory (post) ----
#define WM_MAX_UNIT 16
typedef struct {
    HVX_Vector *       buf[WM_MAX_UNIT];  // the unit's chunks: [n_rt][nct tiles]
    uint32_t           nct, n_ct, n_rt;   // column tiles of a chunk and of the unit, row tiles
    uint32_t           ndt, dht;          // column tiles per norm, per head
    int                post;
    const HVX_Vector * iw;                // of the unit's first column tile
    const HVX_Vector * rope;              // of the first row tile
    atomic_uint        next;              // row tile the next free thread takes
} wm_post_job_t;

// Norm over ndt column tiles t[] and rotary embedding of the rows of one row tile, four row pairs at a time; both flags are constants at the calls
static __attribute__((always_inline)) inline void wm_norm_rope_impl(HVX_Vector * const * t, uint32_t ndt, const HVX_Vector * iw, const HVX_Vector * rope, uint32_t dht,
                                                                    const bool has_iw, const bool has_rope) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), inv = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) (32 * ndt))), e = hvx_vec_splat_f32(1e-6f);
    const HVX_Vector swap = Q6_V_vsplat_R(0x04040404), zero = Q6_V_vzero();  // vdelta control: exchange neighbouring words
    for (uint32_t j = 0; j < 16; j += 4) {
        HVX_Vector s[8];
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            s[i] = zero;
        }
        for (uint32_t c = 0; c < ndt; ++c) {
            const HVX_Vector * x = t[c] + j;
            const HVX_Vector   w = has_iw ? iw[c] : one;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                HVX_VectorPair q;
                if (has_iw) {
                    const HVX_Vector y = Q6_Vqf16_vmpy_VhfVhf(x[i], w);  // the values before w
                    q = Q6_Wqf32_vmpy_Vqf16Vqf16(y, y);
                } else {
                    q = Q6_Wqf32_vmpy_VhfVhf(x[i], x[i]);
                }
                s[2 * i]     = Q6_Vqf32_vadd_Vqf32Vqf32(s[2 * i], Q6_V_lo_W(q));
                s[2 * i + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(s[2 * i + 1], Q6_V_hi_W(q));
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            s[i] = Q6_Vsf_equals_Vqf32(s[i]);
        }
        const HVX_Vector ms = Q6_Vqf32_vmpy_VsfVsf(wm_sum8(s), inv);
        wm_spread8(s, hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(ms, e))));
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            s[i] = Q6_Vqf32_vadd_VsfVsf(s[i], zero);
        }
        for (uint32_t c = 0; c < ndt; ++c) {
            HVX_Vector *       x  = t[c] + j;
            const HVX_Vector * co = has_rope ? rope + (c % dht) * 16 + j : NULL, * si = has_rope ? co + dht * 16 : NULL;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(x[i], has_rope ? co[i] : one);
                if (has_rope) {
                    const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vdelta_VV(x[i], swap), si[i]);
                    p = Q6_W_vcombine_VV(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p), Q6_V_hi_W(q)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_lo_W(q)));
                }
                x[i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p), s[2 * i + 1]), Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p), s[2 * i])));
            }
        }
    }
}
static __attribute__((noinline)) void wm_norm_rope(HVX_Vector * const * t, uint32_t ndt, const HVX_Vector * iw, const HVX_Vector * rope, uint32_t dht) {
    if (iw && rope) {
        wm_norm_rope_impl(t, ndt, iw, rope, dht, true, true);
    } else if (rope) {
        wm_norm_rope_impl(t, ndt, iw, rope, dht, false, true);
    } else if (iw) {
        wm_norm_rope_impl(t, ndt, iw, rope, dht, true, false);
    } else {
        wm_norm_rope_impl(t, ndt, iw, rope, dht, false, false);
    }
}

// The same for a head of 64 columns in two transposed tiles x[32] (a vector: 2 columns of 32 rows): one sum and one root for all 32 rows.
// The rotary tables are transposed as well: rope[0 .. 31] cosines, [32 .. 63] sines
static __attribute__((noinline)) void wm_norm_rope_t(HVX_Vector * x, const HVX_Vector * rope) {
    const HVX_Vector swap = Q6_V_vsplat_R(0x02020202), zero = Q6_V_vzero();  // vdelta control: exchange the two columns
    HVX_Vector       lo[2] = { zero, zero }, hi[2] = { zero, zero };
    for (uint32_t c = 0; c < 32; c += 4) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(x[c + i], x[c + i]);
            lo[i % 2] = Q6_Vqf32_vadd_Vqf32Vqf32(lo[i % 2], Q6_V_lo_W(q)), hi[i % 2] = Q6_Vqf32_vadd_Vqf32Vqf32(hi[i % 2], Q6_V_hi_W(q));
        }
    }
    const HVX_Vector sum = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(lo[0], lo[1]), Q6_Vqf32_vadd_Vqf32Vqf32(hi[0], hi[1]));
    const HVX_Vector ms  = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(sum), hvx_vec_splat_f32(1.0f / 64));
    const HVX_Vector r   = Q6_Vqf32_vadd_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(ms, hvx_vec_splat_f32(1e-6f)))), zero);
    for (uint32_t c = 0; c < 32; c += 4) {
        HVX_Vector v[4], co[4], si[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            v[i] = x[c + i];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            co[i] = rope[c + i];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            si[i] = rope[32 + c + i];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v[i], co[i]), q = Q6_Wqf32_vmpy_VhfVhf(Q6_V_vdelta_VV(v[i], swap), si[i]);
            const HVX_Vector     a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_lo_W(q)), b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p), Q6_V_hi_W(q));
            x[c + i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_Vqf32Vqf32(b, r), Q6_Vqf32_vmpy_Vqf32Vqf32(a, r)));
        }
    }
}

static __attribute__((noinline)) void wm_post_fn(unsigned int n, unsigned int i, void * data) {  // not inlined: the calling thread's stack is short
    wm_post_job_t * a = (wm_post_job_t *) data;
    for (uint32_t r; (r = atomic_fetch_add(&a->next, 1)) < a->n_rt;) {
        HVX_Vector * t[WM_MAX_UNIT * 16];
        for (uint32_t c = 0; c < a->n_ct; ++c) {
            t[c] = a->buf[c / a->nct] + (size_t) (r * a->nct + c % a->nct) * 16;
        }
        const HVX_Vector * rope = (a->post & 2) ? a->rope + (size_t) r * 2 * a->dht * 16 : NULL;
        if (a->post & 8) {
            for (uint32_t c = 0; c < a->n_ct; c += 2) {
                wm_transpose_pair(t[c], t[c]);
                wm_norm_rope_t(t[c], rope);
                if (!(a->post & 4)) {
                    wm_transpose_pair(t[c], t[c]);
                }
            }
            continue;
        }
        for (uint32_t u = 0; (a->post & 1) && u < a->n_ct; u += a->ndt) {
            wm_norm_rope(t + u, a->ndt, a->iw ? a->iw + u : NULL, rope, a->dht);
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
    HVX_Vector *             rope[2];      // tables of the row blocks, by parity
    uint32_t                 rope_seq[2];
    // the pass the vector threads are at; its buffers can be stored (wm_ext_flush, wm_ext_late) when they are done
    wm_post_job_t            post;
    uint64_t                 busy;         // output buffers of that pass, a bit each; 0 = none
    uint8_t *                to;           // where the first of them goes, and the distance of its row tiles there in tiles
    uint32_t                 to_row, u_o;  // u_o: the first of them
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
                        (e->off_gate ? hex_align_up((size_t) n / 32 * 256, WM_TILE) + 2 * WM_TILE : 0) + (e->rope ? 2 * (size_t) (mc / 32) * (e->dh / 16) * WM_TILE : 0);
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
        p += hex_align_up((size_t) n / 32 * 256, WM_TILE) + 2 * WM_TILE;
    }
    for (int i = 0; e->rope && i < 2; ++i) {
        x->rope[i] = (HVX_Vector *) (p + (size_t) i * (mc / 32) * (e->dh / 16) * WM_TILE);
    }
}

static void wm_ext_rope(wm_real_t * x, wm_dma_t * d, uint32_t block) {  // fetches the block's rotary tables, if there is such a block
    if (x->ext && x->ext->rope && block * x->mc < x->m) {
        x->rope_seq[block % 2] = wm_fetch(d, x->rope[block % 2], (const uint8_t *) x->octx->src[x->ext->rope]->data, x->ext->dh / 16, block * x->mc / 32,
                                          hmx_ceil_div(hex_smin(x->m - block * x->mc, x->mc), 32), 0, x->ext->dh / 16);
    }
}

// Finished buffers whose store is not queued yet, oldest first. One goes out with every job, behind the job's weights: a whole unit
// in one piece (1.4 - 1.7 MB) held up the weights queued behind it by 25 - 30 us
static struct {
    uint8_t * to;
    uint32_t  to_row, nct, n_rt, b;
} wm_late[WM_MAX_OUT];
static uint32_t wm_late_a, wm_late_b;  // [a, b) of the ring; every buffer is in it at most once

static __attribute__((noinline)) void wm_ext_late(wm_dma_t * d, __fp16 * out, size_t o_size, uint32_t * o_seq, uint32_t n) {
    for (; n && wm_late_a != wm_late_b; --n, ++wm_late_a) {
        const uint32_t q = wm_late_a % WM_MAX_OUT, w = wm_late[q].nct * WM_TILE;
        wm_push(d, wm_late[q].to, (uint8_t *) out + (size_t) wm_late[q].b * o_size, (size_t) wm_late[q].to_row * WM_TILE, w, w, wm_late[q].n_rt);
        o_seq[wm_late[q].b] = d->pushed - 1;
    }
}

// Buffer b is needed next: queue the stores up to its own
static inline void wm_ext_free(wm_dma_t * d, __fp16 * out, size_t o_size, uint32_t * o_seq, uint32_t b) {
    for (uint32_t q = wm_late_a; q != wm_late_b; ++q) {
        if (wm_late[q % WM_MAX_OUT].b == b) {
            wm_ext_late(d, out, o_size, o_seq, q + 1 - wm_late_a);
            return;
        }
    }
}

// The vector threads are done with the pass: its buffers can be stored
static __attribute__((noinline)) void wm_ext_flush(wm_real_t * x, uint32_t n_out) {
    const wm_post_job_t * j = &x->post;
    for (uint32_t q = 0; x->busy && q < j->n_ct / j->nct; ++q, ++wm_late_b) {
        __asm__ __volatile__("" : : : "memory");  // or 8 rounds become vector code with 7 KB of a short stack
        const uint32_t e = wm_late_b % WM_MAX_OUT;
        wm_late[e].to = x->to + (size_t) q * j->nct * WM_TILE, wm_late[e].to_row = x->to_row, wm_late[e].nct = j->nct, wm_late[e].n_rt = j->n_rt;
        wm_late[e].b = (x->u_o + q) % n_out;
    }
    x->busy = 0;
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

// Column chunk i of the block that starts at row mr is done, in output buffer o (n_out buffers of o_size bytes, used in turn). Stores it, or
// starts the vector threads on its unit when it completes one (after what they are at) and returns true
static __attribute__((noinline)) bool wm_ext_store(wm_real_t * x, wm_dma_t * d, __fp16 * out, size_t o_size, uint32_t n_out, uint32_t * o_seq,
                                                   uint32_t o, uint32_t mr, uint32_t n_rows, uint32_t i) {
    const wm_ext_t * const e = x->ext;
    const uint32_t         c = i * x->nc, nct = x->nc / 32, block = mr / x->mc;
    int                    p = 0;
    while (p + 1 < e->n_parts && c >= (uint32_t) e->part[p].c1) {
        ++p;
    }
    const struct htp_tensor * dst = e->part[p].src ? x->octx->src[e->part[p].src] : x->octx->dst;
    const uint32_t            ci = (c - e->part[p].c0) / x->nc, U = e->part[p].post ? hex_smax(1, (uint32_t) e->part[p].nd / x->nc) : 1;
    if (ci % U != U - 1) {
        return false;
    }
    const uint32_t  f = (ci + 1 - U) * nct, to_row = dst->nb[1] / 64, n_rt = hmx_ceil_div(n_rows, 32);  // f: first column tile of the unit in its part
    uint8_t * const to = (uint8_t *) dst->data + ((size_t) (mr / 32) * to_row + f) * WM_TILE;
    if (!e->part[p].post) {
        wm_push(d, to, (uint8_t *) out + (size_t) o * o_size, (size_t) to_row * WM_TILE, (size_t) nct * WM_TILE, (size_t) nct * WM_TILE, n_rt);
        o_seq[o] = d->pushed - 1;
        return false;
    }
    wm_post_job_t *             j    = &x->post;
    const worker_pool_context_t pool = x->octx->ctx->worker_pool;
    if (x->busy) {
        wm_post_fn(x->octx->n_threads, 0, j);
    }
    worker_pool_finish(pool);
    wm_ext_flush(x, n_out);
    x->to_row = to_row, x->to = to, x->u_o = (o + n_out - (U - 1)) % n_out;
#pragma clang loop vectorize(disable) unroll(disable)
    for (uint32_t q = 0; q < U; ++q) {
        const uint32_t b = (x->u_o + q) % n_out;
        x->busy |= 1ull << b, j->buf[q] = (HVX_Vector *) ((uint8_t *) out + (size_t) b * o_size);
    }
    j->nct = nct, j->n_ct = U * nct, j->n_rt = n_rt, j->ndt = e->part[p].nd / 32, j->dht = e->dh / 32, j->post = e->part[p].post;
    j->iw = e->part[p].off_iw ? WM_EXT(e, part[p].off_iw) + f : NULL, j->rope = x->rope[block % 2];
    if (ci + 1 == U && p == 0) {
        wm_ext_rope(x, d, block + 1);  // into the buffer of block - 1, whose passes are over
    }
    if (j->post & 2) {
        wm_wait(d, x->rope_seq[block % 2]);
    }
    atomic_store(&j->next, 0);
    worker_pool_start(pool, wm_post_fn, j, x->octx->n_threads);
    return true;
}

// ---- attention over the frames of a token (layout 16384): q, keys and values in tile order with transposed tiles, 64 columns per head ----
// Row r = frame * op_params[1] + position; every row attends to the rows of its position in all frames. Sources q [heads * 64, rows],
// k, v [heads * 64, op_params[7] segments of the same padded rows], 3 frames each; the result has ordinary tiles.
// In a transposed tile a vector holds 2 columns of 32 rows, so 32 positions are computed at once and no lane is ever summed up.
// Two heads at a time in fast memory, the next two are fetched meanwhile.
#define WM_FRAME_TMP 40  // vectors of fast memory per thread: a result, the scores of one frame
typedef struct {
    const HVX_Vector * q, * k, * v;
    HVX_Vector *       o, * tmp;                       // WM_FRAME_TMP vectors per thread
    uint32_t           hct, seg_v, segs, frame, n_rt;  // column tiles per group, vectors per segment, segments, rows per frame, row tiles
} wm_frame_job_t;

typedef struct {
    const HVX_Vector * a, * b;  // rows [first, + 32) of a head: from the upper half of a on when shifted
    bool               half;
} wm_rows_t;
static inline void wm_rows4(HVX_Vector * d, const wm_rows_t * x, uint32_t c) {  // vectors c .. c + 3, neighbours one after the other
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        d[i] = x->a[c + i];
    }
    if (x->half) {
        HVX_Vector e[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            e[i] = x->b[c + i];
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            d[i] = Q6_V_valign_VVR(e[i], d[i], 64);
        }
    }
}

// Scores of one frame of q against nk frames of keys, summed over the head's 32 vectors
static __attribute__((always_inline)) inline void wm_frame_scores(HVX_Vector * s, const wm_rows_t * q, const wm_rows_t * k, const uint32_t nk) {
    HVX_Vector lo[6], hi[6];
#pragma clang loop unroll(full)
    for (uint32_t g = 0; g < nk; ++g) {
        lo[g] = hi[g] = Q6_V_vzero();
    }
    for (uint32_t c = 0; c < 32; c += 4) {
        HVX_Vector x[4], y[4];
        wm_rows4(x, q, c);
#pragma clang loop unroll(full)
        for (uint32_t g = 0; g < nk; ++g) {
            wm_rows4(y, &k[g], c);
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

// The values of nk frames weighted with p (fp16, twice per 32-bit lane)
static __attribute__((always_inline)) inline void wm_frame_values(HVX_Vector * o, const HVX_Vector * p, const wm_rows_t * v, const uint32_t nk) {
    for (uint32_t c = 0; c < 32; c += 4) {
        HVX_Vector y[4], lo[4], hi[4];
#pragma clang loop unroll(full)
        for (uint32_t g = 0; g < nk; ++g) {
            wm_rows4(y, &v[g], c);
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

static void wm_frame_fn(unsigned int n, unsigned int i, void * data) {
    const wm_frame_job_t * a = (const wm_frame_job_t *) data;
    const uint32_t         pos_t = hmx_ceil_div(a->frame, 32), heads = a->hct / 2, nk = 3 * a->segs, row_v = a->hct * 16;
    const HVX_Vector       scale = hvx_vec_splat_f32(0.125f), zero = Q6_V_vzero();  // 1 / sqrt(64)
    HVX_Vector * const     o = a->tmp + (size_t) i * WM_FRAME_TMP, * const s = o + 32;
#define WM_FR(base, f) ((wm_rows_t) { (base) + ((size_t) ((f) * a->frame / 32) + P) * row_v + h * 32,                                                       \
                                      (base) + (size_t) hex_smin((f) * a->frame / 32 + P + 1, a->n_rt - 1) * row_v + h * 32, (f) * a->frame % 32 != 0 })
    for (uint32_t u = pos_t * heads * i / n; u < pos_t * heads * (i + 1) / n; ++u) {
        const uint32_t P = u / heads, h = u % heads, pairs = hex_smin(16, a->frame / 2 - P * 16);  // row pairs of this group, 8 in the last one
        wm_rows_t      k[6], v[6];
        for (uint32_t f = 0; f < nk; ++f) {
            k[f] = WM_FR(a->k + (f / 3) * a->seg_v, f % 3), v[f] = WM_FR(a->v + (f / 3) * a->seg_v, f % 3);
        }
        for (uint32_t f = 0; f < 3; ++f) {
            const wm_rows_t q = WM_FR(a->q, f);
            if (nk == 6) {
                wm_frame_scores(s, &q, k, 6);
            } else {
                wm_frame_scores(s, &q, k, 3);
            }
            HVX_Vector m = s[0], sum = zero;
            for (uint32_t g = 1; g < nk; ++g) {
                m = Q6_Vsf_vmax_VsfVsf(m, s[g]);
            }
            for (uint32_t g = 0; g < nk; ++g) {
                s[g] = hvx_vec_exp_f32(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(s[g], m), scale));
                sum  = Q6_Vsf_vadd_VsfVsf(sum, s[g]);
            }
            sum = hvx_vec_inverse_f32(sum);
            for (uint32_t g = 0; g < nk; ++g) {
                const HVX_Vector p = Q6_Vsf_vmpy_VsfVsf(s[g], sum);
                s[g]               = Q6_Vhf_vcvt_VsfVsf(p, p);  // for both columns of a vector
            }
            if (nk == 6) {
                wm_frame_values(o, s, v, 6);
            } else {
                wm_frame_values(o, s, v, 3);
            }
            wm_transpose_pair(o, o);
            for (uint32_t side = 0; side < 2; ++side) {
                for (uint32_t j = 0; j < pairs; ++j) {
                    const uint32_t r = f * a->frame / 2 + P * 16 + j;  // row pair of the result
                    a->o[(size_t) (r / 16) * row_v + h * 32 + side * 16 + r % 16] = o[side * 16 + j];
                }
            }
        }
    }
#undef WM_FR
}

static int wm_frame_attn(struct htp_ops_context * octx) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const q = octx->src[0], * const k = octx->src[1], * const v = octx->src[2], * const dst = octx->dst;
    const uint32_t cols = q->ne[0], rows = q->ne[1], frame = octx->op_params[1], segs = octx->op_params[7], hct = 4;
    if (cols % (32 * hct) || rows % 32 || frame % 16 || 3 * frame > rows || segs < 1 || segs > 2 || k->ne[0] != cols || v->ne[0] != cols || k->ne[1] < segs * rows ||
        v->ne[1] < segs * rows || dst->ne[0] != cols || dst->ne[1] != rows) {
        FARF(ERROR, "wm-frame-attn: shapes");
        return -1;
    }
    const uint32_t n_rt = rows / 32, ct = cols / 32, n_g = ct / hct;
    const size_t   one = (size_t) n_rt * hct * WM_TILE, set = one * (2 + 2 * segs);
    if (2 * set + (size_t) octx->n_threads * WM_FRAME_TMP * sizeof(HVX_Vector) > ctx->vtcm_size) {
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
    uint64_t t_wait = 0, t_run = 0;
    WM_FA_FETCH(0);
    for (uint32_t g = 0; g < n_g; ++g) {
        uint8_t * const b = (uint8_t *) ctx->vtcm_base + (g % 2) * set, * const o = b + (1 + 2 * segs) * one;
        if (g + 1 < n_g) {
            WM_FA_FETCH(g + 1);  // behind the store of group g - 1, whose result buffer is written again only after these have arrived
        }
        const uint64_t t0 = hex_get_cycles();
        wm_wait(&d, seq[g % 2]);
        const uint64_t t1 = hex_get_cycles();
        for (uint32_t x = 3 * frame / 2; x < rows / 2; ++x) {  // padding rows of the result
            for (uint32_t c = 0; c < hct; ++c) {
                ((HVX_Vector *) o)[(size_t) (x / 16 * hct + c) * 16 + x % 16] = Q6_V_vzero();
            }
        }
        wm_frame_job_t j = { (const HVX_Vector *) b, (const HVX_Vector *) (b + one), (const HVX_Vector *) (b + (1 + segs) * one), (HVX_Vector *) o, (HVX_Vector *) ((uint8_t *) ctx->vtcm_base + 2 * set),
                             hct, (uint32_t) (one / sizeof(HVX_Vector)), segs, frame, n_rt };
        worker_pool_run_func(ctx->worker_pool, wm_frame_fn, &j, octx->n_threads);
        t_wait += t1 - t0, t_run += hex_get_cycles() - t1;
        wm_push(&d, (uint8_t *) dst->data + (size_t) g * hct * WM_TILE, o, (size_t) ct * WM_TILE, (size_t) hct * WM_TILE, (size_t) hct * WM_TILE, n_rt);
    }
#undef WM_FA_FETCH
    wm_drain(&d);
    memset(g_wm_ph, 0, sizeof(g_wm_ph)), g_wm_ph[2] = t_wait, g_wm_ph[5] = t_run, g_wm_ph[7] = 1;  // as in phases: waits for transfers, vector threads
    g_op_direct = 1;
    return 0;
}

#endif

// wm-mlp4.h: the whole feed-forward part (up, GELU, down, residual) with 4-bit weights as one kernel (layout bit 65536 alone, included by wm-linear.h). fp16 tile order in and out.
//   The hidden values never leave the fast memory, and all roundings have fixed ranges (calibrated offline), so that the matrix unit does them:
//   input rows:  LayerNorm x scale, minus the channel means, mixed by Hadamard steps (l8_mix4), u8 with one range for all, zero = 128
//   up:          u8 tiles (2 KB, 64 rows x 32 inputs) x 4-bit tiles (1 KB, 64 outputs x 32 inputs: outputs 0 - 31 in the low halves of the bytes, 32 - 63 in the high ones; the product takes
//                as long as one with 32 outputs in 8 bit). The sums leave as u8 with a scale and a bias per hidden unit
//   GELU:        a table of 256 bytes for every tile of 32 hidden units, in place
//   down:        all 280 hidden tiles at once, the sums leave as 16 bits in two byte tiles; vector threads: x column factor + bias + residual
// Rows go in blocks of R groups of 64; for every block the weights are read again. Per block: nu up jobs (cu chunks of 64 outputs each), then nd down jobs (one chunk of 64 outputs).
// The matrix unit runs the whole op as one job of its queue and waits for counters: go (jobs whose weights and buffers are there), ready (input rows), lut (hidden units).
// The vector threads take pieces of gq groups of a job, in order, and input rows of the next block in between. The main thread only moves data.
// src[0] = weights: up [n / 64][k / 32] tiles, then down [k / 64][n / 32] tiles; src[1] = input, src[2] = residual, src[3] = m4_ext_t.
// op params: [0] LayerNorm epsilon (float bits), [1] vector threads, [2] output buffers, [4] weight buffers for down, [9] weight buffers for up, [10] row block, [11] chunks per up job, [12] threads that convert input rows.
// Profile (g_wm_ph, cycles): 0 input rows, 6 pieces (vector threads, summed); 1 the matrix unit's job, of which it waits 5 for up weights, 2 for down weights (and the residual rows queued before them), 3 for input rows and the table;
// 4 the main thread waiting for the transfer that is needed next.
// 8-bit weights (m4_ext_t.bits = 8): a chunk of 64 outputs is two s8 tiles of 1 KB per input tile (outputs 0 - 31 for all input tiles, then 32 - 63) and two products; the same
// tables with the plain exponents. Twice the weight bytes: smaller row blocks.
// Tables and weights: research_dev/wm/mlp4_export.py, which also computes the same result in numpy.
#ifndef WM_MLP4_H
#define WM_MLP4_H

typedef struct {  // offsets in bytes from the start, multiples of 128
    int32_t k, n;
    int32_t off_s, off_mu;       // fp16 [k][2]: LayerNorm scale and channel means
    int32_t off_tu;              // u32 [n / 32][64]: scales, biases of the up sums
    int32_t off_lut;             // u8 [n / 32][256], halves of every 128 bytes interleaved (vlut32)
    int32_t off_td;              // u32 [k / 32][2][64]: high byte, low byte of the down sums
    int32_t off_col, off_bias;   // fp16 [k][2]; column factors 64 times too large
    int32_t off_r;               // fp16 [64]: 1 / step of the mixed inputs
    int32_t bits;                // of the weights: 8, or 4 (also 0)
} m4_ext_t;
#define M4_MAX_G   16
#define M4_MAX_OUT 8
#define M4_WT      1024  // bytes of weights per input tile and chunk of 64 outputs, 4 bit (8 bit: twice, m4_t.wt)
#define M4_AT(e, f) ((const uint8_t *) (e) + (e)->f)

typedef struct {
    struct htp_context * ctx;
    const m4_ext_t *     e;
    uint32_t             K, N, R, n_rt, nb, cu, nu, nd, nj, gq, gp, n_wu, n_wd, n_out, n_in, nw, wt;  // K, N tiles of inputs, hidden units; nj jobs per block, gp pieces per job
    float                eps;
    const uint8_t *      x;
    uint8_t *            in, * hid, * wu[8], * wd[4], * out[M4_MAX_OUT], * res[M4_MAX_OUT], * tmp;
    const uint32_t *     tu, * td;
    const HVX_Vector *   lut;
    atomic_uint          go, prog, next_out, next_in, ready[2 * M4_MAX_G], lut_done[M4_MAX_G], done[M4_MAX_OUT];
} m4_t;

// ---- matrix unit (m4_mul, m4_bias, m4_store8, m4_store16: wm-lin8.h) ----
static inline void m4_until(atomic_uint * v, uint32_t least, int slot) {
    if ((int32_t) (atomic_load(v) - least) < 0) {
        const uint64_t t0 = hex_get_cycles();
        while ((int32_t) (atomic_load(v) - least) < 0) {
            hex_pause();
        }
        g_wm_ph[slot] += hex_get_cycles() - t0;
    }
}

// 8-bit weights: one tile of 32 outputs at a time. Up: the sums leave as u8 (table t); down: as a high and a low byte (tables t, t + 64), as in l8_group
static __attribute__((noinline)) void m8_mul(uint32_t x, uint32_t w, uint32_t K) {
    __builtin_assume(K > 0);
    Q6_mxclracc();
    for (uint32_t k = 0, n; k < K; k += n) {
        n = hex_smin(K - k, 32);
        Q6_activation_ub_mxmem_RR_deep(x + k * 2048, n * 2048 - 1);
        Q6_weight_b_mxmem_RR(w + k * 1024, n * 1024 - 1);
    }
}
static __attribute__((noinline)) void m8_up(uint32_t x, uint32_t w, uint32_t K, uint32_t o) {
    m8_mul(x, w, K);
    Q6_mxmem_AR_after_retain_sat_ub((void *) o, 0);
}
static __attribute__((noinline)) void m8_down(uint32_t x, uint32_t w, uint32_t K, const uint32_t * t, uint32_t o) {
    Q6_bias_mxmem2_A((void *) t);
    m8_mul(x, w, K);
    Q6_mxmem_AR_after_retain_sat_ub((void *) o, 0);
    Q6_bias_mxmem2_A((void *) (t + 64));
    Q6_mxmem_AR_after_ub((void *) (o + 4096), 0);
}

// The products of job J; prev = last output tile written before it, returns its own. A piece is told to the vector threads one piece later: reading its last tile makes sure that the stores
// are through, and right behind the store that would stall
static __attribute__((noinline)) uint32_t m4_job(m4_t * a, uint32_t J, uint32_t prev) {
    const uint32_t b = J / a->nj, j = J % a->nj, G = (hex_smin(a->n_rt - b * 2 * a->R, 2 * a->R) + 1) / 2, ku = b * a->nu + j, kd = b * a->nd + j - a->nu;
    const bool     up = j < a->nu;
    const bool     b8 = a->wt != M4_WT;
    if (!up && !b8) {
        m4_bias(a->td + (j - a->nu) * 256, 4);
    }
    for (uint32_t q = 0; q < a->gp; ++q) {
        const uint32_t g0 = q * a->gq, g1 = hex_smin(g0 + a->gq, G);
        uint32_t       last = prev;
        for (uint32_t g = g0; j == 0 && g < g1; ++g) {
            m4_until(&a->ready[2 * g], b + 1, 3);
            m4_until(&a->ready[2 * g + 1], b + 1, 3);
        }
        if (j == a->nu && g0 < g1) {
            m4_until(&a->lut_done[q], (b + 1) * a->nu, 3);
        }
        for (uint32_t c = 0; up && c < a->cu; ++c) {
            const uint32_t ct = 2 * (j * a->cu + c);
            for (uint32_t h = 0; b8 && h < 2; ++h) {
                Q6_bias_mxmem2_A((void *) (a->tu + (ct + h) * 64));
                for (uint32_t g = g0; g < g1; ++g) {
                    m8_up((uint32_t) a->in + g * a->K * 2048, (uint32_t) a->wu[ku % a->n_wu] + (2 * c + h) * a->K * M4_WT, a->K, (uint32_t) a->hid + (g * a->N + ct + h) * 2048);
                }
            }
            if (b8 && g0 < g1) {
                last = (uint32_t) a->hid + ((g1 - 1) * a->N + ct) * 2048;
                continue;
            }
            m4_bias(a->tu + ct * 64, 2);
            for (uint32_t g = g0; g < g1; ++g) {
                const uint32_t x = (uint32_t) a->in + g * a->K * 2048, w = (uint32_t) a->wu[ku % a->n_wu] + c * a->K * M4_WT;
                last = (uint32_t) a->hid + (g * a->N + ct) * 2048;
                m4_mul(x, w, a->K);
                m4_store8(last);
            }
        }
        for (uint32_t g = g0; !up && g < g1; ++g) {
            const uint32_t x = (uint32_t) a->hid + g * a->N * 2048, w = (uint32_t) a->wd[kd % a->n_wd];
            last = (uint32_t) a->out[kd % a->n_out] + g * 8192;
            if (b8) {
                m8_down(x, w, a->N, a->td + (j - a->nu) * 256, last);
                m8_down(x, w + a->N * M4_WT, a->N, a->td + (j - a->nu) * 256 + 128, last + 2048);
                continue;
            }
            m4_mul(x, w, a->N);
            m4_store16(last, 4096);
        }
        if (q + 1 == a->gp && (j + 1 == a->nu || j + 1 == a->nj)) {  // the other phase waits for these
            (void) *(volatile uint8_t *) (last + (up ? 2048 : 6144));
            atomic_store(&a->prog, (J + 1) * a->gp);
        } else if (prev) {
            (void) *(volatile uint8_t *) prev;
            atomic_store(&a->prog, J * a->gp + q);
        }
        prev = last;
    }
    return prev;
}
static __attribute__((noinline)) void m4_hmx(void * data) {
    m4_t *         a  = (m4_t *) data;
    const uint64_t t0 = hex_get_cycles();
    for (uint32_t J = 0, prev = 0; J < a->nb * a->nj; ++J) {
        m4_until(&a->go, J + 1, J % a->nj < a->nu ? 5 : 2);
        prev = m4_job(a, J, prev);
    }
    g_wm_ph[1] += hex_get_cycles() - t0;
}

// ---- vector threads ----
// Row tile t of the op, whose rows are in y
static __attribute__((noinline)) void m4_in(m4_t * a, uint32_t t, HVX_Vector * y) {
    const uint64_t t0 = hex_get_cycles();
    const uint32_t h  = t % (2 * a->R);
    if (t < a->n_rt) {
        HVX_Vector mean[16], rstd[16];
        l8_stats(y, a->K, a->eps, mean, rstd);
        l8_mix_norm(y, a->K, mean, rstd, (const HVX_Vector *) M4_AT(a->e, off_s), (const HVX_Vector *) M4_AT(a->e, off_mu));
        m4_mix_quant(y, a->K, a->in + (size_t) (h / 2) * a->K * WM_TILE, h % 2, *(const HVX_Vector *) M4_AT(a->e, off_r));
    }
    atomic_store(&a->ready[h], t / (2 * a->R) + 1);
    g_wm_ph[0] += hex_get_cycles() - t0;
}

static __attribute__((noinline)) void m4_table(HVX_Vector * t, const HVX_Vector * tab) {  // one u8 tile through its table
    const HVX_Vector t0 = tab[0], t1 = tab[1];
    for (int v = 0; v < 16; v += 4) {
        HVX_Vector x[4], z[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            x[i] = t[v + i], z[i] = Q6_Vb_vlut32_VbVbI(x[i], t0, 0);
        }
#define M4_OR(T, n)                                       \
    _Pragma("clang loop unroll(full)")                    \
    for (int i = 0; i < 4; ++i) {                         \
        z[i] = Q6_Vb_vlut32or_VbVbVbI(z[i], x[i], T, n);  \
    }
        M4_OR(t0, 1) M4_OR(t0, 2) M4_OR(t0, 3) M4_OR(t1, 4) M4_OR(t1, 5) M4_OR(t1, 6) M4_OR(t1, 7)
#undef M4_OR
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            t[v + i] = z[i];
        }
    }
}

// 32 rows of an output tile from the halves of its byte tiles: (high, low) x col + bias + residual
static __attribute__((always_inline)) inline void m4_tile(HVX_Vector * d, const HVX_Vector * hi, const HVX_Vector * lo, HVX_Vector col, HVX_Vector bias, const HVX_Vector * res) {
    const HVX_Vector sign = Q6_Vh_vsplat_R(0x8000), k = Q6_Vh_vsplat_R(0x2400);  // 1 / 64: the column factors are 64 times too large, they would be subnormal
    for (int j = 0; j < 16; j += 4) {
        const HVX_Vector h0 = hi[j / 2], h1 = hi[j / 2 + 1], l0 = lo[j / 2], l1 = lo[j / 2 + 1];
        HVX_Vector       y[4] = { Q6_Vb_vshuffe_VbVb(h0, l0), Q6_Vb_vshuffo_VbVb(h0, l0), Q6_Vb_vshuffe_VbVb(h1, l1), Q6_Vb_vshuffo_VbVb(h1, l1) };
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const HVX_Vector q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(y[i], sign)), k), col), bias);
            y[i]               = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(q, res[j + i]));
        }
        d[j] = y[0], d[j + 1] = y[1], d[j + 2] = y[2], d[j + 3] = y[3];
    }
}

static __attribute__((noinline)) void m4_piece(m4_t * a, uint32_t p) {
    const uint64_t t0 = hex_get_cycles();
    const uint32_t J = p / a->gp, q = p % a->gp, b = J / a->nj, j = J % a->nj, r0 = b * 2 * a->R, rows = hex_smin(a->n_rt - r0, 2 * a->R);
    const uint32_t g0 = q * a->gq, g1 = hex_smin(g0 + a->gq, (rows + 1) / 2);
    if (j < a->nu) {
        for (uint32_t g = g0; g < g1; ++g) {
            for (uint32_t c = 2 * a->cu * j; c < 2 * a->cu * (j + 1); ++c) {
                m4_table((HVX_Vector *) (a->hid + (size_t) (g * a->N + c) * WM_TILE), a->lut + 2 * c);
            }
        }
        atomic_fetch_add(&a->lut_done[q], 1);
    } else {
        const uint32_t     kd = b * a->nd + j - a->nu, i = kd % a->n_out;
        const HVX_Vector * col = (const HVX_Vector *) M4_AT(a->e, off_col) + 2 * (j - a->nu), * bias = (const HVX_Vector *) M4_AT(a->e, off_bias) + 2 * (j - a->nu);
        for (uint32_t g = g0; g < g1; ++g) {
            for (uint32_t c = 0; c < 2; ++c) {
                HVX_Vector *       X = (HVX_Vector *) (a->out[i] + (size_t) (g * 4 + c) * WM_TILE), * Y = X + 32;
                const HVX_Vector * r = (const HVX_Vector *) (a->res[i] + (size_t) (g * 4 + c) * WM_TILE);
                HVX_Vector         hi[16];  // in place: X is overwritten first; the second half of Y is read before it is written
                for (int v = 0; v < 16; v += 4) {
                    hi[v] = X[v], hi[v + 1] = X[v + 1], hi[v + 2] = X[v + 2], hi[v + 3] = X[v + 3];
                }
                m4_tile(X, hi, Y, col[c], bias[c], r);
                m4_tile(Y, hi + 8, Y + 8, col[c], bias[c], r + 32);
            }
        }
        atomic_fetch_add(&a->done[i], 1);
    }
    g_wm_ph[6] += hex_get_cycles() - t0;
}

static __attribute__((noinline)) void m4_work(unsigned int n, unsigned int i, void * data) {
    m4_t *         a = (m4_t *) data;
    const uint32_t P = a->nb * a->nj * a->gp, C = a->nb * 2 * a->R;
    const size_t   row = (size_t) a->K * WM_TILE;
    HVX_Vector *   y = (HVX_Vector *) (a->tmp + (size_t) (i - 1) * row);
    uint32_t       own = C;
#define M4_TAKE()                                                                                                                                  \
    if (i <= a->n_in && (own = atomic_fetch_add(&a->next_in, 1)) < a->n_rt) {                                                                       \
        dma_queue_push(a->ctx->dma[i], dma_make_ptr(y, a->x + own * row), row, row, row, 1);                                                       \
    }
    M4_TAKE();
    for (;;) {
        const uint32_t prog = atomic_load(&a->prog);
        unsigned int   p    = atomic_load(&a->next_out);
        if (p < P && prog > p) {
            if (atomic_compare_exchange_strong(&a->next_out, &p, p + 1)) {
                m4_piece(a, p);
            }
        } else if (own < C && (own < 2 * a->R || prog >= ((own / (2 * a->R) - 1) * a->nj + a->nu) * a->gp)) {  // up of the block before this one is through with its rows
            if (own < a->n_rt) {
                dma_queue_pop(a->ctx->dma[i]);
            }
            m4_in(a, own, y);
            M4_TAKE();
        } else if (p >= P) {
            break;
        } else {
            hex_pause();
        }
    }
#undef M4_TAKE
    (void) n;
}

static int wm_mlp4(struct htp_ops_context * octx) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const res = octx->src[2], * const dst = octx->dst;
    const m4_ext_t * const          e = (const m4_ext_t *) octx->src[3]->data;
    static m4_t                     a;  // one op at a time
    memset(&a, 0, sizeof(a));
    a.ctx = ctx, a.e = e, a.K = e->k / 32, a.N = e->n / 32, a.R = octx->op_params[10] / 64, a.cu = octx->op_params[11], a.n_out = octx->op_params[2], a.n_wu = octx->op_params[9], a.n_wd = octx->op_params[4];
    a.wt = e->bits == 8 ? 2 * M4_WT : M4_WT;
    a.nw = octx->op_params[1], a.n_in = hex_smin(octx->op_params[12], a.nw), a.n_rt = x->ne[1] / 32, a.x = (const uint8_t *) x->data;
    memcpy(&a.eps, &octx->op_params[0], sizeof(float));
    if (a.nw < 1 || a.nw >= octx->n_threads || !a.n_in || x->ne[1] % 32 || dst->ne[1] < x->ne[1] || x->ne[0] != (uint32_t) e->k || dst->ne[0] != x->ne[0] || res->ne[0] != x->ne[0] ||
        !a.R || a.R > M4_MAX_G || a.K % 16 || a.N % 2 || !a.cu || a.N / 2 % a.cu || a.n_out < 2 || a.n_out > M4_MAX_OUT || a.n_wu < 2 || a.n_wu > 8 || a.n_wd < 2 || a.n_wd > 4 || w->size < (uint64_t) a.N * a.K * a.wt || (e->bits != 8 && e->bits != 4 && e->bits != 0)) {
        WM_FAIL("wm-mlp4: bad shapes or blocks: rows %u k %d n %d groups %u chunks %u", x->ne[1], (int) e->k, (int) e->n, a.R, a.cu);
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    a.nb = hmx_ceil_div(a.n_rt, 2 * a.R), a.nu = a.N / 2 / a.cu, a.nd = a.K / 2, a.nj = a.nu + a.nd, a.gq = hex_smin(a.R, 3), a.gp = hmx_ceil_div(a.R, a.gq);
    const size_t wu_size = (size_t) a.cu * a.K * a.wt, wd_size = (size_t) a.N * a.wt, o_size = (size_t) a.R * 8192, tu_size = (size_t) a.N * 256, lut_size = (size_t) a.N * 256, td_size = (size_t) a.K * 512;
    uint8_t *    p = (uint8_t *) ctx->vtcm_base;
    a.hid = vtcm_seq_alloc(&p, (size_t) a.R * a.N * WM_TILE), a.in = vtcm_seq_alloc(&p, (size_t) a.R * a.K * WM_TILE);
    for (uint32_t i = 0; i < a.n_wu; ++i) {
        a.wu[i] = vtcm_seq_alloc(&p, wu_size);
    }
    for (uint32_t i = 0; i < a.n_wd; ++i) {
        a.wd[i] = vtcm_seq_alloc(&p, wd_size);
    }
    for (uint32_t i = 0; i < a.n_out; ++i) {
        a.out[i] = vtcm_seq_alloc(&p, o_size), a.res[i] = vtcm_seq_alloc(&p, o_size);
    }
    a.tmp = vtcm_seq_alloc(&p, (size_t) a.n_in * a.K * WM_TILE);
    a.tu = (const uint32_t *) vtcm_seq_alloc(&p, tu_size), a.td = (const uint32_t *) vtcm_seq_alloc(&p, td_size), a.lut = (const HVX_Vector *) vtcm_seq_alloc(&p, lut_size);
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-mlp4: fast memory overflow: %zu of %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base), (size_t) ctx->vtcm_size);
    }
    wm_dma_t        d  = { ctx->dma[0], 0, 0 };
    const uint8_t * wu = (const uint8_t *) w->data, * wd = wu + (size_t) a.N / 2 * a.K * a.wt;
    const size_t    ot = 2 * WM_TILE, rt = (size_t) a.K * WM_TILE;  // bytes of a job's output, of the whole output, per row tile
    const uint32_t  n_jobs = a.nb * a.nj, n_down = a.nb * a.nd;
    uint32_t        seq[16], nf = 0, go = 0, stored = 0;            // next job to fetch for, jobs with their data there, down jobs whose rows are on their way out
    wm_push(&d, (void *) a.tu, M4_AT(e, off_tu), tu_size, tu_size, tu_size, 1);
    wm_push(&d, (void *) a.td, M4_AT(e, off_td), td_size, td_size, td_size, 1);
    wm_push(&d, (void *) a.lut, M4_AT(e, off_lut), lut_size, lut_size, lut_size, 1);
    worker_pool_start(ctx->worker_pool, m4_work, &a, a.nw + 1);
    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(m4_hmx, &a));
    while (stored < n_down) {
        const uint32_t prog = atomic_load(&a.prog);
        if (atomic_load(&a.done[stored % a.n_out]) == a.gp) {
            const uint32_t b = stored / a.nd, o = stored % a.nd;
            wm_push(&d, (uint8_t *) dst->data + b * 2 * a.R * rt + o * ot, a.out[stored % a.n_out], rt, ot, ot, hex_smin(a.n_rt - b * 2 * a.R, 2 * a.R));
            atomic_store(&a.done[stored % a.n_out], 0);
            ++stored;
        }
        if (nf < n_jobs && nf - go < 16) {
            const uint32_t b = nf / a.nj, j = nf % a.nj;
            if (j < a.nu) {
                const uint32_t ku = b * a.nu + j, o = ku - a.n_wu;  // the up job that used this buffer
                if (ku < a.n_wu || prog >= (o / a.nu * a.nj + o % a.nu + 1) * a.gp) {
                    seq[nf++ % 16] = wm_push(&d, a.wu[ku % a.n_wu], wu + j * wu_size, wu_size, wu_size, wu_size, 1);
                }
            } else {
                const uint32_t kd = b * a.nd + j - a.nu, o = kd - a.n_wd, i = kd % a.n_out;
                if ((kd < a.n_wd || prog >= (o / a.nd * a.nj + a.nu + o % a.nd + 1) * a.gp) && (kd < a.n_out || stored > kd - a.n_out)) {  // stores go before this transfer in the queue
                    wm_push(&d, a.res[i], (const uint8_t *) res->data + b * 2 * a.R * rt + (j - a.nu) * ot, ot, rt, ot, hex_smin(a.n_rt - b * 2 * a.R, 2 * a.R));
                    seq[nf++ % 16] = wm_push(&d, a.wd[kd % a.n_wd], wd + (j - a.nu) * wd_size, wd_size, wd_size, wd_size, 1);
                }
            }
        }
        if (go < nf && atomic_load(&a.prog) + a.gp * 2 > go * a.gp) {  // only when it is needed soon: this waits
            const uint64_t t0 = hex_get_cycles();
            wm_wait(&d, seq[go % 16]);
            g_wm_ph[4] += hex_get_cycles() - t0;
            atomic_store(&a.go, ++go);
        }
    }
    hmx_queue_pop(ctx->hmx_queue);
    worker_pool_finish(ctx->worker_pool);
    wm_drain(&d);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    g_op_direct = true;
    return 0;
}
#endif

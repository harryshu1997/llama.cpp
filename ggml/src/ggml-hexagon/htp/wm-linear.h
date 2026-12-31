// wm-linear.h   experiment 2026-12-15: linear layers that keep weights and activations in the matrix unit's tile order.
// Included at the end of matmul-ops.c; op_matmul calls wm_op when op_params[8] != 0.
//
// Tile order of a rows x cols fp16 matrix (rows, cols multiples of 32): bytes [row tile][column tile][2,048 bytes].
//   activation / output tile: 128-byte vector j holds rows 2j and 2j+1 interleaved over the tile's 32 columns
//   weight tile (row = output column, column = depth): vector d / 2 holds depths d, d + 1 of the tile's 32 output columns
// A weight matrix in tile order has the size of the F16 matrix it replaces; a chunk of it is fetched by the transfer
// engine straight to where the matrix unit reads it, so the per-call conversion pass on the vector threads is gone.
//
// op_params[8], bits:
//    1  weights are in tile order (required here)
//    2  input is fp16 in tile order: F16 tensor [k, rows padded to 32]
//    4  output is written as fp16 in tile order: F16 tensor [n, rows padded to 32]
//    8  fused MLP: src[2] = second weight matrix; dst = W2 . act(W1 . x), the hidden block never leaves fast memory
//   16  with 4: the output tiles leave fast memory through the transfer engine (otherwise the vector threads copy them)
//   32  conversion only: f32 input -> fp16 tile order output (no weights used)
//   64  with 4, without 16: every output tile is written transposed, which is the layout the attention kernel reads
//       keys in (fa-look.h, variant 26); the column block must be a multiple of 64. With op_params[2] > op_params[1]
//       only the columns [op_params[1], op_params[2]) are transposed (whole column blocks; the k part of a merged
//       q, k, v projection) and bit 16 may be set: the other column blocks leave through the transfer engine
//  128  f32 output: the store adds the residual = the op's last source (src[2]; fused MLP: src[3]). With 4 and 16 (not
//       in the fused MLP) output and residual are fp16 in tile order: half the bytes, one more fp16 rounding per add
//  256  f32 input: RMS norm of every row inside the input conversion (epsilon = op_params[0], float bits), so the norm
//       before a projection needs no pass of its own; not with depth slabs (the conversion must see the whole row).
//       With 2 (not in the fused MLP): the same norm on an fp16 input in tile order
// 1024  (alone) hand-off with another engine (wm_handoff below)
//  512  a whole transformer layer as one op (wm_layer below): its params and sources are described there
// 2048  (alone) a 3 x 3 convolution (wm-conv.h)
// 4096, 8192  timing probes (g_wm_probe below)
// 16384  (alone) an attention with few keys, the projection of its result and the residual add as one stream (wm-stream.h)
// 32768  (alone) one linear layer with 8-bit products (wm-lin8.h)
// 65536  (alone) the feed-forward part with 4-bit weights (wm-mlp4.h)
// [3] = index among the sources of the extras a real model needs: LayerNorm, scales, biases, gates, q / k norm with the
//       rotary embedding, several output tensors (wm_ext_t in wm-real.h; 1 slab or more, fp16 tile order in and out)
// Other params as on the stock path: [6] 1 = squared ReLU on the output, 2 = GELU, 3 = SiLU on the output (2 and 3 with
// tile-order output only: the vector threads apply it to the output tiles in fast memory while the matrix unit runs
// the next chunk), [7] column block of the second matrix (fused
// MLP), [9] depth slabs (fused MLP: slabs of the hidden width), [10] row block, [11] column block.
// shortcut: F16 weights, 2-D, the caller gives the block sizes; anything else is refused, use the stock kernel.
#ifndef WM_LINEAR_H
#define WM_LINEAR_H

#include <stdatomic.h>

extern int g_hmx_hold;   // main.c
extern int g_op_direct;  // main.c

// Phase timers of the kernels below, cycles; main.c reports slots 0 - 6 in the profile's counter slots (16-cycle units):
// 0 input conversion, 1 matrix unit busy, 2 waits for transfers (weights), 3 waits for the matrix unit, 4 output store,
// 5 the rest of the main thread inside the kernels, 6 activation pass of the fused MLP; 7 = set when a kernel ran.
uint64_t        g_wm_ph[8];
static uint64_t wm_lap_t;
// Timing probes, layout bits 4096 and 8192 (the result is wrong on purpose): 1 the matrix unit runs no products, 2 no
// weight is fetched. (Not an op param of their own: 13 and 14 are the power-level knobs of main.c, 15 the repeat count.)
static int g_wm_probe;
#define WM_LAP(slot)                            \
    do {                                        \
        const uint64_t now_ = hex_get_cycles(); \
        g_wm_ph[slot] += now_ - wm_lap_t;       \
        wm_lap_t = now_;                        \
    } while (0)

#define WM_TILE HTP_MM_HMX_TILE_SIZE
#define WM_ELMS HTP_MM_HMX_TILE_N_ELMS

typedef struct {
    __fp16 *       c;
    const __fp16 * a;
    const __fp16 * b;
    const __fp16 * scales;
    const __fp16 * eye;
    uint32_t       n_row_tiles, n_col_tiles, n_dot_tiles;
    uint32_t       c_stride, a_stride;  // tiles from one row tile to the next, in c and in a
    bool           zero_init;
    const __fp16 * res;                 // tiles laid out as c that are added to the sums (the residual), or NULL; may be c
    dma_queue *    wq;                  // with wait: this thread's transfer queue (wm_pre_fn)
    uint32_t       wait;                // transfers to wait for on it before the products: the weights were fetched ahead
    atomic_uint *  ready;               // one flag per row tile of a: not to be read before it is 1; NULL = all there
    // wm-real.h; the sum is gate * (a b + bias) + res
    const __fp16 * bias;                // one weight tile per column tile: depths 2 s, 2 s + 1 = high and low part of the biases of row set s; or NULL
    const __fp16 * ones;                // the activation tile that picks the row set, one per row tile (ones_stride = 1) or one for all (0)
    uint32_t       ones_stride;
    const __fp16 * gate;                // a 256-byte output scale table per column tile, or NULL; then
    __fp16 *       tmp;                 // the gated sum is rounded to fp16 in one of these two tiles before the residual is added
    const __fp16 * const * rows;        // where each row tile of the input lies, instead of a and a_stride; or NULL
} wm_job_t;

// c (+)= a b for a block of row tiles and column tiles; as core_mma_chunk_fp16, with the row strides of c and a free
static void wm_job_fn(void * data) {
    const wm_job_t * job         = (const wm_job_t *) data;
    const uint32_t   n_row_tiles = job->n_row_tiles, n_col_tiles = job->n_col_tiles, n_dot_tiles = job->n_dot_tiles;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);
    for (uint32_t i = 0; i < job->wait; ++i) {
        dma_queue_pop(job->wq);
    }
    if (g_wm_probe & 1) {
        return;
    }
    const uint64_t t0 = hex_get_cycles();

    hmx_job_begin(job->scales);
    __fp16 * gated = NULL;  // output tile whose gated sum waits in tmp[(n - 1) % 2]: read one tile later, never right after its store
    uint32_t n     = 0;
#define WM_GATED()                                                                                    \
    do {                                                                                              \
        const __fp16 * e_ = job->eye, * t_ = job->tmp + (size_t) ((n - 1) % 2) * WM_ELMS;             \
        __asm__ __volatile__("" : "+r"(e_), "+r"(t_) : : "memory");                                   \
        Q6_activation_hf_mxmem_RR((unsigned int) t_, 2047);                                           \
        Q6_weight_hf_mxmem_RR((unsigned int) e_, 2047);                                               \
        __asm__ __volatile__("" : "+r"(e_));                                                          \
        Q6_activation_hf_mxmem_RR((unsigned int) (job->res + (gated - job->c)), 2047);                \
        Q6_weight_hf_mxmem_RR((unsigned int) e_, 2047);                                               \
        hmx_store_hf(gated);                                                                          \
    } while (0)
    for (uint32_t i = 0; i < n_row_tiles; ++i) {
        const __fp16 * row_base = job->rows ? job->rows[i] : job->a + (size_t) i * job->a_stride * WM_ELMS;
        __fp16 *       res_base = job->c + (size_t) i * job->c_stride * WM_ELMS;
        while (job->ready && !atomic_load(&job->ready[i])) {
            hex_pause();
        }
        for (uint32_t j = 0; j < n_col_tiles; ++j) {
            const __fp16 * col_tiles = job->b + (size_t) j * n_dot_tiles * WM_ELMS;
            const __fp16 * row_tiles = row_base;
            __fp16 *       acc       = res_base + (size_t) j * WM_ELMS;
            if (!job->zero_init) {
                // the same weight tile every pass: hidden from the compiler, which would lift the load out of the loop
                const __fp16 * e = job->eye;
                __asm__ __volatile__("" : "+r"(e));
                Q6_activation_hf_mxmem_RR((unsigned int) acc, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) e, 2047);
            }
            if (job->bias) {
                const __fp16 * e = job->ones + (size_t) i * job->ones_stride * WM_ELMS;
                __asm__ __volatile__("" : "+r"(e));
                Q6_activation_hf_mxmem_RR((unsigned int) e, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) (job->bias + (size_t) j * WM_ELMS), 2047);
            }
            if (job->res && !job->gate) {
                const __fp16 * e = job->eye;
                __asm__ __volatile__("" : "+r"(e));
                Q6_activation_hf_mxmem_RR((unsigned int) (job->res + (acc - job->c)), 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) e, 2047);
            }
            for (uint32_t k = 0, kb; k < n_dot_tiles; k += kb) {
                kb                   = hex_smin(n_dot_tiles - k, 32);
                const uint32_t range = 2048u * kb - 1;
                Q6_activation_hf_mxmem_RR_deep((unsigned int) row_tiles, range);
                Q6_weight_hf_mxmem_RR((unsigned int) col_tiles, range);
                row_tiles += kb * WM_ELMS;
                col_tiles += kb * WM_ELMS;
            }
            if (job->gate) {
                Q6_bias_mxmem2_A((void *) (job->gate + (size_t) j * 128));
                hmx_store_hf(job->tmp + (size_t) (n % 2) * WM_ELMS);
                Q6_bias_mxmem2_A((void *) job->scales);
                if (gated) {
                    WM_GATED();
                }
                gated = acc;
                ++n;
                continue;
            }
            hmx_store_hf(acc);
        }
    }
    if (gated) {
        WM_GATED();
    }
#undef WM_GATED
    g_wm_ph[1] += hex_get_cycles() - t0;
}

// Transfers of one thread's engine complete in the order they were queued, so waiting for one waits for all before it.
typedef struct {
    dma_queue * q;
    uint32_t    pushed, popped;
} wm_dma_t;

static inline uint32_t wm_push(wm_dma_t * d, void * dst, const void * src, size_t dst_stride, size_t src_stride, size_t row, size_t n_rows) {
    dma_queue_push(d->q, dma_make_ptr(dst, src), dst_stride, src_stride, row, n_rows);
    return d->pushed++;
}

// A transfer into fast memory that the transfers queued before it still read
static inline uint32_t wm_push_after(wm_dma_t * d, void * dst, const void * src, size_t dst_stride, size_t src_stride, size_t row, size_t n_rows) {
    dma_queue_push_2d_order(d->q, dma_make_ptr(dst, src), dst_stride, src_stride, row, n_rows, 1, 0);
    return d->pushed++;
}

static inline void wm_wait(wm_dma_t * d, uint32_t seq) {
    while ((int32_t) (d->popped - seq) <= 0) {
        dma_queue_pop(d->q);
        d->popped++;
    }
}

static inline void wm_drain(wm_dma_t * d) {
    if (d->pushed) {
        wm_wait(d, d->pushed - 1);
    }
}

// n_t0 tiles of every row of a tile-order matrix with row_tiles tiles per row: rows [r0, r0 + n_r), tiles from t0
static inline uint32_t wm_fetch(wm_dma_t * d, void * dst, const uint8_t * mat, uint32_t row_tiles, uint32_t r0, uint32_t n_r, uint32_t t0, uint32_t n_t0) {
    return wm_push(d, dst, mat + ((size_t) r0 * row_tiles + t0) * WM_TILE, (size_t) n_t0 * WM_TILE, (size_t) row_tiles * WM_TILE,
                   (size_t) n_t0 * WM_TILE, n_r);
}

// Weights beyond 4 GB (main.c: extended_src): address bits 32 - 39 of the op's weight tensor, 0 = an ordinary buffer;
// cut: a 4 GB line runs through it, so that a chunk can take more than one transfer
static uint32_t g_wm_w_hi, g_wm_w_cut;
#ifndef WM_EXT_BITS
#define WM_EXT_BITS 32  // a test build lowers it, so that the pieces below occur
#endif
// Rows of row bytes, stride bytes apart, from a 40-bit address, in pieces that do not cross a 4 GB line
static __attribute__((noinline)) uint32_t wm_fetch_ext(wm_dma_t * d, uint8_t * dst, uint64_t src, uint32_t stride, uint32_t row, uint32_t n_rows) {
    for (uint32_t r = 0, n; r < n_rows; r += n) {
        const uint64_t s    = src + (uint64_t) r * stride, left = (1ull << WM_EXT_BITS) - (s & ((1ull << WM_EXT_BITS) - 1));
        uint32_t       done = 0;
        n = 1;
        if (left >= row) {
            n = (uint32_t) hex_smin(n_rows - r, (left - row) / stride + 1);
        } else {
            done = (uint32_t) left;
            dma_queue_push_2d_order(d->q, dma_make_ptr(dst + (size_t) r * row, (const void *) (uint32_t) s), done, done, done, 1, 0, (uint32_t) (s >> 32));
            d->pushed++;
        }
        dma_queue_push_2d_order(d->q, dma_make_ptr(dst + (size_t) r * row + done, (const void *) (uint32_t) (s + done)), row, stride, row - done, n, 0, (uint32_t) ((s + done) >> 32));
        d->pushed++;
    }
    g_tb[0] += (uint64_t) row * n_rows;
    g_tb[2]++;
    return d->pushed - 1;
}

// A weight chunk. Timing probe 2: nothing is fetched, the returned number counts as done.
static inline uint32_t wm_fetch_w(wm_dma_t * d, void * dst, const uint8_t * mat, uint32_t row_tiles, uint32_t r0, uint32_t n_r, uint32_t t0, uint32_t n_t0) {
    if (g_wm_probe & 2) {
        return d->pushed - 1;
    }
    if (g_wm_w_hi) {
        return wm_fetch_ext(d, (uint8_t *) dst, ((uint64_t) g_wm_w_hi << 32 | (uint32_t) (uintptr_t) mat) + ((uint64_t) r0 * row_tiles + t0) * WM_TILE,
                            row_tiles * WM_TILE, n_t0 * WM_TILE, n_r);
    }
    return wm_fetch(d, dst, mat, row_tiles, r0, n_r, t0, n_t0);
}

// Weight chunks fetched ahead of a stage, by the matrix-unit thread's own transfer engine. A hardware thread has one
// engine and its transfers complete in the order they were queued: on the caller's engine a chunk queued early would
// hold up the transfers of the phase it is meant to overlap (an f32 input conversion, the attention). wm_pre_fn runs
// as a job of the matrix-unit queue and only queues the transfers; the matrix job that reads a chunk waits for it
// there (wm_job_t.wait), so the chunks must be used in the order they were queued.
// g_wm_pre_n: set by wm_layer for the stage that follows: the first chunks of that stage's first matrix are queued.
typedef struct {
    dma_queue * q;
    uint32_t    n;
    struct {
        void *          dst;
        const uint8_t * mat;
        uint32_t        row_tiles, r0, n_r, t0, n_t0;
    } c[3];
} wm_pre_req_t;
static uint32_t g_wm_pre_n;

static void wm_pre_fn(void * data) {
    const wm_pre_req_t * r = (const wm_pre_req_t *) data;
    wm_dma_t             d = { r->q, 0, 0 };
    for (uint32_t i = 0; i < r->n; ++i) {
        wm_fetch_w(&d, r->c[i].dst, r->c[i].mat, r->c[i].row_tiles, r->c[i].r0, r->c[i].n_r, r->c[i].t0, r->c[i].n_t0);
    }
}

// The matrix-unit thread's transfer queue (main.c makes it when the vector threads leave a slot), or NULL
static inline dma_queue * wm_pre_q(const struct htp_context * ctx) {
    return ctx->n_threads < HTP_MAX_NTHREADS ? ctx->dma[HTP_MAX_NTHREADS - 1] : NULL;
}

static void wm_pre_flush_fn(void * data) {
    dma_queue_flush((dma_queue *) data);
}

// Vector-thread pass over tiles: n_runs runs of run_vec vectors, src_step / dst_step vectors from one run to the next.
// mode 1: squared ReLU on the way, with the rounding of the stock path (product in qf32, one rounding to fp16).
// mode 2: every pair of tiles is written transposed (rows = keys, columns = features become the weight layout).
// mode 3 / 4: GELU (tanh form, as ggml computes it on the CPU) / SiLU on the way, in fp16 multiplies and adds only:
// act(x) = max(x, 0) + e(|x|), e a polynomial on [0, U] and constant beyond (wm_act; fitted and checked by
// research_dev/wm/gelu_fit.py: GELU 1.1e-7, SiLU 3.6e-7 of the signal energy, fp16 rounding alone is 4.2e-8).
typedef struct {
    const HVX_Vector *        src;
    HVX_Vector *              dst;
    size_t                    n_runs, run_vec, src_step, dst_step;
    int                       mode;
    struct htp_thread_trace * traces;
} wm_vec_job_t;

// Two neighbouring tiles (32 rows x 64 columns) to the weight layout: the rows are taken apart (vector j of a tile holds
// rows 2j and 2j+1), then a pair of fp16 is one 32-bit word and the layout is a 32 x 32 word transpose, five rounds of
// word shuffles (as fa_k_transpose_tiles in the attention kernel).
static inline void wm_transpose_pair(HVX_Vector * o, const HVX_Vector * s) {  // o may be s
    // Six rounds, each pairs vectors j and j + 16 and writes 2 j and 2 j + 1: three rounds on 8 vectors 4 apart stay in registers
    HVX_Vector a[32] __attribute__((aligned(128)));
#define WM_ROUND(op, n, y, x)                                    \
    _Pragma("clang loop unroll(full)") for (int m = 0; m < 4; ++m) { \
        const HVX_VectorPair p_ = op(x[m + 4], x[m], n);         \
        y[2 * m] = Q6_V_lo_W(p_), y[2 * m + 1] = Q6_V_hi_W(p_);  \
    }
#define WM_ROUNDS3(out, in, op, n)                               \
    for (int i = 0; i < 4; ++i) {                                \
        HVX_Vector x[8], y[8];                                   \
        _Pragma("clang loop unroll(full)") for (int m = 0; m < 8; ++m) { \
            x[m] = (in)[i + 4 * m];                              \
        }                                                        \
        WM_ROUND(op, n, y, x);                                   \
        WM_ROUND(Q6_W_vshuff_VVR, -4, x, y);                     \
        WM_ROUND(Q6_W_vshuff_VVR, -4, y, x);                     \
        _Pragma("clang loop unroll(full)") for (int m = 0; m < 8; ++m) { \
            (out)[8 * i + m] = y[m];                             \
        }                                                        \
    }
    WM_ROUNDS3(a, s, Q6_W_vdeal_VVR, -2);
    WM_ROUNDS3(o, a, Q6_W_vshuff_VVR, -4);
#undef WM_ROUND
#undef WM_ROUNDS3
}

#define WM_MAX_OUT 64  // output buffers of one row block
#include "wm-real.h"

typedef struct {
    uint16_t u, scale;  // fp16 bits of U and 2 / U
    uint16_t c[11];     // fp16 bits of the coefficients of t^0 .. t^deg, t = min(|x|, U) * 2 / U - 1 (GELU deg 8, SiLU deg 10)
} wm_act_t;
static const wm_act_t wm_act[2] = {
    { 0x4400, 0x3800, { 0xa9cf, 0x3189, 0xb2f7, 0xa492, 0x34dd, 0xb394, 0xa5b7, 0x2d3a, 0xa4c4 } },                    // GELU, U 4
    { 0x4900, 0x3266, { 0xa84a, 0x3049, 0xb3c0, 0x3347, 0xb039, 0x2d85, 0x3425, 0xba23, 0x3645, 0x351b, 0xb3cc } },  // SiLU, U 10
};

// One vector of mode 3 / 4. qf16 steps (deg is a constant at both call sites, so no loop is left): the IEEE fp16
// multiply and add are several times slower on the vector unit (up + GELU 5.56 ms with them).
// t stays in qf16 and is never rounded to fp16: that is what the compiler made of the first version, which converted
// t to fp16 in the source (it drops such a conversion when a qf16 step follows). Written out, so that the result does
// not depend on what the compiler folds; the four-vector version below gives the same bits.
static inline HVX_Vector wm_act_vec(HVX_Vector x, const HVX_Vector * cv, const int deg, HVX_Vector mag, HVX_Vector cu, HVX_Vector cs) {
    const HVX_Vector u   = Q6_Vhf_vmin_VhfVhf(Q6_V_vand_VV(x, mag), cu);
    const HVX_Vector t   = Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(u, cs), Q6_Vh_vsplat_R(0x3c00));
    HVX_Vector       acc = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(t, cv[deg]), cv[deg - 1]);
    for (int k = deg - 2; k >= 0; --k) {
        acc = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(t, acc), cv[k]);
    }
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(acc, Q6_Vhf_vmax_VhfVhf(x, Q6_V_vzero())));
}

// Four vectors of mode 3 / 4: the steps of wm_act_vec for each, written side by side. One Horner chain alone waits for
// every multiply and add (100 - 130 cycles per vector); four chains share those waits. o may be s.
static inline void wm_act_vec4(HVX_Vector * o, const HVX_Vector * s, const HVX_Vector * cv, const int deg, HVX_Vector mag, HVX_Vector cu, HVX_Vector cs) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), zero = Q6_V_vzero();
    HVX_Vector       x[4], t[4], acc[4];
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        x[j]               = s[j];
        const HVX_Vector u = Q6_Vhf_vmin_VhfVhf(Q6_V_vand_VV(x[j], mag), cu);
        t[j]               = Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(u, cs), one);
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        acc[j] = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(t[j], cv[deg]), cv[deg - 1]);
    }
    for (int k = deg - 2; k >= 0; --k) {
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            acc[j] = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(t[j], acc[j]), cv[k]);
        }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        o[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(acc[j], Q6_Vhf_vmax_VhfVhf(x[j], zero)));
    }
}

static void wm_vec_fn(unsigned int n, unsigned int i, void * data) {
    const wm_vec_job_t *      a    = (const wm_vec_job_t *) data;
    struct htp_thread_trace * tr   = a->traces ? &a->traces[i] : NULL;
    const HVX_Vector          zero = Q6_V_vzero();
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, i);
    for (size_t r = i; r < a->n_runs; r += n) {
        const HVX_Vector * s = a->src + r * a->src_step;
        HVX_Vector *       o = a->dst + r * a->dst_step;
        if (a->mode == 2) {
            for (size_t v = 0; v + 32 <= a->run_vec; v += 32) {
                wm_transpose_pair(o + v, s + v);
            }
        } else if (a->mode == 1) {
            for (size_t v = 0; v < a->run_vec; ++v) {
                const HVX_Vector x = Q6_Vhf_vmax_VhfVhf(s[v], zero);
                o[v]               = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(x, x));
            }
        } else if (a->mode >= 3) {
            const wm_act_t * c   = &wm_act[a->mode - 3];
            const HVX_Vector mag = Q6_Vh_vsplat_R(0x7fff), cu = Q6_Vh_vsplat_R(c->u), cs = Q6_Vh_vsplat_R(c->scale);
            HVX_Vector       cv[11];
            for (int k = 0; k < 11; ++k) {
                cv[k] = Q6_Vh_vsplat_R(c->c[k]);
            }
            size_t v = 0;
            if (a->mode == 3) {
                for (; v + 4 <= a->run_vec; v += 4) {
                    wm_act_vec4(o + v, s + v, cv, 8, mag, cu, cs);
                }
                for (; v < a->run_vec; ++v) {
                    o[v] = wm_act_vec(s[v], cv, 8, mag, cu, cs);
                }
            } else {
                for (; v + 4 <= a->run_vec; v += 4) {
                    wm_act_vec4(o + v, s + v, cv, 10, mag, cu, cs);
                }
                for (; v < a->run_vec; ++v) {
                    o[v] = wm_act_vec(s[v], cv, 10, mag, cu, cs);
                }
            }
        } else {
            for (size_t v = 0; v < a->run_vec; ++v) {
                o[v] = s[v];
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, i);
}

static void wm_vec_pass(struct htp_context * ctx, const void * src, void * dst, size_t n_runs, size_t run_vec, size_t src_step, size_t dst_step,
                        int mode, int n_threads) {
    wm_vec_job_t job = { (const HVX_Vector *) src, (HVX_Vector *) dst, n_runs, run_vec, src_step, dst_step, mode, ctx->trace };
    if (n_runs < 2 || n_threads < 2) {
        wm_vec_fn(1, 0, &job);
    } else {
        worker_pool_run_func(ctx->worker_pool, wm_vec_fn, &job, hex_smin((int) n_runs, n_threads));
    }
}

typedef struct {
    struct htp_context * ctx;
    wm_dma_t *           d;
    const struct htp_tensor * dst;
    bool     out_t, out_dma;
    uint32_t tr0, tr1;   // columns [tr0, tr1) are written with every pair of tiles transposed (layout bit 64)
    int      act;        // wm_vec_fn mode applied to every output tile: 0 none, 1 squared ReLU, 3 GELU, 4 SiLU
    uint32_t n_tiles;    // column tiles of the whole output
    int      n_threads;
    bool     tr_dma;     // transposed in fast memory and sent by the transfer engine (else written through the cache)
    float *  ores;       // f32 output with a residual: fast-memory rows of wm_ores_fn, per thread 2 x WM_OR rows of a chunk
} wm_out_t;

// f32 output rows with the residual added (layout bit 128), through the transfer engine. Per thread, in steps of WM_OR
// rows: the residual rows are fetched into fast memory, the fp16 tile values are widened and added to them there (the
// arithmetic of the store through the cache, wm_out_sf), and the rows leave through the engine. A store through the
// cache reads every line before it writes it: three bus streams for one output stream (Matrix-Game o: 0.85 ms for
// 16 MB out + 16 MB residual, at the bus limit). Here it is two.
#define WM_OR 8
typedef struct {
    const wm_out_t * o;
    const __fp16 *   tiles;  // the chunk in fast memory, [row tile][column tile]
    uint8_t *        dst;    // the chunk's first output row at its first column
    uint32_t         n_rows, cols;
} wm_ores_job_t;

static void wm_ores_fn(unsigned int n, unsigned int i, void * data) {
    const wm_ores_job_t * a = (const wm_ores_job_t *) data;
    const wm_out_t *      o = a->o;
    wm_dma_t              own = { o->ctx->dma[i], 0, 0 };
    wm_dma_t *            d   = i == 0 ? o->d : &own;  // thread 0 is the caller: its engine has the caller's transfers in flight
    const uint32_t        steps = hmx_ceil_div(a->n_rows, WM_OR), s0 = steps * i / n, s1 = steps * (i + 1) / n;
    const size_t          stride = o->dst->nb[1], row = (size_t) a->cols * sizeof(float), tile_row = (size_t) (a->cols / 32) * WM_ELMS;
    float * const         buf = o->ores + (size_t) i * 2 * WM_OR * a->cols;
    const HVX_Vector      one = hvx_vec_splat_f16(1.0);
#define WM_OR_ROWS(s)  hex_smin(a->n_rows - (s) * WM_OR, WM_OR)
#define WM_OR_BUF(s)   (buf + (size_t) (((s) - s0) % 2) * WM_OR * a->cols)
#define WM_OR_FETCH(s) wm_push(d, WM_OR_BUF(s), a->dst + (size_t) (s) * WM_OR * stride + g_mm_res, row, stride, row, WM_OR_ROWS(s))
    uint32_t seq = s0 < s1 ? WM_OR_FETCH(s0) : 0;
    for (uint32_t s = s0; s < s1; ++s) {
        float * const  b  = WM_OR_BUF(s);
        const uint32_t nr = WM_OR_ROWS(s);
        wm_wait(d, seq);
        if (s + 1 < s1) {
            seq = WM_OR_FETCH(s + 1);  // into the other buffer: its rows of step s - 1 were queued to leave before this
        }
        for (uint32_t rr = 0; rr < nr; rr += 2) {
            const uint32_t     r  = s * WM_OR + rr;
            const HVX_Vector * t  = (const HVX_Vector *) (a->tiles + (r / 32) * tile_row) + (r % 32) / 2;
            HVX_Vector *       o0 = (HVX_Vector *) (b + (size_t) rr * a->cols), * o1 = (HVX_Vector *) (b + (size_t) (rr + 1) * a->cols);
            for (uint32_t c = 0; c < a->cols / 32; ++c) {
                const HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(t[c * 16], one);
                o0[c]                   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(vp), o0[c]));
                if (rr + 1 < nr) {
                    o1[c] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(vp), o1[c]));
                }
            }
        }
        wm_push(d, a->dst + (size_t) s * WM_OR * stride, b, stride, row, row, nr);
    }
#undef WM_OR_ROWS
#undef WM_OR_BUF
#undef WM_OR_FETCH
    if (i) {
        wm_drain(&own);  // thread 0's rows: the caller drains its engine before the op returns
    }
}

// fp16 output in tile order with an fp16 residual (layout bits 128 + 4 + 16): each thread fetches the residual one row
// tile ahead, adds it to the chunk's tiles in place and sends them out.
static void wm_tres_fn(unsigned int n, unsigned int i, void * data) {
    const wm_ores_job_t * a = (const wm_ores_job_t *) data;
    const wm_out_t *      o = a->o;
    wm_dma_t              own = { o->ctx->dma[i], 0, 0 };
    wm_dma_t *            d   = i == 0 ? o->d : &own;
    const uint32_t        n_rt = hmx_ceil_div(a->n_rows, 32), s0 = n_rt * i / n, s1 = n_rt * (i + 1) / n;
    const size_t          row = (size_t) (a->cols / 32) * WM_TILE, stride = (size_t) o->n_tiles * WM_TILE, nv = row / sizeof(HVX_Vector);
    uint8_t * const       buf = (uint8_t *) o->ores + (size_t) i * 2 * row;
#define WM_TR_BUF(s)   (buf + (size_t) (((s) - s0) % 2) * row)
#define WM_TR_FETCH(s) wm_push(d, WM_TR_BUF(s), a->dst + (size_t) (s) * stride + g_mm_res, row, row, row, 1)
    uint32_t seq = s0 < s1 ? WM_TR_FETCH(s0) : 0;
    for (uint32_t s = s0; s < s1; ++s) {
        HVX_Vector *       t = (HVX_Vector *) ((uint8_t *) (uintptr_t) a->tiles + (size_t) s * row);
        const HVX_Vector * b = (const HVX_Vector *) WM_TR_BUF(s);
        wm_wait(d, seq);
        if (s + 1 < s1) {
            seq = WM_TR_FETCH(s + 1);
        }
        for (size_t v = 0; v < nv; ++v) {
            t[v] = Q6_Vhf_vadd_VhfVhf(t[v], b[v]);
        }
        wm_push(d, a->dst + (size_t) s * stride, t, row, row, row, 1);
    }
#undef WM_TR_BUF
#undef WM_TR_FETCH
    if (i) {
        wm_drain(&own);  // thread 0's rows: as with the other output tiles that leave through the caller's engine
    }
}

// One column chunk of a row block leaves fast memory: rows [mr, mr + n_rows), columns [c0, c0 + cols)
static void wm_store(const wm_out_t * o, __fp16 * tiles, uint32_t mr, uint32_t n_rows, uint32_t c0, uint32_t cols) {
    const uint32_t n_rt = hmx_ceil_div(n_rows, 32), n_ct = cols / 32;
    // from 256 rows: with 128 rows (2 steps per thread) the waits for the engine cost more than the cache store (+57 us
    // per Waypoint layer), with 256 the engine wins (-39 us for two passes), with 2,640 it is 1.3x
    if (!o->out_t && o->ores && g_mm_res && g_mm_act != 1 && cols % 32 == 0 && n_rows >= 32 * WM_OR) {
        wm_ores_job_t job = { o, tiles, (uint8_t *) o->dst->data + (size_t) mr * o->dst->nb[1] + (size_t) c0 * sizeof(float), n_rows, cols };
        const int     n   = hex_smin(o->n_threads, (int) hmx_ceil_div(n_rows, WM_OR));
        if (n < 2) {
            wm_ores_fn(1, 0, &job);
        } else {
            worker_pool_run_func(o->ctx->worker_pool, wm_ores_fn, &job, n);
        }
        return;
    }
    if (!o->out_t) {
        // stock store to f32 rows; the squared ReLU follows g_mm_act inside it
        transfer_output_chunk_threaded(o->ctx, (float *) o->dst->data + ((size_t) mr * (o->dst->nb[1] / sizeof(float)) + c0), tiles, n_rows, cols,
                                       o->dst->nb[1] / sizeof(float), (int) o->dst->ne[0] - (int) c0, o->n_threads);
        return;
    }
    uint8_t * dst = (uint8_t *) o->dst->data + ((size_t) (mr / 32) * o->n_tiles + c0 / 32) * WM_TILE;
    const bool tr = c0 >= o->tr0 && c0 < o->tr1;
    if (o->ores) {
        wm_ores_job_t job = { o, tiles, dst, n_rows, cols };
        const int     n   = hex_smin(o->n_threads, (int) n_rt);
        if (n < 2) {
            wm_tres_fn(1, 0, &job);
        } else {
            worker_pool_run_func(o->ctx->worker_pool, wm_tres_fn, &job, n);
        }
        return;
    }
    if (!o->out_dma || (tr && !o->tr_dma)) {
        wm_vec_pass(o->ctx, tiles, dst, n_rt, (size_t) n_ct * 16, (size_t) n_ct * 16, (size_t) o->n_tiles * 16, tr ? 2 : o->act, o->n_threads);
        g_tb[1] += (uint64_t) n_rt * n_ct * WM_TILE;
        return;
    }
    if (o->act || tr) {
        wm_vec_pass(o->ctx, tiles, tiles, n_rt, (size_t) n_ct * 16, (size_t) n_ct * 16, (size_t) n_ct * 16, tr ? 2 : o->act, o->n_threads);
    }
    wm_push(o->d, dst, tiles, (size_t) o->n_tiles * WM_TILE, (size_t) n_ct * WM_TILE, (size_t) n_ct * WM_TILE, n_rt);
}

static void wm_eye(__fp16 * eye) {
    // identity as a weight tile: vector d / 2 holds depths d, d + 1 of the 32 columns (4 bytes per column)
    memset(eye, 0, WM_TILE);
    for (int d = 0; d < 32; d++) {
        ((uint16_t *) eye)[(d / 2) * 64 + 2 * d + (d & 1)] = 0x3c00;
    }
}

static bool wm_tensor_ok(const struct htp_tensor * t, bool tiles, uint32_t cols) {
    return t && t->data && t->data % 128 == 0 && t->ne[0] == cols && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->type == (tiles ? HTP_TYPE_F16 : HTP_TYPE_F32) && (!tiles || t->ne[1] % 32 == 0);
}

#define WM_FAIL(...)              \
    do {                          \
        FARF(ERROR, __VA_ARGS__); \
        return -1;                \
    } while (0)

// Layout bit 128 (width a multiple of 32): the output store adds the residual, the op's last source (type and
// shape of dst), so the add after a projection needs no pass of its own. An offset of 0 means none, except in the matrix unit (in_place). Sets g_mm_res; the op clears it when done.
static int wm_res_on(const struct htp_tensor * res, const struct htp_tensor * dst, bool out_t, bool in_place) {
    if (!res || res->type != (out_t ? HTP_TYPE_F16 : HTP_TYPE_F32) || !res->data || (res->data == dst->data && !in_place) || res->data % 128 || dst->data % 128 || dst->ne[0] % 32 ||
        res->ne[0] != dst->ne[0] || res->ne[1] != dst->ne[1] || res->nb[1] != dst->nb[1]) {
        return -1;
    }
    g_mm_res = (ptrdiff_t) res->data - (ptrdiff_t) dst->data;
    return 0;
}

// Layout bit 256: epsilon of the RMS norm the input conversion applies (0 = none)
static float wm_norm_eps(const struct htp_ops_context * octx) {
    float eps = 0;
    if (octx->op_params[8] & 256) {
        memcpy(&eps, &octx->op_params[0], sizeof(eps));
    }
    return eps;
}

// Threads of the f32 input conversion: as many as have room in the fast memory left after p for their
// HTP_MM_DMA_ACT_MULTIPLIER rows of k f32 values (it is the last thing allocated). 4 -> 8 threads: 394 -> 247 - 290 us
// for 2,640 rows of 1,536.
static int wm_act_threads(const struct htp_context * ctx, const uint8_t * p, int n_threads, size_t k) {
    const size_t used = (size_t) (p - (const uint8_t *) ctx->vtcm_base) + WM_TILE, per = HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float);
    const int    fit  = ctx->vtcm_size > used ? (int) ((ctx->vtcm_size - used) / per) : 0;
    return fit < 1 ? 1 : hex_smin(n_threads, fit);
}

// Rows [r0, r1) of a row block's f32 input to fp16 tiles, with the arithmetic of the stock conversion
// (transfer_activation_chunk_fp32_to_fp16_dma_pipelined), but starting at any even row: the next block is converted in
// small pieces while the matrix unit works on this one. Thread 0, the caller, leaves its share to the others: its
// engine has the caller's weight chunks in flight.
typedef struct {
    struct htp_context * ctx;
    __fp16 *             dst;     // the block's tiles in fast memory
    const uint8_t *      src;     // its first f32 row
    size_t               stride;  // bytes from row to row
    uint32_t             r0, r1, n_rows, k;  // even r0, r1; rows from n_rows on are zeros
    float *              a32;     // per thread HTP_MM_DMA_ACT_MULTIPLIER rows of k; NULL = fp16 input in tile order (wm_tnorm_fn)
    float                norm_eps;
    atomic_uint *        ready;   // wm_tnorm_fn: set to 1 per finished row tile of the block, or NULL
    const wm_ext_t *     ext;     // wm_tnorm_fn: LayerNorm and scales instead of the RMS norm, or NULL
} wm_conv_job_t;

static void wm_conv_fn(unsigned int n, unsigned int i, void * data) {
    const wm_conv_job_t * a = (const wm_conv_job_t *) data;
    if (n > 1 && i == 0) {
        return;
    }
    const uint32_t nw = n > 1 ? n - 1 : 1, row = a->k * sizeof(float), step = 2 * nw;
    dma_queue *    q  = a->ctx->dma[i];
    float * const  buf = a->a32 + (size_t) i * HTP_MM_DMA_ACT_MULTIPLIER * a->k;
#define WM_CV_BUF(r)   (buf + (size_t) (((r) - a->r0) / step % 2) * 2 * a->k)
#define WM_CV_FETCH(r) dma_queue_push(q, dma_make_ptr(WM_CV_BUF(r), a->src + (size_t) (r) * a->stride), row, a->stride, row, hex_smin(a->n_rows - (r), 2))
    uint32_t r = a->r0 + (n > 1 ? 2 * (i - 1) : 0);
    if (r < a->r1 && r < a->n_rows) {
        WM_CV_FETCH(r);
    }
    for (; r < a->r1; r += step) {
        float * const b = WM_CV_BUF(r);
        if (r < a->n_rows) {
            dma_queue_pop(q);
        }
        if (r + step < a->r1 && r + step < a->n_rows) {
            WM_CV_FETCH(r + step);
        }
        HVX_Vector *       t  = (HVX_Vector *) (a->dst + (size_t) (r / 32) * a->k * 32) + (r % 32) / 2;
        const HVX_Vector * v0 = (const HVX_Vector *) b, * v1 = (const HVX_Vector *) (b + a->k);
        const bool         ok0 = r < a->n_rows, ok1 = r + 1 < a->n_rows;
        if (a->norm_eps > 0 && ok0) {
            mm_rms_norm_row2(b, b + a->k, a->k, a->norm_eps);  // an odd last row: its partner in the buffer is not used
        }
        for (uint32_t c = 0; c < a->k / 32; ++c) {
            t[c * 16] = hvx_vec_f32_to_f16_shuff(ok0 ? v0[c] : Q6_V_vzero(), ok1 ? v1[c] : Q6_V_vzero());
        }
    }
#undef WM_CV_BUF
#undef WM_CV_FETCH
}

// RMS norm of the rows of one row tile in place (fp16, tile order): the steps of mm_rms_norm_row2, a row pair per vector
static __attribute__((noinline)) void wm_norm_tiles(HVX_Vector * t, uint32_t k, float eps) {
    const uint32_t   nc  = k / 32;
    const HVX_Vector one = hvx_vec_splat_f16(1.0), inv = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) k)), e = hvx_vec_splat_f32(eps);
    for (uint32_t j = 0; j < 16; ++j) {
        HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
        for (uint32_t c = 0; c < nc; ++c) {
            const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(t[c * 16 + j], t[c * 16 + j]);
            s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_V_lo_W(q));
            s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_V_hi_W(q));
        }
        s0 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(s0)), inv);
        s1 = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(s1)), inv);
        const HVX_Vector k0 = Q6_Vqf32_vadd_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, e))), Q6_V_vzero());
        const HVX_Vector k1 = Q6_Vqf32_vadd_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, e))), Q6_V_vzero());
        for (uint32_t c = 0; c < nc; ++c) {
            const HVX_VectorPair q = Q6_Wqf32_vmpy_VhfVhf(t[c * 16 + j], one);
            t[c * 16 + j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q), k1), Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q), k0)));
        }
    }
}

// wm_conv_fn for an fp16 input in tile order: row tiles go straight to their place and are normalised there. r0, r1 are
// multiples of 32, stride = bytes from row tile to row tile.
static void wm_tnorm_fn(unsigned int n, unsigned int i, void * data) {
    const wm_conv_job_t * a = (const wm_conv_job_t *) data;
    if (n > 1 && i == 0) {
        return;
    }
    const uint32_t nw = n > 1 ? n - 1 : 1, r1 = hex_smin(a->r1, hex_align_up(a->n_rows, 32)) / 32;
    const size_t   row = (size_t) (a->k / 32) * WM_TILE;
    dma_queue *    q  = a->ctx->dma[i];
#define WM_TN_FETCH(r) dma_queue_push(q, dma_make_ptr((uint8_t *) a->dst + (size_t) (r) * row, a->src + (size_t) (r) * a->stride), row, row, row, 1)
    uint32_t r = a->r0 / 32 + (n > 1 ? i - 1 : 0);
    if (r < r1) {
        WM_TN_FETCH(r);
    }
    for (; r < r1; r += nw) {
        dma_queue_pop(q);
        if (r + nw < r1) {
            WM_TN_FETCH(r + nw);
        }
        if (a->ext) {
            wm_ln_tiles((HVX_Vector *) ((uint8_t *) a->dst + (size_t) r * row), a->k, a->norm_eps, WM_EXT(a->ext, off_s));
        } else {
            wm_norm_tiles((HVX_Vector *) ((uint8_t *) a->dst + (size_t) r * row), a->k, a->norm_eps);
        }
        if (a->ready) {
            atomic_store(&a->ready[r], 1);
        }
    }
#undef WM_TN_FETCH
}

// The share of the next block that belongs to column chunk i of cnt, in pieces that give every thread some rows (a pool
// call costs a few us); returns the end of the rows handed out so far. The workers are started, not waited for: with
// *open set, *j stays valid until worker_pool_finish. Not inlined: it would cost the chunk loop its registers.
static __attribute__((noinline)) uint32_t wm_conv_piece(wm_conv_job_t * j, uint32_t i, uint32_t cnt, int n_threads, bool * open) {
    const uint32_t all = hex_align_up(j->n_rows, 32);
    j->r1 = i + 1 < cnt ? hex_align_up(all * (i + 1) / cnt, j->a32 ? 2 : 32) : all;
    if (j->r1 - j->r0 < 8 * (uint32_t) (n_threads - 1) && (i + 1 < cnt || j->r1 == j->r0)) {
        return j->r0;
    }
    worker_pool_start(j->ctx->worker_pool, j->a32 ? wm_conv_fn : wm_tnorm_fn, j, n_threads);
    *open = true;
    return j->r1;
}

// ---- one linear layer ----
#define WM_MAX_RT  128 // row tiles of a block whose rows are handed over one by one
static atomic_uint wm_ready[2][WM_MAX_RT];  // by the parity of the row block
static int wm_linear(struct htp_ops_context * octx) {
    extern int g_mm_mc, g_mm_nc, g_mm_ks;
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const dst = octx->dst;
    const int  lay     = octx->op_params[8];
    const bool convert = lay & 32;
    const bool in_t    = lay & 2, out_t = (lay & 4) || convert, out_dma = lay & 16;
    // an address of exactly 4 GB has 32 low zero bits and is no null pointer
    if (!convert && (!(lay & 1) || !w || w->type != HTP_TYPE_F16 || !(w->data | w->flags >> 24) || w->data % 128)) {
        WM_FAIL("wm-linear: weights must be F16 in tile order");
    }
    const uint32_t k = convert ? x->ne[0] : w->ne[0], n = convert ? x->ne[0] : w->ne[1];
    const bool tr = lay & 64;
    const bool tr_part = tr && octx->op_params[2] > octx->op_params[1];  // only a column range is transposed
    const uint32_t tr0 = tr_part ? (uint32_t) octx->op_params[1] : 0, tr1 = tr_part ? (uint32_t) octx->op_params[2] : (tr ? n : 0);
    if (!wm_tensor_ok(x, in_t, k) || !wm_tensor_ok(dst, out_t, octx->op_params[3] ? dst->ne[0] : n) || k % 32 || n % 32 || (convert && in_t) ||
        (tr && (!out_t || (out_dma && !tr_part) || convert || g_mm_act != 0 || g_mm_nc % 64 || tr0 % g_mm_nc || tr1 % g_mm_nc || tr1 > n)) || (g_mm_act >= 2 && (!out_t || convert)) || g_mm_act > 3) {
        WM_FAIL("wm-linear: tensor shapes or types do not fit layout %d", lay);
    }
    const wm_ext_t * const ext = octx->op_params[3] ? (const wm_ext_t *) octx->src[octx->op_params[3]]->data : NULL;
    const uint32_t m  = in_t && !out_t ? dst->ne[1] : x->ne[1];  // rows to compute (tile-order tensors are padded to 32)
    const uint32_t mc = (uint32_t) g_mm_mc, nc = convert ? n : (uint32_t) g_mm_nc, ks = g_mm_ks > 1 ? (uint32_t) g_mm_ks : 1;
    const float norm_eps = wm_norm_eps(octx);
    const bool norm_t = in_t && (lay & 256), res_t = out_t && (lay & 128);  // fp16 residual stream in tile order
    if ((lay & 256) && (convert || ks > 1 || !(norm_eps > 0))) {
        WM_FAIL("wm-linear: the fused norm needs one depth slab and an epsilon");
    }
    if (res_t && (!out_dma || tr || convert || g_mm_act)) {
        WM_FAIL("wm-linear: an fp16 residual needs layout bit 16, no transposed columns and no activation");
    }
    if (!mc || !nc || mc % 32 || nc % 32 || nc > n || k % (32 * ks) || (in_t && x->ne[1] < hex_align_up(m, 32)) || (convert && (m & 1)) ||
        (out_t && dst->ne[1] < hex_align_up(m, 32)) || (!out_t && dst->ne[1] != m)) {
        WM_FAIL("wm-linear: bad block sizes mc %u nc %u slabs %u for m %u k %u n %u", mc, nc, ks, m, k, n);
    }
    if (ext && (!in_t || !out_dma || tr || (!ext->n_parts && dst->ne[0] != n) || (ext->off_gate && !res_t))) {
        WM_FAIL("wm-linear: extras need fp16 tile order in and out through the transfer engine");
    }
    const int      n_threads = (int) octx->n_threads;
    const uint32_t ksz = k / ks, ks_tiles = ksz / 32, k_tiles = k / 32, n_tiles = n / 32;
    const uint32_t x_rt  = in_t ? x->nb[1] / (32 * sizeof(__fp16)) : k_tiles;  // tiles from one row tile of x to the next (a view may be wider)
    const uint32_t cnt   = hmx_ceil_div(n, nc);
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }

    const size_t w_size = (size_t) nc * ksz * sizeof(__fp16), a_size = (size_t) mc * ksz * sizeof(__fp16);
    const size_t o_size = (size_t) mc * nc * sizeof(__fp16);
    // Weights that fit whole beside the row buffers are read once and stay (w_all bytes for all chunks), the rows stream.
    // Else every row block reads all weights again: three times 4.7 MB in Matrix-Game's o, which made the bus the limit.
    const size_t   w_all  = (size_t) k * n * sizeof(__fp16);
    const uint32_t unit   = wm_ext_unit(ext, nc);  // chunks whose outputs stay until the pass over whole rows
    const size_t   x_size = wm_ext_size(ext, mc, nc, n), t_size = 3 * WM_TILE + x_size;
    const bool     w_keep = in_t && ks == 1 && m > mc && !g_wm_pre_n &&
                        w_all + 2 * a_size + hex_smax(4, unit + 2) * o_size + t_size + (res_t ? 0 : ((lay & 128) ? (size_t) n_threads * 2 * WM_OR * nc * sizeof(float) : 0)) <= ctx->vtcm_size;
    const size_t   w_vtcm = w_keep ? w_all : 2 * w_size;
    // An fp16 residual is added inside the matrix unit when there is room: one rounding instead of two, and no vector
    // pass between the products and the store. One slab: its tiles are fetched into the output buffer before the job.
    // Slabs: into n_res buffers of their own for the last slab (into the first one's sums it would round at every slab).
    const size_t   fixed  = w_vtcm + t_size + (ks > 1 ? 2 * a_size + cnt * o_size : a_size + 4 * o_size);
    const uint32_t n_res  = ks > 1 && fixed < ctx->vtcm_size ? hex_smin(hex_smin(cnt, ks - 1), (ctx->vtcm_size - fixed) / o_size) : 0;
    const bool     res_mx = res_t && in_t && !norm_t && !g_wm_pre_n && (ks > 1 ? n_res >= 2 : fixed <= ctx->vtcm_size);
    // whole-row passes: the matrix unit goes on while the vector threads are at a unit, as far as there is room for more buffers
    const size_t   u_fix  = w_vtcm + t_size + 2 * a_size;
    const uint32_t u_out  = hex_smax(unit + 2, hex_smin(2 * unit + 4, u_fix < ctx->vtcm_size ? (ctx->vtcm_size - u_fix) / o_size : 0));
    const uint32_t n_out  = ks > 1 ? cnt : unit ? u_out : (out_t && out_dma ? (res_mx ? 4 : 3) : 2);  // slabs: every chunk's sums stay; else a rotating few
    // f32 input, several row blocks: when a second input buffer fits, the next block is converted during this one
    // residual rows in fast memory, per thread: 2 x WM_OR f32 rows or 2 fp16 row tiles of a chunk
    const size_t ores_size = !(lay & 128) || res_mx ? 0 : (size_t) n_threads * 2 * nc * (res_t ? 32 * sizeof(__fp16) : WM_OR * sizeof(float));
    const bool   conv2  = (!in_t || norm_t) && !convert && ks == 1 && m > mc && n_threads > 1 &&
                       w_vtcm + 2 * a_size + n_out * o_size + t_size + ores_size +
                               (in_t ? 0 : (size_t) n_threads * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float)) <= ctx->vtcm_size;
    // tile-order input: the next slab, or the next row block when a second buffer fits, is fetched ahead
    const bool     ahead = in_t && !norm_t && (ks > 1 || (m > mc && w_vtcm + 2 * a_size + n_out * o_size + t_size + ores_size <= ctx->vtcm_size));
    const uint32_t n_act = ahead || conv2 ? 2 : 1;
    uint8_t *    p      = (uint8_t *) ctx->vtcm_base;
    __fp16 *     w_til[2], * a16[2] = { NULL, NULL };
    if (convert) {
        a16[0] = (__fp16 *) vtcm_seq_alloc(&p, a_size);
        const int act_threads = wm_act_threads(ctx, p, n_threads, k);
        float * a32c = (float *) vtcm_seq_alloc(&p, hex_align_up((size_t) act_threads * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), WM_TILE));
        if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
            WM_FAIL("wm-linear: fast memory overflow in conversion, mc %u k %u", mc, k);
        }
        wm_dma_t d = { ctx->dma[0], 0, 0 };
        for (uint32_t mr = 0; mr < m; mr += mc) {
            const uint32_t n_rows = hex_smin(m - mr, mc);
            wm_drain(&d);
            transfer_activation_chunk_threaded(ctx, a16[0], (const float *) x->data + (size_t) mr * (x->nb[1] / sizeof(float)), n_rows, k,
                                               x->nb[1] / sizeof(float), act_threads, k, a32c);
            if (n_rows % 32) {  // rows past the last one are zeros for whoever reads the tiles (an odd row count is not handled: refused above)
                HVX_Vector * t = (HVX_Vector *) (a16[0] + (size_t) (n_rows / 32) * k_tiles * WM_ELMS);
                for (uint32_t c = 0; c < k_tiles; ++c) {
                    for (uint32_t j = (n_rows % 32) / 2; j < 16; ++j) {
                        t[c * 16 + j] = Q6_V_vzero();
                    }
                }
            }
            wm_push(&d, (uint8_t *) dst->data + (size_t) (mr / 32) * k_tiles * WM_TILE, a16[0], (size_t) k_tiles * WM_TILE,
                    (size_t) k_tiles * WM_TILE, (size_t) k_tiles * WM_TILE, hmx_ceil_div(n_rows, 32));
        }
        wm_drain(&d);
        return 0;
    }
    w_til[0] = (__fp16 *) vtcm_seq_alloc(&p, w_vtcm);
    w_til[1] = w_til[0] + w_size / sizeof(__fp16);
    for (uint32_t i = 0; i < n_act; i++) {
        a16[i] = (__fp16 *) vtcm_seq_alloc(&p, a_size);
    }
    __fp16 * const out    = (__fp16 *) vtcm_seq_alloc(&p, (size_t) n_out * o_size);
    __fp16 * const rbuf   = res_mx && ks > 1 ? (__fp16 *) vtcm_seq_alloc(&p, n_res * o_size) : NULL;  // whole tiles: before the 256 bytes of scales
    uint8_t * const xv    = vtcm_seq_alloc(&p, x_size);  // whole tiles too
    __fp16 * const eye    = (__fp16 *) vtcm_seq_alloc(&p, WM_TILE);
    __fp16 * const scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    float * const  ores   = ores_size ? (float *) vtcm_seq_alloc(&p, ores_size) : NULL;
    const int      act_threads = wm_act_threads(ctx, p, n_threads, ksz);
    float * const  a32    = in_t ? NULL : (float *) vtcm_seq_alloc(&p, hex_align_up((size_t) act_threads * HTP_MM_DMA_ACT_MULTIPLIER * ksz * sizeof(float), WM_TILE));
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size || (ks > 1 && in_t && cnt < 3) || n_out > WM_MAX_OUT) {  // slabs + look-ahead need 3 column chunks
        WM_FAIL("wm-linear: fast memory overflow: used %zu budget %zu, m %u k %u n %u mc %u nc %u slabs %u", (size_t) (p - (uint8_t *) ctx->vtcm_base),
                (size_t) ctx->vtcm_size, m, k, n, mc, nc, ks);
    }
    if ((lay & 128) && wm_res_on(octx->src[2], dst, out_t, res_mx)) {  // in place only in the matrix unit, which has read the old rows before the new ones are written
        WM_FAIL("wm-linear: the residual does not fit the output");
    }
    if (ext && ((ext->off_gate && !res_mx) || (unit && ks > 1))) {
        WM_FAIL("wm-linear: a gate needs the residual inside the matrix unit, whole-row outputs need one slab");
    }
    wm_eye(eye);
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    wm_real_t xr;
    wm_ext_init(&xr, ext, octx, xv, mc, nc, n, m);

    wm_dma_t       d   = { ctx->dma[0], 0, 0 };
    const bool     tr_dma = out_dma && (uint32_t) dst->data - (uint32_t) (uintptr_t) ctx->vtcm_base >= (16u << 20);  // not for wm_layer's tiles in fast memory
    const wm_out_t o   = { ctx, &d, dst, out_t, out_dma, tr0, tr1, g_mm_act >= 2 ? g_mm_act + 1 : g_mm_act, n_tiles, n_threads, tr_dma, ores };
    const uint32_t n_t = hmx_ceil_div(m, mc) * ks;  // streams: (row block, slab)
    const uint8_t * const wd = (const uint8_t *) w->data, * const xd = (const uint8_t *) x->data;
    const size_t   x_stride = x->nb[1] / sizeof(float);

#define WM_MR(t)   ((uint32_t) ((t) / ks) * mc)
#define WM_ROWS(t) hex_smin(m - WM_MR(t), mc)
#define WM_COLS(i) hex_smin(n - (i) * nc, nc)
#define WM_WB(g, i) (w_keep ? w_til[0] + (size_t) (i) * (w_size / sizeof(__fp16)) : w_til[(g) % 2])  // weights of chunk i for job g
#define WM_W(t, i, g) wm_fetch_w(&d, WM_WB(g, i), wd, k_tiles, (i) * nc / 32, WM_COLS(i) / 32, ((t) % ks) * ks_tiles, ks_tiles)
// the residual of chunk i, laid out as the chunk's output tiles
#define WM_R(t, i, buf) wm_fetch(&d, buf, (const uint8_t *) dst->data + g_mm_res, n_tiles, WM_MR(t) / 32, hmx_ceil_div(WM_ROWS(t), 32), (i) * nc / 32, WM_COLS(i) / 32)
#define WM_OUT(j)  (out + (size_t) (j) * (o_size / sizeof(__fp16)))
#define WM_RBUF(i) (rbuf + (size_t) ((i) % n_res) * (o_size / sizeof(__fp16)))
#define WM_A(t, r0, r1) wm_fetch(&d, a16[(t) % n_act] + (size_t) (r0) * ks_tiles * WM_ELMS, xd, x_rt, WM_MR(t) / 32 + (r0), (r1) - (r0), ((t) % ks) * ks_tiles, ks_tiles)
#define WM_RT(t)        hmx_ceil_div(WM_ROWS(t), 32)

    wm_job_t job[2];
    uint32_t w_seq[2] = { (uint32_t) -1, (uint32_t) -1 }, a_seq[2] = { 0, 0 };  // -1: nothing to wait for
    uint32_t o_seq[WM_MAX_OUT];
    memset(o_seq, 0xff, sizeof(o_seq));
    uint32_t g = 0;                       // jobs handed to the matrix unit so far; weights and job slot g % 2
    dma_queue * const pq    = wm_pre_q(ctx);
    uint32_t          n_pre = hex_smin(g_wm_pre_n, cnt);       // chunks of the current stream fetched ahead (stream 0: by wm_layer)
    wm_pre_req_t      preq;
    g_wm_pre_n = 0;
    bool     have_prev = false;
    uint32_t prev_t = 0, prev_i = 0, prev_o = 0;
    uint32_t n_conv = 0;  // conv2: rows of block t + 1 converted so far

    // The matrix unit takes a row tile of the input as soon as it is there: the first block does not wait for its last row.
    // Without an activation or a transposed part (which need the vector threads for every chunk) the threads normalise
    // each next block in one go while this thread hands out jobs.
    const bool    prog = n_threads > 1 && mc / 32 <= WM_MAX_RT && (ahead || (norm_t && conv2));
    const bool    bg   = prog && norm_t && !o.act && !tr;
    bool          norm_due = false;  // bg: the next block's norm has not been started
    bool          open = false;  // the vector threads are at work on nj or on xr.post
    wm_conv_job_t nj;
#define WM_JOIN()                                    \
    do {                                             \
        if (open) {                                  \
            if (xr.busy) {                           \
                wm_post_fn(n_threads, 0, &xr.post);  \
            }                                        \
            worker_pool_finish(ctx->worker_pool);    \
            open = false;                            \
            wm_ext_flush(&xr, n_out);                \
        }                                            \
    } while (0)
// Norm of a later block on 3 threads (one less than the number): all of them at once fetch 1.4 - 1.7 MB and hold up the weights by
// 20 us. Not when every chunk has a pass that waits for the threads (unit 1)
#define WM_BG_NORM 4
#define WM_NOT_READY(t)                              \
    for (uint32_t r_ = 0; r_ < WM_RT(t); ++r_) {     \
        atomic_store(&wm_ready[(t) % 2][r_], 0);     \
    }
#define WM_NORM_START(t)                                                                                                             \
    do {                                                                                                                             \
        WM_NOT_READY(t);                                                                                                             \
        nj = (wm_conv_job_t) { ctx, a16[(t) % n_act], xd + (size_t) (WM_MR(t) / 32) * x_rt * WM_TILE, (size_t) x_rt * WM_TILE, 0,    \
                               WM_RT(t) * 32, WM_ROWS(t), k, NULL, norm_eps, wm_ready[(t) % 2], xr.norm };                           \
        worker_pool_start(ctx->worker_pool, wm_tnorm_fn, &nj, (t) && unit > 1 ? hex_smin(n_threads, WM_BG_NORM) : n_threads); \
        open = true;                                                                                                                 \
    } while (0)
#define WM_A0_RT 4  // row tiles per transfer of the first block

#define WM_POST_PREV()                                                                                              \
    do {                                                                                                            \
        if (!bg && !unit) {                                                                                         \
            WM_JOIN();                                                                                              \
        }                                                                                                           \
        if (prev_t % ks == ks - 1 && ext && ext->n_parts) {                                                         \
            open |= wm_ext_store(&xr, &d, out, o_size, n_out, o_seq, prev_o, WM_MR(prev_t), WM_ROWS(prev_t), prev_i); \
        } else if (prev_t % ks == ks - 1) {                                                                         \
            wm_store(&o, WM_OUT(prev_o), WM_MR(prev_t), WM_ROWS(prev_t), prev_i * nc, WM_COLS(prev_i)); \
            o_seq[prev_o] = d.pushed - 1;                                                                            \
        }                                                                                                           \
    } while (0)

    wm_lap_t = hex_get_cycles();
    wm_ext_rope(&xr, &d, 0);
    if (in_t && !norm_t) {
        if (res_mx && ks == 1) {
            WM_R(0, 0, WM_OUT(0));
        }
        if (!n_pre) {
            w_seq[0] = WM_W(0, 0, 0);
        }
        if (ahead) {
            for (uint32_t r0 = 0; r0 < WM_RT(0); r0 += WM_A0_RT) {
                a_seq[0] = WM_A(0, r0, hex_smin(r0 + WM_A0_RT, WM_RT(0)));
            }
            WM_NOT_READY(0);
        }
    }
    for (uint32_t t = 0; t < n_t; ++t) {
        const uint32_t n_rows = WM_ROWS(t), n_rt = hmx_ceil_div(n_rows, 32), s = t % ks;
        if (!prog) {
            WM_JOIN();  // the last rows of an f32 block; a tile-order block hands them over one by one
        }
        WM_LAP(5);
        if (ahead) {
            if (!prog || t) {
                wm_wait(&d, a_seq[t % 2]);
            }
            WM_LAP(2);
        } else if (!conv2 || t == 0) {  // conv2: the block was converted, and its first weight chunk queued, during block t - 1
            // one activation buffer: the matrix unit must be done with it, and nothing in flight (an f32 input is
            // converted by the vector threads, whose transfers share the queue)
            if (have_prev) {
                hmx_queue_pop(ctx->hmx_queue);
                WM_LAP(3);
                WM_POST_PREV();
                WM_JOIN();
                WM_LAP(4);
                have_prev = false;
            }
            wm_ext_late(&d, out, o_size, o_seq, n_out);
            wm_drain(&d);
            if (in_t && !norm_t) {
                wm_wait(&d, WM_A(t, 0, WM_RT(t)));  // its first weight chunk was fetched ahead
                WM_LAP(2);
            } else {
                WM_LAP(2);
                const bool pre_job = pq && !n_pre && !(w_keep && t) && !g_wm_w_cut;  // a job waits for one transfer per chunk
                if (pre_job) {
                    // both weight buffers are idle: the first two chunks travel while the vector threads convert
                    preq.q = pq, preq.n = hex_smin(cnt, 2);
                    for (uint32_t i = 0; i < preq.n; ++i) {
                        preq.c[i].dst = WM_WB(g + i, i), preq.c[i].mat = wd, preq.c[i].row_tiles = k_tiles, preq.c[i].r0 = i * nc / 32;
                        preq.c[i].n_r = WM_COLS(i) / 32, preq.c[i].t0 = s * ks_tiles, preq.c[i].n_t0 = ks_tiles;
                    }
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_pre_fn, &preq));
                    n_pre = preq.n;
                }
                if (prog) {
                    WM_NORM_START(0);
                } else if (norm_t) {
                    wm_conv_job_t cj = { ctx, a16[0], xd + (size_t) (WM_MR(t) / 32) * x_rt * WM_TILE, (size_t) x_rt * WM_TILE, 0, hex_align_up(n_rows, 32), n_rows, k, NULL, norm_eps, NULL, xr.norm };
                    worker_pool_run_func(ctx->worker_pool, wm_tnorm_fn, &cj, n_threads);
                } else {
                    g_mm_norm_eps = norm_eps;
                    transfer_activation_chunk_threaded(ctx, a16[0], (const float *) xd + (size_t) WM_MR(t) * x_stride + (size_t) s * ksz, n_rows, ksz,
                                                       x_stride, act_threads, ksz, a32);
                    g_mm_norm_eps = 0;
                }
                WM_LAP(0);
                if (pre_job) {
                    hmx_queue_pop(ctx->hmx_queue);
                }
                if (!n_pre && !(w_keep && t)) {
                    w_seq[g % 2] = WM_W(t, 0, g);
                }
            }
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t o_idx = ks > 1 ? i : g % n_out;
            const bool pw = i < n_pre;  // fetched ahead: the job waits for it on its own thread's engine
            const bool res_job = res_mx && s == ks - 1;
            WM_LAP(5);
            if (!pw) {
                wm_wait(&d, w_seq[g % 2]);  // its weights (and a residual queued before them)
            }
            if (xr.busy >> o_idx & 1) {
                WM_JOIN();  // the vector threads still have it
            }
            wm_ext_free(&d, out, o_size, o_seq, o_idx);
            wm_wait(&d, o_seq[o_idx]);  // the last store out of its output buffer
            WM_LAP(2);
            // a slab's residual was queued before this job's weights: they are here together
            job[g % 2] = (wm_job_t) { WM_OUT(o_idx), a16[t % n_act], WM_WB(g, i), scales, eye, n_rt, WM_COLS(i) / 32, ks_tiles, WM_COLS(i) / 32,
                                      ks_tiles, s == 0, !res_job ? NULL : ks > 1 ? WM_RBUF(i) : WM_OUT(o_idx), pq, pw, prog && (norm_t || t == 0) ? wm_ready[t % 2] : NULL };
            if (ext && s == ks - 1) {
                wm_ext_job(&xr, &job[g % 2], g % 2, t / ks, WM_MR(t), n_rt, i);
            }
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_job_fn, &job[g % 2]));
            if (have_prev) {
                WM_LAP(5);
                hmx_queue_pop(ctx->hmx_queue);  // job g - 1 is done: its weight buffer is free
                WM_LAP(3);
            }
            if (res_mx && ks == 1) {
                // into the output buffer of job g + 1, last read by the store of job g - 3
                if (i + 1 < cnt || t + 1 < n_t) {
                    wm_wait(&d, o_seq[(g + 1) % n_out]);
                    w_seq[(g + 1) % 2] = i + 1 < cnt ? WM_R(t, i + 1, WM_OUT((g + 1) % n_out)) : WM_R(t + 1, 0, WM_OUT((g + 1) % n_out));
                }
            } else if (res_mx) {
                // one of the first n_res chunks with each slab before the last one, the others as soon as a last-slab job frees a buffer
                if (i == 0 && !res_job && s + n_res + 1 >= ks) {
                    const uint32_t j = s + n_res + 1 - ks;
                    WM_R(t, j, WM_RBUF(j));
                } else if (res_job && i > 0 && i - 1 + n_res < cnt) {
                    WM_R(t, i - 1 + n_res, WM_RBUF(i - 1));
                }
            }
            if (i + 1 < cnt) {
                if (i + 1 >= n_pre && !(w_keep && t)) {
                    w_seq[(g + 1) % 2] = WM_W(t, i + 1, g + 1);
                }
            } else if (((in_t && !norm_t) || conv2) && t + 1 < n_t && !w_keep) {
                w_seq[(g + 1) % 2] = WM_W(t + 1, 0, g + 1);
            }
            wm_ext_late(&d, out, o_size, o_seq, 1);
            if (ahead && t + 1 < n_t) {
                // its buffer belonged to stream t - 1, whose last job was waited for at i = 0. A share with every job: in
                // one piece it held up the weights queued behind it
                const uint32_t r0 = WM_RT(t + 1) * i / cnt, r1 = WM_RT(t + 1) * (i + 1) / cnt;
                if (r0 < r1) {
                    a_seq[(t + 1) % 2] = WM_A(t + 1, r0, r1);
                }
            }
            if (prog && ahead && g == 0) {
                for (uint32_t r0 = 0; r0 < n_rt; ++r0) {  // the transfers of the first block arrive while its first job runs
                    if (r0 % WM_A0_RT == 0) {
                        wm_wait(&d, a_seq[0] - (n_rt - 1) / WM_A0_RT + r0 / WM_A0_RT);
                    }
                    atomic_store(&wm_ready[0][r0], 1);
                }
                WM_LAP(2);
            }
            if (have_prev) {
                WM_LAP(5);
                WM_POST_PREV();
                WM_LAP(4);
            }
            if (i == 0) {
                n_conv = 0;
                if (prog && norm_t && !bg && t + 1 < n_t) {
                    WM_NOT_READY(t + 1);  // the last job that read this buffer was waited for above
                }
            }
            // jobs tr_a .. tr_b - 1 store the transposed chunks (vector threads, longer than a job): no conversion next to them
            const uint32_t tr_a = tr0 / nc + 1, tr_b = tr1 / nc + 1, n_tr = tr_part && tr_b < cnt ? tr_b - tr_a : 0;
            if (xr.busy && !worker_pool_busy(ctx->worker_pool)) {
                WM_JOIN();
            }
            if (bg) {
                norm_due = i == 0 ? t + 1 < n_t : norm_due;
                // its buffer is free: the last job of block t - 1 was waited for above. A pass over whole rows goes first, its buffers are waited for
                if (norm_due && (!xr.busy || i + 1 == cnt)) {
                    WM_LAP(5);
                    WM_JOIN();
                    WM_NORM_START(t + 1);
                    norm_due = false;
                    WM_LAP(0);
                }
            } else if (conv2 && t + 1 < n_t && !(n_tr && i >= tr_a && i < tr_b) && !(prog && g == 0)) {  // job 1 first: job 0 ends with the first block's norm
                // its buffer is free: the last job of block t - 1 was waited for above
                const size_t        xs = norm_t ? (size_t) x_rt * WM_TILE : x->nb[1];
                WM_JOIN();
                nj = (wm_conv_job_t) { ctx, a16[(t + 1) % 2], xd + (size_t) (norm_t ? WM_MR(t + 1) / 32 : WM_MR(t + 1)) * xs, xs, n_conv, 0, WM_ROWS(t + 1), k, a32, norm_eps, prog ? wm_ready[(t + 1) % 2] : NULL, xr.norm };
                WM_LAP(5);
                n_conv = wm_conv_piece(&nj, n_tr && i >= tr_b ? i - n_tr : i, cnt - n_tr, n_threads, &open);
                WM_LAP(0);
            }
            have_prev = true;
            prev_t = t, prev_i = i, prev_o = o_idx;
            g++;
        }
        n_pre = 0;
    }
    WM_LAP(5);
    if (have_prev) {
        hmx_queue_pop(ctx->hmx_queue);
        WM_LAP(3);
        WM_POST_PREV();
        WM_LAP(4);
    }
    WM_JOIN();
    wm_ext_late(&d, out, o_size, o_seq, n_out);
    wm_drain(&d);
    WM_LAP(2);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    WM_LAP(5);
#undef WM_MR
#undef WM_ROWS
#undef WM_COLS
#undef WM_W
#undef WM_WB
#undef WM_R
#undef WM_OUT
#undef WM_RBUF
#undef WM_A
#undef WM_RT
#undef WM_POST_PREV
#undef WM_JOIN
#undef WM_NOT_READY
#undef WM_NORM_START
#undef WM_A0_RT
    g_mm_res = 0;
    g_op_direct = in_t && out_t && out_dma && (!tr || tr_dma);  // every tensor went through the transfer engine
    return 0;
}

// ---- fused MLP: dst = W2 . act(W1 . x), act by op_params[6]: 0 or 1 squared ReLU, 2 GELU, 3 SiLU ----
// Per row block, the hidden width is cut in slabs: W1's slab gives the hidden block (fp16 tiles in fast memory), the
// vector threads apply the activation in place, W2's slab adds its products to the output block in the matrix unit.
static int wm_mlp(struct htp_ops_context * octx) {
    extern int g_mm_mc, g_mm_nc, g_mm_ks;
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w1 = octx->src[0], * const x = octx->src[1], * const w2 = octx->src[2], * const dst = octx->dst;
    const int  lay  = octx->op_params[8];
    const bool in_t = lay & 2, out_t = lay & 4, out_dma = lay & 16;
    if (!(lay & 1) || !w1 || !w2 || w1->type != HTP_TYPE_F16 || w2->type != HTP_TYPE_F16 || !w1->data || !w2->data || w1->data % 128 || w2->data % 128) {
        WM_FAIL("wm-mlp: both weights must be F16 in tile order");
    }
    const uint32_t k1 = w1->ne[0], H = w1->ne[1], n2 = w2->ne[1];
    if (w2->ne[0] != H || !wm_tensor_ok(x, in_t, k1) || !wm_tensor_ok(dst, out_t, n2) || k1 % 32 || H % 32 || n2 % 32) {
        WM_FAIL("wm-mlp: tensor shapes or types do not fit layout %d", lay);
    }
    const float norm_eps = wm_norm_eps(octx);
    if ((lay & 256) && (in_t || !(norm_eps > 0))) {
        WM_FAIL("wm-mlp: the fused norm needs an f32 input and an epsilon");
    }
    const uint32_t m  = in_t && !out_t ? dst->ne[1] : x->ne[1];
    const uint32_t mc = (uint32_t) g_mm_mc, nc1 = (uint32_t) g_mm_nc, nc2 = (uint32_t) g_mm_og, ks = g_mm_ks > 1 ? (uint32_t) g_mm_ks : 1;
    if (!mc || !nc1 || !nc2 || mc % 32 || nc1 % 32 || nc2 % 32 || H % (32 * ks) || nc1 > H / ks || nc2 > n2 ||
        (in_t && x->ne[1] < hex_align_up(m, 32)) || (out_t && dst->ne[1] < hex_align_up(m, 32)) || (!out_t && dst->ne[1] != m)) {
        WM_FAIL("wm-mlp: bad block sizes mc %u nc %u / %u slabs %u for m %u", mc, nc1, nc2, ks, m);
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    const int      n_threads = (int) octx->n_threads;
    const uint32_t Hs = H / ks, hs_tiles = Hs / 32, k1_tiles = k1 / 32, h_tiles = H / 32, n2_tiles = n2 / 32;
    const uint32_t cu = hmx_ceil_div(Hs, nc1), cd = hmx_ceil_div(n2, nc2);
    const size_t   y_size = (size_t) mc * nc2 * sizeof(__fp16);

    uint8_t * p = (uint8_t *) ctx->vtcm_base;
    __fp16 *  w1t[2], * w2t[2];
    w1t[0] = (__fp16 *) vtcm_seq_alloc(&p, (size_t) nc1 * k1 * sizeof(__fp16));
    w1t[1] = (__fp16 *) vtcm_seq_alloc(&p, (size_t) nc1 * k1 * sizeof(__fp16));
    w2t[0] = (__fp16 *) vtcm_seq_alloc(&p, (size_t) nc2 * Hs * sizeof(__fp16));
    w2t[1] = (__fp16 *) vtcm_seq_alloc(&p, (size_t) nc2 * Hs * sizeof(__fp16));
    __fp16 * const x16    = (__fp16 *) vtcm_seq_alloc(&p, (size_t) mc * k1 * sizeof(__fp16));
    __fp16 * const h16    = (__fp16 *) vtcm_seq_alloc(&p, (size_t) mc * Hs * sizeof(__fp16));
    __fp16 * const y16    = (__fp16 *) vtcm_seq_alloc(&p, (size_t) cd * y_size);
    __fp16 * const eye    = (__fp16 *) vtcm_seq_alloc(&p, WM_TILE);
    __fp16 * const scales = (__fp16 *) vtcm_seq_alloc(&p, 256);
    float * const  ores   = (lay & 128) ? (float *) vtcm_seq_alloc(&p, (size_t) n_threads * 2 * WM_OR * nc2 * sizeof(float)) : NULL;
    const int      act_threads = wm_act_threads(ctx, p, n_threads, k1);
    float * const  a32    = in_t ? NULL : (float *) vtcm_seq_alloc(&p, hex_align_up((size_t) act_threads * HTP_MM_DMA_ACT_MULTIPLIER * k1 * sizeof(float), WM_TILE));
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-mlp: fast memory overflow: used %zu budget %zu, mc %u nc %u / %u slabs %u", (size_t) (p - (uint8_t *) ctx->vtcm_base),
                (size_t) ctx->vtcm_size, mc, nc1, nc2, ks);
    }
    if ((lay & 128) && (out_t || wm_res_on(octx->src[3], dst, out_t, false))) {
        WM_FAIL("wm-mlp: the residual does not fit the f32 output");
    }
    wm_eye(eye);
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    const int act      = g_mm_act == 2 || g_mm_act == 3 ? g_mm_act + 1 : 1;  // wm_vec_fn mode
    const int og_saved = g_mm_og;  // here it carried nc2; the stock f32 store reads it as its row grouping
    g_mm_og            = 0;

    wm_dma_t       d = { ctx->dma[0], 0, 0 };
    const wm_out_t o = { ctx, &d, dst, out_t, out_dma, 0, 0, 0, n2_tiles, n_threads, false, ores };
    const uint8_t * const w1d = (const uint8_t *) w1->data, * const w2d = (const uint8_t *) w2->data;
    wm_job_t job[2];
    uint32_t seq1[2] = { 0, 0 }, seq2[2] = { 0, 0 };
    uint32_t g1 = 0, g2 = 0, gj = 0;  // W1 chunks, W2 chunks, jobs so far
    dma_queue * const pq      = wm_pre_q(ctx);
    const uint32_t    pre_ext = hex_smin(g_wm_pre_n, cu);        // W1 chunks of row block 0 that wm_layer fetched ahead
    wm_pre_req_t      preq;
    g_wm_pre_n = 0;

#define WM_C1(j) hex_smin(Hs - (j) * nc1, nc1)
#define WM_C2(i) hex_smin(n2 - (i) * nc2, nc2)
#define WM_W1(s, j, buf) wm_fetch_w(&d, w1t[buf], w1d, k1_tiles, ((s) * Hs + (j) * nc1) / 32, WM_C1(j) / 32, 0, k1_tiles)
#define WM_W2(s, i, buf) wm_fetch_w(&d, w2t[buf], w2d, h_tiles, (i) * nc2 / 32, WM_C2(i) / 32, (s) * hs_tiles, hs_tiles)

    wm_lap_t = hex_get_cycles();
    for (uint32_t mr = 0; mr < m; mr += mc) {
        const uint32_t n_rows = hex_smin(m - mr, mc), n_rt = hmx_ceil_div(n_rows, 32);
        uint32_t       n_pre  = mr == 0 ? pre_ext : 0;  // W1 chunks of this row block's first slab that are fetched ahead
        WM_LAP(5);
        if (in_t) {
            wm_wait(&d, wm_fetch(&d, x16, (const uint8_t *) x->data, k1_tiles, mr / 32, n_rt, 0, k1_tiles));
            WM_LAP(2);
        } else {
            wm_drain(&d);
            WM_LAP(2);
            const bool pre_job = pq && n_pre < hex_smin(cu, 2);
            if (pre_job) {
                // W1's buffers are idle: its first two chunks travel while the vector threads convert
                preq.q = pq, preq.n = 0;
                for (; n_pre < hex_smin(cu, 2); ++n_pre, ++preq.n) {
                    preq.c[preq.n].dst = w1t[(g1 + n_pre) % 2], preq.c[preq.n].mat = w1d, preq.c[preq.n].row_tiles = k1_tiles;
                    preq.c[preq.n].r0 = n_pre * nc1 / 32, preq.c[preq.n].n_r = WM_C1(n_pre) / 32, preq.c[preq.n].t0 = 0, preq.c[preq.n].n_t0 = k1_tiles;
                }
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_pre_fn, &preq));
            }
            g_mm_norm_eps = norm_eps;
            transfer_activation_chunk_threaded(ctx, x16, (const float *) x->data + (size_t) mr * (x->nb[1] / sizeof(float)), n_rows, k1,
                                               x->nb[1] / sizeof(float), act_threads, k1, a32);
            g_mm_norm_eps = 0;
            WM_LAP(0);
            if (pre_job) {
                hmx_queue_pop(ctx->hmx_queue);
            }
        }
        if (!n_pre) {
            seq1[g1 % 2] = WM_W1(0, 0, g1 % 2);
        }
        for (uint32_t s = 0; s < ks; ++s) {
            bool pre2 = false;
            // hidden block of slab s
            for (uint32_t j = 0; j < cu; ++j, ++g1, ++gj) {
                const bool pw = s == 0 && j < n_pre;  // fetched ahead: the job waits for it on its own thread's engine
                WM_LAP(5);
                if (!pw) {
                    wm_wait(&d, seq1[g1 % 2]);
                }
                WM_LAP(2);
                job[gj % 2] = (wm_job_t) { h16 + (size_t) (j * nc1 / 32) * WM_ELMS, x16, w1t[g1 % 2], scales, eye, n_rt, WM_C1(j) / 32, k1_tiles,
                                           hs_tiles, k1_tiles, true, NULL, pq, pw };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_job_fn, &job[gj % 2]));
                if (j > 0) {
                    WM_LAP(5);
                    hmx_queue_pop(ctx->hmx_queue);
                    WM_LAP(3);
                }
                if (j + 1 < cu && !(s == 0 && j + 1 < n_pre)) {
                    seq1[(g1 + 1) % 2] = WM_W1(s, j + 1, (g1 + 1) % 2);
                }
                if (j + 2 >= cu && !pre2) {
                    // W1's last chunk of this slab is on its way: W2's first two follow at once (their buffers are idle
                    // since the slab before), so the engine does not wait for the last W1 job and the activation pass
                    seq2[g2 % 2] = WM_W2(s, 0, g2 % 2);
                    if (cd > 1) {
                        seq2[(g2 + 1) % 2] = WM_W2(s, 1, (g2 + 1) % 2);
                    }
                    pre2 = true;
                }
            }
            WM_LAP(5);
            hmx_queue_pop(ctx->hmx_queue);
            WM_LAP(3);
            // runs of one tile: all threads take part (runs of a row tile: 4 threads for Waypoint's 4 row tiles)
            wm_vec_pass(ctx, h16, h16, (size_t) n_rt * hs_tiles, 16, 16, 16, act, n_threads);
            WM_LAP(6);
            // its products into the output block
            for (uint32_t i = 0; i < cd; ++i, ++g2, ++gj) {
                WM_LAP(5);
                wm_wait(&d, seq2[g2 % 2]);
                WM_LAP(2);
                job[gj % 2] = (wm_job_t) { y16 + (size_t) i * (y_size / sizeof(__fp16)), h16, w2t[g2 % 2], scales, eye, n_rt, WM_C2(i) / 32, hs_tiles,
                                           WM_C2(i) / 32, hs_tiles, s == 0 };
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_job_fn, &job[gj % 2]));
                if (i > 0) {
                    WM_LAP(5);
                    hmx_queue_pop(ctx->hmx_queue);
                    WM_LAP(3);
                }
                if (i + 1 < cd) {
                    if (i > 0) {  // chunk 1 was fetched with chunk 0
                        seq2[(g2 + 1) % 2] = WM_W2(s, i + 1, (g2 + 1) % 2);
                    }
                } else if (s + 1 < ks) {
                    seq1[g1 % 2] = WM_W1(s + 1, 0, g1 % 2);  // W1's buffers are idle during this phase
                }
            }
            WM_LAP(5);
            hmx_queue_pop(ctx->hmx_queue);
            WM_LAP(3);
        }
        for (uint32_t i = 0; i < cd; ++i) {
            wm_store(&o, y16 + (size_t) i * (y_size / sizeof(__fp16)), mr, n_rows, i * nc2, WM_C2(i));
        }
        WM_LAP(4);
    }
    wm_drain(&d);
    WM_LAP(2);
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    WM_LAP(5);
    g_mm_og = og_saved;
    g_mm_res = 0;
#undef WM_C1
#undef WM_C2
#undef WM_W1
#undef WM_W2
    return 0;
}

// ---- a whole transformer layer as ONE op (layout bit 512) ----
//   (q, k, v) = qkv(norm(x));  x' = x + o(attention(q, K, V));  dst = x' + down(act(up(norm(x'))))
// src[0]  the layer's weights, one F16 blob in tile order in the order they are read:
//         q,k,v [d, d + 2 kw] | o [d, d] | up [d, H] | down [H, d]
// src[1]  x, f32 [d, m];  src[2], src[3]  key and value history, F16 tile order [kw, keys] (key tiles transposed): this
//         call's k and v become their last m keys;  src[4]  f32 [d, m] scratch (x');  dst f32 [d, m]
// q, k, v and the attention output never leave fast memory: they live in one region at its end (the output replaces q
// tile by tile), which the stages before the MLP do not use. Every stage is the kernel of the same name above with the
// row block = all rows, so the result is the one of the four ops run one after the other.
// op params: [0] norm epsilon and [1] attention scale (float bits), [2] keys hidden per pass (two passes together) or 0,
// [3] heads | kv heads << 16, [4] attention variant (0 = 37), [5] keys, [6] activation, [7] down column block, [9] hidden slabs, [10] q,k,v column block,
// [11] up column block, [12] o column block.
// shortcut: one row block (m <= what fits next to the carried tiles), widths as Waypoint has them; a layer with a
// cross-attention or more rows needs the stages cut by row block.
#ifdef HMX_FA_USE_EXP2_HF
int    hmx_fa_look_ext(struct htp_ops_context * octx);  // fa-look.h
size_t hmx_fa_look_need(size_t G, size_t DK, size_t DV, size_t qo_len, size_t kv_len);

static int wm_layer(struct htp_ops_context * octx) {
    extern int g_mm_mc, g_mm_nc, g_mm_ks;
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const wb = octx->src[0], * const x = octx->src[1], * const kh = octx->src[2], * const vh = octx->src[3];
    const struct htp_tensor * const xs = octx->src[4], * const dst = octx->dst;
    int32_t P[HTP_OP_MAX_PARAMS];
    memcpy(P, octx->op_params, sizeof(P));
    if (!wb || !x || !kh || !vh || !xs || wb->type != HTP_TYPE_F16 || kh->type != HTP_TYPE_F16 || vh->type != HTP_TYPE_F16 ||
        !wm_tensor_ok(x, false, x->ne[0]) || !wm_tensor_ok(xs, false, x->ne[0]) || !wm_tensor_ok(dst, false, x->ne[0]) ||
        xs->ne[1] != x->ne[1] || dst->ne[1] != x->ne[1] || xs->data == x->data || xs->data == dst->data) {
        WM_FAIL("wm-layer: sources do not fit");
    }
    const uint32_t d = x->ne[0], m = x->ne[1], kw = kh->ne[0], nq = d + 2 * kw, keys = (uint32_t) P[5];
    const uint32_t H = wb->ne[1] > nq + d ? (wb->ne[1] - nq - d) / 2 : 0;
    if (wb->ne[0] != d || !H || wb->ne[1] != nq + d + 2 * H || d % 32 || kw % 32 || H % 32 || m % 32 || !m || keys % 32 || keys < m || vh->ne[0] != kw ||
        kh->ne[1] < keys || vh->ne[1] < keys || kh->data % 128 || vh->data % 128 || wb->data % 128) {
        WM_FAIL("wm-layer: shapes do not fit: d %u kw %u H %u m %u keys %u", d, kw, H, m, keys);
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    const uint32_t nt = nq / 32, kt = kw / 32;
    const size_t   carry_bytes = (size_t) (m / 32) * nt * WM_TILE, vtcm_all = ctx->vtcm_size;
    if (carry_bytes * 2 > vtcm_all) {
        WM_FAIL("wm-layer: %u rows do not fit in fast memory in one block", m);
    }
    uint8_t * const carry = (uint8_t *) ctx->vtcm_base + vtcm_all - carry_bytes;

    struct htp_tensor w_qkv = *wb, w_o = *wb, w_up = *wb, w_dn = *wb, c_all = *kh, c_q;
    w_qkv.ne[1] = nq;
    w_o.data    = wb->data + (uint32_t) ((size_t) d * nq * sizeof(__fp16)), w_o.ne[1] = d;
    w_up.data   = w_o.data + (uint32_t) ((size_t) d * d * sizeof(__fp16)), w_up.ne[1] = H;
    w_dn.data   = w_up.data + (uint32_t) ((size_t) d * H * sizeof(__fp16)), w_dn.ne[0] = H, w_dn.ne[1] = d;
    c_all.data  = (uint32_t) carry, c_all.ne[0] = nq, c_all.ne[1] = m, c_all.nb[1] = nq * sizeof(__fp16), c_all.size = (uint32_t) carry_bytes;
    c_q         = c_all, c_q.ne[0] = d;  // q, then the attention output: the first d / 32 tiles of every row tile

    struct htp_ops_context s = *octx;
#define WM_STAGE(w_, x_, r_, dst_, lay_)                                 \
    do {                                                                 \
        memset(s.op_params, 0, sizeof(s.op_params));                     \
        memset(s.src, 0, sizeof(s.src));                                 \
        s.src[0] = (w_), s.src[1] = (x_), s.src[2] = (r_), s.dst = (dst_); \
        s.op_params[8] = (lay_);                                         \
        g_mm_act = 0, g_mm_og = 0, g_mm_ks = 0, g_mm_mc = (int) m;       \
    } while (0)

    uint8_t * const   vtcm0 = ctx->vtcm_base;
    dma_queue * const pq    = wm_pre_q(ctx);
    size_t            r_up = 0, r_att = 0;  // fast memory at the start that holds chunks fetched ahead: up's; up's and o's
    wm_pre_req_t      preq;
    ctx->vtcm_size = vtcm_all - carry_bytes;  // the stages up to the output projection keep clear of the carried tiles
    g_hmx_hold     = 1;                       // and the matrix unit is not handed back between the stages
    // q, k, v into fast memory, k transposed
    WM_STAGE(&w_qkv, x, NULL, &c_all, 1 | 4 | 16 | 64 | 256);
    s.op_params[0] = P[0], s.op_params[1] = (int32_t) d, s.op_params[2] = (int32_t) (d + kw);
    g_mm_nc = P[10];
    int rc = wm_linear(&s);
    if (rc == 0) {
        // this call's k and v: the last m keys of the history, where the attention reads them with the older ones
        wm_dma_t      dd = { ctx->dma[0], 0, 0 };
        const size_t  r0 = (keys - m) / 32;
        wm_lap_t         = hex_get_cycles();
        wm_push(&dd, (uint8_t *) kh->data + r0 * kt * WM_TILE, carry + (size_t) (d / 32) * WM_TILE, (size_t) kt * WM_TILE, (size_t) nt * WM_TILE,
                (size_t) kt * WM_TILE, m / 32);
        wm_push(&dd, (uint8_t *) vh->data + r0 * kt * WM_TILE, carry + (size_t) ((d + kw) / 32) * WM_TILE, (size_t) kt * WM_TILE, (size_t) nt * WM_TILE,
                (size_t) kt * WM_TILE, m / 32);
        wm_drain(&dd);
        WM_LAP(4);
        // The attention moves 10 MB in 0.26 ms: the bus is idle for half of that time. The first weights of the two
        // stages after it travel meanwhile (wm_pre_fn) to where those stages read them: fast memory = [first chunk of
        // up | first two chunks of o | attention ... | carried tiles]. Only when the attention keeps the room for its
        // largest blocks (same blocks, same bits) and o fits behind up's chunk; else without up's chunk; else not.
        const uint32_t heads = P[3] & 0xffff, kvh = (P[3] >> 16) & 0xffff, nco = (uint32_t) P[12], ncu = (uint32_t) P[11];
        if (pq && heads && kvh && heads % kvh == 0 && nco && nco % 32 == 0 && nco < d && ncu && ncu % 32 == 0 && ncu <= H) {
            const size_t c_o = (size_t) nco * d * sizeof(__fp16), room = vtcm_all - carry_bytes;
            const size_t att = hmx_fa_look_need(heads / kvh, d / heads, kw / kvh, m, keys);
            const size_t o_need = 2 * c_o + (size_t) m * d * sizeof(__fp16) + 2 * (size_t) m * nco * sizeof(__fp16) + 2 * WM_TILE +
                                  (size_t) octx->n_threads * 2 * WM_OR * nco * sizeof(float);
            r_up = (size_t) ncu * d * sizeof(__fp16);
            if (r_up + 2 * c_o + att > room || r_up + o_need > room) {
                r_up = 0;
            }
            if (r_up + 2 * c_o + att <= room && r_up + o_need <= room) {
                r_att          = r_up + 2 * c_o;
                preq.q         = pq, preq.n = r_up ? 3 : 2;
                preq.c[0].dst  = vtcm0 + r_up, preq.c[0].r0 = 0, preq.c[0].n_r = nco / 32;
                preq.c[1].dst  = vtcm0 + r_up + c_o, preq.c[1].r0 = nco / 32, preq.c[1].n_r = hex_smin(d - nco, nco) / 32;
                preq.c[2].dst  = vtcm0, preq.c[2].r0 = 0, preq.c[2].n_r = ncu / 32;
                for (int i = 0; i < 3; ++i) {
                    preq.c[i].mat = (const uint8_t *) (i < 2 ? w_o.data : w_up.data), preq.c[i].row_tiles = d / 32, preq.c[i].t0 = 0, preq.c[i].n_t0 = d / 32;
                }
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_pre_fn, &preq));
                hmx_queue_pop(ctx->hmx_queue);
            }
        }
        ctx->vtcm_base = vtcm0 + r_att;
        ctx->vtcm_size = vtcm_all - carry_bytes - r_att;
        // attention: q from the carried tiles, the output back into the same tiles
        WM_STAGE(&c_q, kh, vh, &c_q, P[4] ? P[4] : 37);
        s.op_params[0] = P[1], s.op_params[3] = 10, s.op_params[4] = P[3] & 0xffff, s.op_params[5] = (P[3] >> 16) & 0xffff;
        s.op_params[6] = (int32_t) m, s.op_params[7] = (int32_t) keys, s.op_params[15] = P[2];
        rc = hmx_fa_look_ext(&s) == HTP_STATUS_OK ? 0 : -1;
    }
    if (rc == 0) {
        // x' = x + o(attention output), f32 rows to the scratch
        ctx->vtcm_base = vtcm0 + r_up;
        ctx->vtcm_size = vtcm_all - carry_bytes - r_up;
        WM_STAGE(&w_o, &c_q, x, xs, 1 | 2 | 128);
        g_mm_nc    = P[12];
        g_wm_pre_n = r_att ? 2 : 0;
        rc         = wm_linear(&s);
    }
    ctx->vtcm_base = vtcm0;
    ctx->vtcm_size = vtcm_all;
    g_hmx_hold     = 0;  // the MLP hands it back when done
    if (rc == 0) {
        // x' was stored through the cache and the MLP's input conversion reads memory: its lines are written out. They
        // stay valid, so the residual add reads them from the cache (a whole-cache flush would cost more and empty it).
        wm_lap_t = hex_get_cycles();
        for (uintptr_t i = (uintptr_t) xs->data, e = i + xs->size; i < e; i += HEX_L2_LINE_SIZE) {
            Q6_dccleana_A((void *) i);
        }
        WM_LAP(5);
        WM_STAGE(&w_up, xs, &w_dn, dst, 1 | 8 | 128 | 256);
        s.src[3] = xs;
        s.op_params[0] = P[0];
        g_mm_act = P[6], g_mm_og = P[7], g_mm_ks = P[9], g_mm_nc = P[11];
        g_wm_pre_n = r_up ? 1 : 0;
        rc         = wm_mlp(&s);
    }
#undef WM_STAGE
    g_wm_pre_n = 0;
    if (rc) {
        if (pq) {  // chunks fetched ahead that no job waited for
            hmx_queue_flush(ctx->hmx_queue);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(wm_pre_flush_fn, pq));
            hmx_queue_pop(ctx->hmx_queue);
        }
        hmx_queue_suspend(ctx->hmx_queue);
        WM_FAIL("wm-layer: a stage failed (d %u m %u keys %u)", d, m, keys);
    }
    return 0;
}
#else
static int wm_layer(struct htp_ops_context * octx) {
    (void) octx;
    return -1;  // needs the tile-order attention kernel (GGML_HEXAGON_FA_EXP2_HF)
}
#endif

// Layout bit 1024 alone: no layer, a hand-off with another engine over a page of shared memory (src[0], 32-bit counters,
// each on its own cache lines). op_params[9] = 1: counter 0 goes up by one (all outputs so far are in memory: every op
// ends with a cache flush); 2: waits until counter 32, written by the other side, has reached the number of waits so far
// (counter 64). Gives up after 100 ms, so a dead partner cannot hang the queue. Users: research_dev/wm/gpu/vk/vklayer.c
static int wm_handoff(struct htp_ops_context * octx) {
    volatile uint32_t * f = (volatile uint32_t *) octx->src[0]->data;
    if (octx->op_params[9] == 1) {
        f[0] = f[0] + 1;
        hex_l2flush((void *) f, 256);
        return HTP_STATUS_OK;
    }
    const uint32_t want = f[64] + 1;
    f[64] = want;
    const uint64_t t0 = HAP_perf_get_time_us();
    while (hex_l2flush((void *) (f + 32), 256), (int32_t) (f[32] - want) < 0) {
        if (HAP_perf_get_time_us() - t0 > 100000) {
            return HTP_STATUS_INTERNAL_ERR;
        }
        hex_pause();
    }
    return HTP_STATUS_OK;
}

#include "wm-conv.h"    // layout bit 2048
#include "wm-stream.h"  // layout bit 16384
#include "wm-lin8.h"    // layout bit 32768
#include "wm-mlp4.h"    // layout bit 65536

#ifdef HTP_PROBE_HMX8
#include "wm-probe8.h"
#endif

static int wm_op(struct htp_ops_context * octx) {
#ifdef HTP_PROBE_HMX8
    return p8_probe(octx);
#endif
    const int lay = octx->op_params[8];
    if (lay == 1024) {
        return wm_handoff(octx);
    }
    g_wm_probe    = (lay >> 12) & 3;
    g_wm_ph[7]    = 1;
    const struct htp_tensor * w = octx->src[lay == 16384 ? 3 : 0];
    g_wm_w_hi     = w ? w->flags >> 24 : 0;
    g_wm_w_cut    = g_wm_w_hi && (w->data & ((1ull << WM_EXT_BITS) - 1)) + (uint64_t) w->size > (1ull << WM_EXT_BITS);
    if (lay == 65536) {
        return wm_mlp4(octx) == 0 ? HTP_STATUS_OK : HTP_STATUS_INTERNAL_ERR;
    }
    if (lay == 32768) {
        return wm_lin8(octx) == 0 ? HTP_STATUS_OK : HTP_STATUS_INTERNAL_ERR;
    }
    if (lay == 16384) {
        return wm_frame_proj(octx) == 0 ? HTP_STATUS_OK : HTP_STATUS_INTERNAL_ERR;
    }
    if (lay == 2048) {
        return wm_conv(octx) == 0 ? HTP_STATUS_OK : HTP_STATUS_INTERNAL_ERR;
    }
    const int ret = (lay & 512) ? wm_layer(octx) : (lay & 8) ? wm_mlp(octx) : wm_linear(octx);
    return ret == 0 ? HTP_STATUS_OK : HTP_STATUS_INTERNAL_ERR;
}

#endif

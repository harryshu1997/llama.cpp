// wm-lin8.h: one linear layer with 8-bit products (layout bit 32768 alone, included by wm-linear.h). fp16 tile order in and out.
//   input rows:  LayerNorm x scale (optional), minus the mean of every channel, mixed by Hadamard steps across whole tiles of 32 channels (adds and
//                subtracts only; the weights are mixed the same way offline), then u8 with a range of its own for every row and slab, zero = 128
//   products:    u8 tiles (2 KB, 64 rows x 32 inputs) x s8 tiles (1 KB, 32 outputs x 32 inputs), the sum leaves as 16 bits in two byte tiles
//   output:      sum x column factor x row range + bias, summed over the slabs, + residual, GELU: vector threads
// src[0] = weights [n / 32][k / 32] tiles of 1 KB (an F16 tensor of k / 2 columns), src[1] = input, src[2] = residual (read when [3] is set), src[3] = l8_ext_t,
// any of the others = outputs of the parts, rotary tables.
//   row means (param 7): neighbouring tokens are alike, so the mean of every 8 rows leaves them before their rounding. A row tile's 4 means are 4 more u8 rows (a vector of
//                one more unit of 64 rows for every 8 groups) and come back as part of the bias. What is taken out is the rounded mean: its rounding error costs nothing.
//   4-bit weights (param 4 = 4, one slab, no row means): a chunk of column tiles 2 c, 2 c + 1 is one product whose weights lie in the low and high halves of its bytes (wm-mlp4.h), and one
//                range counts for all input rows (off_r), rounded on the way out of the mixing
//   fixed range (param 4 = 1): 8-bit weights, but one range for all input rows as in the 4-bit form (off_r): no pass for the largest value of a row, rounded on the way out of the mixing
// op params: [0] LayerNorm epsilon (float bits), [1] vector threads, [2] output buffers + 16 x weight buffers (3 if 0) + 4096 x residual buffers with slabs (2 if 0; more of both is for jobs of a few us; main.c has other uses for params 12 - 15), [3] 1 = add the residual, [4] 4 = 4-bit weights, 1 = fixed range, 2 = fixed range that is in the column factors, with the bias in the matrix unit's tables (no residual), [5] timing probes (bits; the output is wrong): 1 = no norm / rotation, 2 = no output work at all, 4 = every weight buffer is filled once; 8 = weights are not kept (output right), 16 = the rows arrive as bytes with no input work, 32 = phases 2 - 4 are the matrix unit's idle time before a stream's first job / a job of a last slab / any other job (output right), [6] 2 = GELU, [7] 1 = row means apart, [9] slabs of k, [10] row block (multiple of 64),
// [11] column block. Tables and weights: research_dev/wm/lin8_export.py, which also computes the same result in numpy.
// The threads take their work from two counters: rows to convert, output tiles to finish; the matrix unit counts what it has done (prog).
#ifndef WM_LIN8_H
#define WM_LIN8_H

typedef struct {  // offsets in bytes from the start, multiples of 128, 0 = not there
    int32_t k, n, mix;            // mix: tiles per Hadamard group, 16 or 32
    int32_t off_s;                // fp16 [k][2]: LayerNorm and this scale (one slab only)
    int32_t off_mu;               // fp16 [k][2] channel means
    int32_t off_tab;              // u32 [slabs][n / 32][128]: output tables, high byte then low byte: 32 scales, 32 biases
    int32_t off_col, off_bias;    // fp16 [n][2]; column factors are 64 times too large, the row ranges 64 times too small
    int32_t n_parts, rope, dh;    // as in wm_ext_t (wm-real.h), n_parts 0 = all columns to dst; post without & 8
    struct {
        int32_t c0, c1, src, post, nd, off_iw;
    } part[3];
    int32_t off_r;                // 4-bit weights, fixed range: fp16 [2][64]: 1 / step of the mixed inputs, their range / 64
    float   ks;                   // post & 32: what the scale tables hold besides 1 / rms (the attention's score scale x log2(e))
} l8_ext_t;
// post & 16 (with & 1): the norm's row factor 1 / rms is not applied here. The tiles of a column job are finished (rotated, transposed) without waiting for
// the other jobs of their rows; only the sums of squares wait. The factors leave behind the m rows of the part's output tensor, for the attention's
// matrix unit (fa-look.h): a 32 x 32 diagonal tile per row tile, or with & 32 a 256-byte output scale table per row tile (whole row blocks of them).
#define L8_MAX_OUT 12
#define L8_MAX_W   8   // weight buffers: 3 in turn, or one for every column job when all weights fit in fast memory (kept, read once)
#define L8_RING    16  // jobs on their way: more than output buffers
#define L8_MAX_G   64
#define L8_MAX_CT  512  // column tiles of the output
#define L8_ROW(a, c) ((c) / (2 * (a)->G) / (a)->ks * 2 * (a)->G + (c) % (2 * (a)->G))  // row tile of the input
#define L8_AT(e, f) ((const HVX_Vector *) ((const uint8_t *) (e) + (e)->f))

struct l8;
typedef struct {
    struct l8 * a;
    uint32_t    j;
} l8_job_t;
typedef struct l8 {
    struct htp_context * ctx;
    const l8_ext_t *     e;
    uint32_t             G, K, ks, cnt, nct, n_rt, n_jobs, n_t, n_out, nwb, n_res, nw, gm, gp;  // gm units of row means, gp pieces per job for the vector threads, G groups of 64 rows per row block, K input tiles per slab, nct column tiles per chunk
    int                  act;
    bool                 b4, fr, lean;             // 4-bit weights; one range for all input rows (always with b4); the vector threads only convert and multiply by the column factor
    int                  probe;
    float                eps;
    const uint8_t *      x;
    size_t               x_row;                    // bytes from row tile to row tile
    uint8_t *            in[2], * w[L8_MAX_W], * out[L8_MAX_OUT], * res[L8_MAX_OUT], * tmp;
    HVX_Vector *         rs[3], * acc;             // row ranges by stream: a stream's output tiles are finished before the third one after it starts
    HVX_Vector *         acc_m;                    // row means: sums of the slabs before; their ranges are at rs[G x 32], 2 vectors per row tile (rows 0, 1 and 2, 3 alternate)
    const uint32_t *     tab;
    uint8_t              part[L8_MAX_CT];          // of every column job
    uint32_t             j0[3], ju[3];             // a part's first column job; column jobs whose tiles must all be there before its rows can be finished (norm)
    HVX_Vector *         rope[2];                  // tables of the row blocks, by parity
    uint8_t *            to[3];                    // a part's output
    HVX_Vector *         sq[3];                    // post & 16: sums of squares [block parity][column job of the unit][row tile][4], L8_SQ
    uint8_t *            fac[3][2];                // and the factors of a row block, by parity: diagonal tiles or scale tables
    atomic_uint          fin[3][2];                // row groups of that block whose factors are there
    atomic_uint          unit[L8_RING][L8_MAX_G];        // tiles there, by the unit's first job
    l8_job_t             job[L8_RING];
    atomic_uint          next_in, next_out, prog, ready[2][2 * L8_MAX_G], done[L8_RING];
    const uint8_t *      rd;                       // with slabs: the residual, fetched by the vector threads
    atomic_uint          st_job[L8_RING], r_job[16];  // with slabs: job + 1 whose result is stored / whose residual is in its buffer
} l8_t;

// ---- input rows ----
// Mean and 1 / standard deviation of the rows of one row tile, a vector per row pair (rows alternate in the lanes, all columns the same)
static __attribute__((noinline)) void l8_stats(const HVX_Vector * t, uint32_t K, float eps, HVX_Vector * mean, HVX_Vector * rstd) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), inv = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) (32 * K))), e = hvx_vec_splat_f32(eps), zero = Q6_V_vzero();
    for (uint32_t j = 0; j < 16; j += 4) {
        HVX_Vector s[8], m[8];
#pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            s[i] = m[i] = zero;
        }
        for (uint32_t c = 0; c < K; ++c) {  // one tile at a time: with two the compiler kept some of the sums on the stack, and a qf32 number whose
            const HVX_Vector * x = t + c * 16 + j;  // mantissa is 0 does not survive that on the chip (whole rows wrong or inf; the simulator is fine)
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
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            mean[j + i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(m[2 * i + 1], zero), Q6_Vqf32_vadd_VsfVsf(m[2 * i], zero)));
            rstd[j + i] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(s[2 * i + 1], zero), Q6_Vqf32_vadd_VsfVsf(s[2 * i], zero)));
        }
    }
}

// Hadamard steps over tiles c, c + d, c + 2d, c + 3d of one row tile. sc: the rows are normalised (mean, rstd) and scaled first; mu: subtracted first;
// mx: largest magnitude per row pair
// The mean of 8 rows leaves them and goes to tm, the same in both lanes of a column
static __attribute__((always_inline)) inline void l8_take_mean(HVX_Vector * v, HVX_Vector * tm) {
    const HVX_Vector a = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v[0], v[1]), Q6_Vqf16_vadd_VhfVhf(v[2], v[3])));
    const HVX_Vector m = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vshuffe_VhVh(a, a), Q6_Vh_vshuffo_VhVh(a, a)), Q6_Vh_vsplat_R(0x3000)));  // 1 / 8
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        v[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(v[i], m));
    }
    *tm = m;
}

static __attribute__((always_inline)) inline void l8_mix4(HVX_Vector * x, uint32_t K, uint32_t d, const HVX_Vector * mean, const HVX_Vector * rstd, const HVX_Vector * sc,
                                                          const HVX_Vector * mu, HVX_Vector * mx, HVX_Vector * tm) {
    for (uint32_t c = 0; c < K; ++c) {
        if (c / d % 4) {
            continue;
        }
        for (uint32_t j = 0; j < 16; j += 4) {
            HVX_Vector * p[4] = { x + c * 16 + j, x + (c + d) * 16 + j, x + (c + 2 * d) * 16 + j, x + (c + 3 * d) * 16 + j };
            HVX_Vector   v[4][4];
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; ++q) {
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    v[q][i] = p[q][i];
                }
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                HVX_Vector s0, d0, s1, d1;
                if (mu) {
                    HVX_Vector u[4];
#pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        u[q] = !sc ? Q6_Vqf16_vsub_VhfVhf(v[q][i], mu[c + q * d]) :
                                     Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(v[q][i], mean[j + i]), rstd[j + i]), sc[c + q * d]), mu[c + q * d]);
                    }
                    s0 = Q6_Vqf16_vadd_Vqf16Vqf16(u[0], u[1]), d0 = Q6_Vqf16_vsub_Vqf16Vqf16(u[0], u[1]), s1 = Q6_Vqf16_vadd_Vqf16Vqf16(u[2], u[3]), d1 = Q6_Vqf16_vsub_Vqf16Vqf16(u[2], u[3]);
                } else {
                    s0 = Q6_Vqf16_vadd_VhfVhf(v[0][i], v[1][i]), d0 = Q6_Vqf16_vsub_VhfVhf(v[0][i], v[1][i]);
                    s1 = Q6_Vqf16_vadd_VhfVhf(v[2][i], v[3][i]), d1 = Q6_Vqf16_vsub_VhfVhf(v[2][i], v[3][i]);
                }
                v[0][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(s0, s1)), v[1][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(d0, d1));
                v[2][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(s0, s1)), v[3][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(d0, d1));
            }
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; ++q) {
                if (tm) {
                    l8_take_mean(v[q], tm + (c + q * d) * 4 + j / 4);
                }
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if (mx) {
                    const HVX_Vector m = Q6_Vh_vmax_VhVh(Q6_Vhf_vabs_Vhf(v[0][i]), Q6_Vhf_vabs_Vhf(v[1][i]));
                    mx[j + i] = Q6_Vh_vmax_VhVh(mx[j + i], Q6_Vh_vmax_VhVh(m, Q6_Vh_vmax_VhVh(Q6_Vhf_vabs_Vhf(v[2][i]), Q6_Vhf_vabs_Vhf(v[3][i]))));
                }
            }
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; ++q) {
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    p[q][i] = v[q][i];
                }
            }
        }
    }
}
static __attribute__((noinline)) void l8_mix_norm(HVX_Vector * x, uint32_t K, const HVX_Vector * mean, const HVX_Vector * rstd, const HVX_Vector * sc, const HVX_Vector * mu) {
    l8_mix4(x, K, 1, mean, rstd, sc, mu, NULL, NULL);
}
static __attribute__((noinline)) void l8_mix_mu(HVX_Vector * x, uint32_t K, const HVX_Vector * mu) {
    l8_mix4(x, K, 1, NULL, NULL, NULL, mu, NULL, NULL);
}
// tm [K][4]: the means of every 8 rows leave them
static __attribute__((noinline)) void l8_mix_norm_mean(HVX_Vector * x, uint32_t K, const HVX_Vector * mean, const HVX_Vector * rstd, const HVX_Vector * sc, const HVX_Vector * mu, HVX_Vector * tm) {
    l8_mix4(x, K, 1, mean, rstd, sc, mu, NULL, tm);
}
static __attribute__((noinline)) void l8_mix_mu_mean(HVX_Vector * x, uint32_t K, const HVX_Vector * mu, HVX_Vector * tm) {
    l8_mix4(x, K, 1, NULL, NULL, NULL, mu, NULL, tm);
}
static __attribute__((noinline)) void l8_mix_max(HVX_Vector * x, uint32_t K, HVX_Vector * mx) {
    l8_mix4(x, K, 4, NULL, NULL, NULL, NULL, mx, NULL);
}

// The steps over 4, 8 (R = 4) and 16 tiles (R = 8) in one go, V vectors per tile, with the largest magnitudes of every vector. tm [K][4] (or NULL): the input instead
// of x, row means; two of them become one vector with a row in every other lane
static __attribute__((always_inline)) inline void l8_mix_far(HVX_Vector * x, const uint32_t V, uint32_t K, const int R, HVX_Vector * mx, const HVX_Vector * tm) {
    for (uint32_t c = 0; c < K; ++c) {
        if (c / 4 % R) {
            continue;
        }
        for (uint32_t j = 0; j < V; j += 2) {
            HVX_Vector v[8][2];
#pragma clang loop unroll(full)
            for (int q = 0; q < R; ++q) {
#pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    const HVX_Vector * m = tm + (c + 4 * q) * 4 + 2 * i;
                    v[q][i] = tm ? Q6_Vh_vshuffe_VhVh(m[1], m[0]) : x[(c + 4 * q) * V + j + i];
                }
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                HVX_Vector s[8], m = mx[j + i];
#pragma clang loop unroll(full)
                for (int q = 0; q < R; q += 4) {
                    const HVX_Vector s0 = Q6_Vqf16_vadd_VhfVhf(v[q][i], v[q + 1][i]), d0 = Q6_Vqf16_vsub_VhfVhf(v[q][i], v[q + 1][i]);
                    const HVX_Vector s1 = Q6_Vqf16_vadd_VhfVhf(v[q + 2][i], v[q + 3][i]), d1 = Q6_Vqf16_vsub_VhfVhf(v[q + 2][i], v[q + 3][i]);
                    s[q] = Q6_Vqf16_vadd_Vqf16Vqf16(s0, s1), s[q + 1] = Q6_Vqf16_vadd_Vqf16Vqf16(d0, d1);
                    s[q + 2] = Q6_Vqf16_vsub_Vqf16Vqf16(s0, s1), s[q + 3] = Q6_Vqf16_vsub_Vqf16Vqf16(d0, d1);
                }
#pragma clang loop unroll(full)
                for (int q = 0; q < R; ++q) {
                    v[q][i] = Q6_Vhf_equals_Vqf16(R == 4 ? s[q] : q < 4 ? Q6_Vqf16_vadd_Vqf16Vqf16(s[q], s[q + 4]) : Q6_Vqf16_vsub_Vqf16Vqf16(s[q - 4], s[q]));
                    m       = Q6_Vh_vmax_VhVh(m, Q6_Vhf_vabs_Vhf(v[q][i]));
                }
                mx[j + i] = m;
            }
#pragma clang loop unroll(full)
            for (int q = 0; q < R; ++q) {
#pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    x[(c + 4 * q) * V + j + i] = v[q][i];
                }
            }
        }
    }
}
static __attribute__((noinline)) void l8_mix8_max(HVX_Vector * x, uint32_t K, HVX_Vector * mx) {
    l8_mix_far(x, 16, K, 8, mx, NULL);
}

// mx -> the row ranges (every lane of a row the same) and 127 / range
static __attribute__((noinline)) void l8_range(HVX_Vector * mx, HVX_Vector * inv, int n) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00), c127 = hvx_vec_splat_f32(127.0f);
    for (int j = 0; j < n; ++j) {
        HVX_Vector m = Q6_Vh_vmax_VhVh(mx[j], Q6_Vh_vsplat_R(0x1c00));  // not below 2^-8
        for (int r = 64; r >= 4; r /= 2) {
            m = Q6_Vh_vmax_VhVh(m, Q6_V_vror_VR(m, r));
        }
        const HVX_VectorPair p  = Q6_Wqf32_vmpy_VhfVhf(m, one);
        const HVX_Vector     lo = hvx_vec_inverse_f32(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p))), hi = hvx_vec_inverse_f32(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)));
        mx[j]  = Q6_Vh_vsub_VhVh(m, Q6_Vh_vsplat_R(6 << 10));  // / 64
        inv[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(hi, c127), Q6_Vqf32_vmpy_VsfVsf(lo, c127)));
    }
}

// fp16 row tile h (0, 1) of a group -> its half of the u8 tiles; adding 1664 leaves the rounded value + 128 in the low byte.
// Bytes 4c + 0 .. 3 of a tile vector are rows 0, 2, 1, 3 of its four, l8_tile takes them apart the same way.
// tm [K][2] (or NULL): what the rounded row means lack goes back into the rows
static __attribute__((always_inline)) inline void l8_quant(const HVX_Vector * x, uint32_t K, const HVX_Vector * inv, uint8_t * out, uint32_t h, const HVX_Vector * tm) {
    const HVX_Vector magic = Q6_Vh_vsplat_R(0x6680);
    for (uint32_t c = 0; c < K; ++c) {
        HVX_Vector * o = (HVX_Vector *) (out + (size_t) c * WM_TILE) + h * 8;
        for (uint32_t j = 0; j < 16; j += 4) {
            HVX_Vector q[4], d = magic;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                q[i] = x[c * 16 + j + i];
            }
            if (tm) {
                d = tm[c * 2 + j / 8];
                d = j & 4 ? Q6_Vh_vshuffo_VhVh(d, d) : Q6_Vh_vshuffe_VhVh(d, d);
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                q[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(tm ? Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(q[i], d), inv[j + i]) : Q6_Vqf16_vmpy_VhfVhf(q[i], inv[j + i]), magic));
            }
            o[j / 2] = Q6_Vb_vshuffe_VbVb(q[1], q[0]), o[j / 2 + 1] = Q6_Vb_vshuffe_VbVb(q[3], q[2]);
        }
    }
}

static __attribute__((noinline)) void l8_quant_all(const HVX_Vector * x, uint32_t K, const HVX_Vector * inv, uint8_t * out, uint32_t h, const HVX_Vector * tm) {
    (void) tm;
    l8_quant(x, K, inv, out, h, NULL);
}
static __attribute__((noinline)) void l8_quant_rest(const HVX_Vector * x, uint32_t K, const HVX_Vector * inv, uint8_t * out, uint32_t h, const HVX_Vector * tm) {
    l8_quant(x, K, inv, out, h, tm);
}

// The 4 row means of a row tile as the first mixing step left them -> mixed over the far tiles like the rows, and rounded to u8 rows: out = the row tile's vector in the first tile of
// its unit of means, rng [2] = their ranges. rest [K][2] = what their rounding left over; the ranges mx of the rows grow by it
static __attribute__((noinline)) void l8_mean(const HVX_Vector * tm, HVX_Vector * rest, uint32_t K, uint32_t mix, uint8_t * out, HVX_Vector * rng, HVX_Vector * mx) {
    const HVX_Vector magic = Q6_Vh_vsplat_R(0x6680), k = Q6_Vh_vsplat_R(0x3808), k2 = Q6_Vh_vsplat_R(0x388f);  // 64 / 127, 0.57
    HVX_Vector       inv[2], r[2] = { Q6_V_vzero(), Q6_V_vzero() };
    if (mix == 32) {
        l8_mix_far(rest, 2, K, 8, r, tm);
    } else {
        l8_mix_far(rest, 2, K, 4, r, tm);
    }
    l8_range(r, inv, 2);
    const HVX_Vector i0 = inv[0], i1 = inv[1], s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r[0], k)), s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(r[1], k));  // steps
    rng[0] = r[0], rng[1] = r[1];
    for (int j = 0; j < 16; ++j) {
        const HVX_Vector t = j < 8 ? s0 : s1, e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(j & 4 ? Q6_Vh_vshuffo_VhVh(t, t) : Q6_Vh_vshuffe_VhVh(t, t), k2));
        mx[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(mx[j], e));
    }
    for (uint32_t c = 0; c < K; ++c, rest += 2) {
        const HVX_Vector m0 = rest[0], m1 = rest[1];
        const HVX_Vector h0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(m0, i0), magic)), h1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(m1, i1), magic));
        // the codes as whole numbers from the bits, not as h - magic: that qf16 difference is not normalised and a product with it keeps only a few bits
        // (the compiler leaves out a conversion to hf in between)
        const HVX_Vector q0 = Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(h0, magic)), q1 = Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(h1, magic));
        rest[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(m0, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(q0, s0))));
        rest[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(m1, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(q1, s1))));
        *(HVX_Vector *) (out + (size_t) c * WM_TILE) = Q6_Vb_vshuffe_VbVb(h1, h0);
    }
}

// ---- 4-bit weights, also for wm-mlp4.h ----
static __attribute__((noinline)) void m4_mul(uint32_t x, uint32_t w, uint32_t K) {
    __builtin_assume(K > 0);
    Q6_mxclracc();
    for (uint32_t k = 0, n; k < K; k += n) {
        n = hex_smin(K - k, 32);
        Q6_activation_ub_mxmem_RR_deep(x + k * 2048, n * 2048 - 1);
        Q6_weight_n_mxmem_RR_2x(w + k * 1024, n * 1024 - 1);
    }
}
static __attribute__((noinline)) void m4_bias(const uint32_t * t, uint32_t n) {  // sets 0 .. n - 1 of the output converter
    Q6_bias_mxmem2_A((void *) t);
    Q6_bias_mxmem2_A((void *) ((uint32_t) (t + 64) | 1));
    if (n > 2) {
        Q6_bias_mxmem2_A((void *) ((uint32_t) (t + 128) | 2));
        Q6_bias_mxmem2_A((void *) ((uint32_t) (t + 192) | 3));
    }
}
// operand of the conversions: bit 0 = keep the sums, bit 1 = no clipping at 0 (low bytes), bits 12, 13 = set
static __attribute__((noinline)) void m4_store8(uint32_t o) {
    Q6_cvt_ub_acc_R_sc0(1);
    __builtin_HEXAGON_M8_mxmem_deep((void *) o, 0);
    Q6_cvt_ub_acc_R_sc1(1 | 1 << 12);
    __builtin_HEXAGON_M8_mxmem_deep((void *) (o + 2048), 0);
}
static __attribute__((noinline)) void m4_store16(uint32_t o, uint32_t lo) {  // high bytes of both column tiles, the low bytes lo bytes further
    Q6_cvt_ub_acc_R_sc0(1);
    __builtin_HEXAGON_M8_mxmem_deep((void *) o, 0);
    Q6_cvt_ub_acc_R_sc0(3 | 1 << 12);
    __builtin_HEXAGON_M8_mxmem_deep((void *) (o + lo), 0);
    Q6_cvt_ub_acc_R_sc1(1 | 2 << 12);
    __builtin_HEXAGON_M8_mxmem_deep((void *) (o + 2048), 0);
    Q6_cvt_ub_acc_R_sc1(3 | 3 << 12);
    __builtin_HEXAGON_M8_mxmem_deep((void *) (o + lo + 2048), 0);
}

// The far Hadamard step (tiles c, c + 4, c + 8, c + 12) of row tile h (0, 1) of a group and its u8 half tiles; clipped, zero = 128; scale: 1 / step
static __attribute__((noinline)) void m4_mix_quant(const HVX_Vector * x, uint32_t K, uint8_t * out, uint32_t h, HVX_Vector scale) {
    const HVX_Vector zero = Q6_Vh_vsplat_R(128);
    for (uint32_t c = 0; c < K; ++c) {
        if (c / 4 % 4) {
            continue;
        }
        for (uint32_t j = 0; j < 16; j += 2) {
            HVX_Vector v[4][2];
#pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const HVX_Vector a = x[c * 16 + j + i], b = x[(c + 4) * 16 + j + i], d = x[(c + 8) * 16 + j + i], e = x[(c + 12) * 16 + j + i];
                const HVX_Vector s0 = Q6_Vqf16_vadd_VhfVhf(a, b), d0 = Q6_Vqf16_vsub_VhfVhf(a, b), s1 = Q6_Vqf16_vadd_VhfVhf(d, e), d1 = Q6_Vqf16_vsub_VhfVhf(d, e);
                v[0][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_Vqf16Vqf16(s0, s1), scale)), v[1][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_Vqf16Vqf16(d0, d1), scale));
                v[2][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_Vqf16Vqf16(s0, s1), scale)), v[3][i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_Vqf16Vqf16(d0, d1), scale));
            }
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; ++q) {
                ((HVX_Vector *) (out + (size_t) (c + 4 * q) * WM_TILE))[h * 8 + j / 2] =
                    Q6_Vub_vsat_VhVh(Q6_Vh_vadd_VhVh(Q6_Vh_vcvt_Vhf(v[q][1]), zero), Q6_Vh_vadd_VhVh(Q6_Vh_vcvt_Vhf(v[q][0]), zero));  // rows 0, 2, 1, 3 of four in bytes, as m4_tile reads them
            }
        }
    }
}

// Row tile c of the op (streams one after the other, 2 G each), whose rows are in x, to its half of the u8 tiles
static __attribute__((noinline)) void l8_in(l8_t * a, uint32_t c, HVX_Vector * y, HVX_Vector * tm) {
    const uint64_t     t0 = hex_get_cycles();
    const uint32_t     t = c / (2 * a->G), h = c % (2 * a->G), s = t % a->ks;
    HVX_Vector *       mx = a->rs[t % 3] + (size_t) h * 16;
    const HVX_Vector * mu = L8_AT(a->e, off_mu) + s * a->K;
    HVX_Vector         inv[16], rstd[16];
    if (a->fr && L8_ROW(a, c) < a->n_rt) {
        const HVX_Vector * rg = L8_AT(a->e, off_r);
        for (int j = 0; j < 16; ++j) {
            mx[j] = rg[1];
        }
        if (a->e->off_s) {
            l8_stats(y, a->K, a->eps, inv, rstd);
            l8_mix_norm(y, a->K, inv, rstd, L8_AT(a->e, off_s), mu);
        } else {
            l8_mix_mu(y, a->K, mu);
        }
        m4_mix_quant(y, a->K, a->in[t % 2] + (size_t) (h / 2) * a->K * WM_TILE, h % 2, rg[0]);
    } else if (L8_ROW(a, c) < a->n_rt) {
        for (int j = 0; j < 16; ++j) {
            mx[j] = Q6_V_vzero();
        }
        if (a->e->off_s) {
            l8_stats(y, a->K, a->eps, inv, rstd);
        }
        if (a->e->off_s && a->gm) {
            l8_mix_norm_mean(y, a->K, inv, rstd, L8_AT(a->e, off_s), mu, tm);
        } else if (a->e->off_s) {
            l8_mix_norm(y, a->K, inv, rstd, L8_AT(a->e, off_s), mu);
        } else if (a->gm) {
            l8_mix_mu_mean(y, a->K, mu, tm);
        } else {
            l8_mix_mu(y, a->K, mu);
        }
        (a->e->mix == 32 ? l8_mix8_max : l8_mix_max)(y, a->K, mx);
        if (a->gm) {
            l8_mean(tm, tm + (size_t) a->K * 4, a->K, a->e->mix, a->in[t % 2] + (size_t) (a->G + h / 16) * a->K * WM_TILE + h % 16 * 128, a->rs[t % 3] + (size_t) a->G * 32 + 2 * h, mx);
        }
        l8_range(mx, inv, 16);
        (a->gm ? l8_quant_rest : l8_quant_all)(y, a->K, inv, a->in[t % 2] + (size_t) (h / 2) * a->K * WM_TILE, h % 2, tm + (size_t) a->K * 4);
    }
    atomic_store(&a->ready[t % 2][h], t + 1);
    g_wm_ph[0] += hex_get_cycles() - t0;
}

// ---- products ----
// One row group times one column chunk; block counts from memory, or the compiler does not finish
static __attribute__((noinline)) void l8_group(uint32_t in, uint32_t w, uint32_t hi, uint32_t lo_off, const uint32_t * tab, uint32_t nct, uint32_t K) {
    __builtin_assume(nct > 0);
    __builtin_assume(K > 0);
    for (uint32_t c = 0; c < nct; ++c, hi += 2048, tab += 128) {
        Q6_bias_mxmem2_A((void *) tab);
        Q6_mxclracc();
        uint32_t x = in;
        for (uint32_t k = 0, n; k < K; k += n) {
            n = hex_smin(K - k, 32);
            Q6_activation_ub_mxmem_RR_deep(x, n * 2048 - 1);
            Q6_weight_b_mxmem_RR(w, n * 1024 - 1);
            x += n * 2048, w += n * 1024;
        }
        Q6_mxmem_AR_after_retain_sat_ub((void *) hi, 0);
        Q6_bias_mxmem2_A((void *) (tab + 64));
        Q6_mxmem_AR_after_ub((void *) (hi + lo_off), 0);
    }
}

// The same with 4-bit weights, two column tiles at a time
static __attribute__((noinline)) void l8_group4(uint32_t in, uint32_t w, uint32_t hi, uint32_t lo_off, const uint32_t * tab, uint32_t nct, uint32_t K) {
    __builtin_assume(nct > 0);
    for (uint32_t c = 0; c < nct; c += 2, hi += 4096, tab += 256, w += K * 1024) {
        m4_bias(tab, 4);
        m4_mul(in, w, K);
        m4_store16(hi, lo_off);
    }
}

// The products of the row means for the columns of job j; returns the last tile written
static __attribute__((noinline)) uint32_t l8_means(const l8_t * a, uint32_t t, uint32_t w, uint32_t o, const uint32_t * tab) {
    uint32_t last = o;
    for (uint32_t u = 0; u < a->gm && t / a->ks * 2 * a->G + 16 * u < a->n_rt; ++u) {
        const uint32_t hi = o + 2 * (a->G + u) * a->nct * 2048;
        l8_group((uint32_t) a->in[t % 2] + (a->G + u) * a->K * 2048, w, hi, a->nct * 2048, tab, a->nct, a->K);
        last = hi + (2 * a->nct - 1) * 2048;
    }
    return last;
}

static uint64_t l8_end, l8_idle[3];  // probe 32: when the matrix unit's last job ended; its idle time before a stream's first job, a job of a last slab, any other job

static void __attribute__((noinline)) l8_job(void * data) {
    const l8_job_t * q  = (const l8_job_t *) data;
    l8_t *           a  = q->a;
    const uint32_t   j  = q->j, t = j / a->cnt, i = j % a->cnt, G = a->G, K = a->K, nct = a->nct;
    const uint64_t   t0 = hex_get_cycles();
    l8_idle[!i ? 0 : t % a->ks == a->ks - 1 ? 1 : 2] += l8_end ? t0 - l8_end : 0;
    const uint32_t   w = (uint32_t) a->w[j % a->nwb], o = (uint32_t) a->out[j % a->n_out];
    const uint32_t * tab = a->tab + (size_t) (t % a->ks * a->cnt + i) * nct * 128;
    uint32_t prev = 0, last = o;
    // Output tiles need the row means: they go first when all rows of the stream are there, or else last, and the vector threads hear of the whole job then.
    // Slabs before the last one only add up: there the means are a piece of their own at the end
    const bool sum = a->gp > G && t % a->ks + 1 < a->ks;
    bool       now = true;
    for (uint32_t h = 0; a->gm && !sum && h < 2 * G; ++h) {
        now &= atomic_load(&a->ready[t % 2][h]) == t + 1;
    }
    if (a->gm && now && !sum) {
        l8_means(a, t, w, o, tab);
    }
    for (uint32_t g = 0; g < G; ++g) {
        if (2 * (t / a->ks * G + g) < a->n_rt) {
            const uint64_t t1 = hex_get_cycles();
            while (atomic_load(&a->ready[t % 2][2 * g]) != t + 1 || atomic_load(&a->ready[t % 2][2 * g + 1]) != t + 1) {
                hex_pause();
            }
            g_wm_ph[5] += hex_get_cycles() - t1;
            const uint32_t hi = o + 2 * g * nct * 2048;
            (a->b4 ? l8_group4 : l8_group)((uint32_t) a->in[t % 2] + g * K * 2048, w, hi, nct * 2048, tab, nct, K);
            last = hi + (2 * nct - 1) * 2048;
        }
        if (!now) {
            continue;
        }
        // The vector threads hear of a group one group later: reading its last tile makes sure that the store is through, and right behind the
        // store that read would stall the matrix unit
        if (g + 1 == G) {
            (void) *(volatile uint8_t *) last;
            atomic_store(&a->prog, j * a->gp + (sum ? G : a->gp));
        } else if (prev) {
            (void) *(volatile uint8_t *) prev;
            atomic_store(&a->prog, j * a->gp + g);
        }
        prev = last;
    }
    if (!now || sum) {
        (void) *(volatile uint8_t *) l8_means(a, t, w, o, tab);
        atomic_store(&a->prog, (j + 1) * a->gp);
    }
    l8_end = hex_get_cycles();
    g_wm_ph[1] += l8_end - t0;
}

// ---- output tiles ----
// 32 rows of an output tile from the halves hi, lo (8 vectors each) of its two byte tiles; mv: one bias for every 8 rows (row means) in place of bias, or NULL; acc: sums of the slabs before or NULL; res or NULL
static __attribute__((always_inline)) inline void l8_tile(HVX_Vector * d, const HVX_Vector * hi, const HVX_Vector * lo, const HVX_Vector * rs, HVX_Vector col, const HVX_Vector bias, const HVX_Vector * mv,
                                                          const HVX_Vector * acc, const HVX_Vector * res, const bool gelu, const bool lean) {
    const HVX_Vector sign = Q6_Vh_vsplat_R(0x8000);
    HVX_Vector       cv[7], mag = sign, cu = sign, cs = sign;
    if (gelu) {
        // degree 6, fitted to the inputs of nine layers: 7e-4 of the output, the 8-bit products leave 8e-3
        static const wm_act_t gelu6 = { 0x4280, 0x38ec, { 0xad6a, 0x3260, 0xade3, 0xb215, 0x3397, 0xa140, 0xabdf } };
        const wm_act_t *      c     = &gelu6;
        mag = Q6_Vh_vsplat_R(0x7fff), cu = Q6_Vh_vsplat_R(c->u), cs = Q6_Vh_vsplat_R(c->scale);
#pragma clang loop unroll(full)
        for (int k = 0; k < 7; ++k) {
            cv[k] = Q6_Vh_vsplat_R(c->c[k]);
        }
    }
    for (int j = 0; j < 16; j += 4) {
        const HVX_Vector h0 = hi[j / 2], h1 = hi[j / 2 + 1], l0 = lo[j / 2], l1 = lo[j / 2 + 1];
        HVX_Vector       y[4] = { Q6_Vb_vshuffe_VbVb(h0, l0), Q6_Vb_vshuffo_VbVb(h0, l0), Q6_Vb_vshuffe_VbVb(h1, l1), Q6_Vb_vshuffo_VbVb(h1, l1) };
        const HVX_Vector b = mv ? mv[j / 4] : bias;
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            HVX_Vector q = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(y[i], sign)), lean ? col : rs[j + i]);
            if (acc) {
                q = Q6_Vqf16_vadd_Vqf16Vhf(q, acc[j + i]);
            }
            if (!lean) {
                q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(q, col), b);
            }
            if (res) {
                q = Q6_Vqf16_vadd_Vqf16Vhf(q, res[j + i]);
            }
            y[i] = Q6_Vhf_equals_Vqf16(q);
        }
        if (gelu) {
            wm_act_vec4(d + j, y, cv, 6, mag, cu, cs);
        } else {
            d[j] = y[0], d[j + 1] = y[1], d[j + 2] = y[2], d[j + 3] = y[3];
        }
    }
}

// The same for all nct column tiles of a slab that is not the last one, without column factor and bias: the four row ranges stay in registers
static __attribute__((always_inline)) inline void l8_part(HVX_Vector * d, const HVX_Vector * hi, const HVX_Vector * lo, const HVX_Vector * rs, uint32_t nct, const bool add) {
    const HVX_Vector sign = Q6_Vh_vsplat_R(0x8000);
    for (int j = 0; j < 16; j += 4) {
        const HVX_Vector r0 = rs[j], r1 = rs[j + 1], r2 = rs[j + 2], r3 = rs[j + 3];
        for (uint32_t c = 0; c < nct; ++c) {
            HVX_Vector *     o  = d + c * 16 + j;
            const HVX_Vector h0 = hi[c * 16 + j / 2], h1 = hi[c * 16 + j / 2 + 1], l0 = lo[c * 16 + j / 2], l1 = lo[c * 16 + j / 2 + 1];
            HVX_Vector       q0 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_Vb_vshuffe_VbVb(h0, l0), sign)), r0);
            HVX_Vector       q1 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_Vb_vshuffo_VbVb(h0, l0), sign)), r1);
            HVX_Vector       q2 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_Vb_vshuffe_VbVb(h1, l1), sign)), r2);
            HVX_Vector       q3 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_Vb_vshuffo_VbVb(h1, l1), sign)), r3);
            if (add) {
                const HVX_Vector a0 = o[0], a1 = o[1], a2 = o[2], a3 = o[3];
                q0 = Q6_Vqf16_vadd_Vqf16Vhf(q0, a0), q1 = Q6_Vqf16_vadd_Vqf16Vhf(q1, a1), q2 = Q6_Vqf16_vadd_Vqf16Vhf(q2, a2), q3 = Q6_Vqf16_vadd_Vqf16Vhf(q3, a3);
            }
            o[0] = Q6_Vhf_equals_Vqf16(q0), o[1] = Q6_Vhf_equals_Vqf16(q1), o[2] = Q6_Vhf_equals_Vqf16(q2), o[3] = Q6_Vhf_equals_Vqf16(q3);
        }
    }
}

// Norm, rotary embedding, transposed tiles of the two row tiles of group g: the tiles of the unit that starts with job f, part q
static __attribute__((noinline)) void l8_post(l8_t * a, uint32_t f, uint32_t g, uint32_t r0, uint32_t q) {
    const l8_ext_t * e = a->e;
    const int32_t    post = e->n_parts ? e->part[q].post : 0;
    if (!post) {
        return;
    }
    const uint32_t     n_ct = a->ju[q] * a->nct, ndt = e->part[q].nd / 32, dht = e->dh / 32, c0 = (f % a->cnt - a->j0[q]) * a->nct;
    const HVX_Vector * iw = e->part[q].off_iw ? L8_AT(e, part[q].off_iw) + c0 : NULL;
    for (uint32_t h = 0; h < 2 && r0 + h < a->n_rt; ++h) {
        HVX_Vector * t[L8_MAX_OUT * 64];
        for (uint32_t c = 0; c < n_ct; ++c) {
            t[c] = (HVX_Vector *) a->out[(f + c / a->nct) % a->n_out] + (size_t) ((2 * g + h) * a->nct + c % a->nct) * 16;
        }
        const HVX_Vector * rope = (post & 2) ? a->rope[f / a->cnt % 2] + (size_t) (2 * g + h) * 2 * dht * 16 : NULL;
        for (uint32_t u = 0; (post & 1) && u < n_ct; u += ndt) {
            wm_norm_rope(t + u, ndt, iw ? iw + u : NULL, rope, dht);
        }
        for (uint32_t c = 0; (post & 4) && c < n_ct; c += 2) {
            wm_transpose_pair(t[c], t[c]);
        }
    }
}

#define L8_SQ(a, q, t, u, r) ((a)->sq[q] + ((size_t) (((t) % 2) * (a)->ju[q] + (u)) * 2 * (a)->G + (r)) * 4)
// post & 16, the tiles of job j alone, its two row tiles of group g: sums of squares, rotary embedding, transposed tiles
static __attribute__((noinline)) void l8_sq(l8_t * a, uint32_t j, uint32_t g, uint32_t r0, uint32_t q) {
    const l8_ext_t * e = a->e;
    const int32_t    post = e->part[q].post;
    const uint32_t   nct = a->nct, u = j % a->cnt - a->j0[q], c0 = u * nct, dht = e->dh / 32;  // the unit is the whole part
    const HVX_Vector * iw = e->part[q].off_iw ? L8_AT(e, part[q].off_iw) + c0 : NULL;
    for (uint32_t h = 0; h < 2 && r0 + h < a->n_rt; ++h) {
        HVX_Vector * t[64];
        for (uint32_t c = 0; c < nct; ++c) {
            t[c] = (HVX_Vector *) a->out[j % a->n_out] + (size_t) ((2 * g + h) * nct + c) * 16;
        }
        wm_sq_rope(t, nct, iw, (post & 2) ? a->rope[j / a->cnt % 2] + (size_t) (2 * g + h) * 2 * dht * 16 : NULL, dht, c0, L8_SQ(a, q, j / a->cnt, u, 2 * g + h));
        for (uint32_t c = 0; (post & 4) && c < nct; c += 2) {
            wm_transpose_pair(t[c], t[c]);
        }
    }
}

// post & 16, all column jobs of the unit that starts with job f have left their sums for row group g: the factors of its rows
static __attribute__((noinline)) void l8_fac(l8_t * a, uint32_t f, uint32_t g, uint32_t r0, uint32_t q) {
    const l8_ext_t * e   = a->e;
    const uint32_t   t   = f / a->cnt;
    const bool       tab = e->part[q].post & 32;
    const HVX_Vector inv = hvx_vec_inverse_f32(hvx_vec_splat_f32((float) e->part[q].nd)), eps = hvx_vec_splat_f32(1e-6f), ks = hvx_vec_splat_f32(tab ? e->ks : 1.0f);
    for (uint32_t h = 0; h < 2 && r0 + h < a->n_rt; ++h) {
        HVX_Vector * const to = (HVX_Vector *) (a->fac[q][t % 2] + (size_t) (2 * g + h) * (tab ? 256 : WM_TILE));
        uint16_t           f[32];  // of the tile's rows
        for (uint32_t v = 0; v < 4; ++v) {
            HVX_Vector s = L8_SQ(a, q, t, 0, 2 * g + h)[v];
            for (uint32_t u = 1; u < a->ju[q]; ++u) {
                s = Q6_Vsf_vadd_VsfVsf(s, L8_SQ(a, q, t, u, 2 * g + h)[v]);
            }
            const HVX_Vector r = Q6_Vqf32_vmpy_VsfVsf(hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s, inv), eps))), ks);
            uint16_t         hf[64] __attribute__((aligned(128)));
            *(HVX_Vector *) hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(r, r));
            for (uint32_t m = 0; m < 8; ++m) {
                f[8 * v + m] = hf[2 * (((m & 1) << 2) | (m & 2) | (m >> 2))];  // wm_sum8 leaves row m in the lanes of its bit-reversed number
            }
        }
        // whole vectors only: the transfer engine does not see what the core's own stores leave in the cache
        uint32_t w[32] __attribute__((aligned(128)));
        for (uint32_t v = 0; v < (tab ? 1 : 16); ++v) {
            for (uint32_t i = 0; i < 32; ++i) {
                w[i] = tab ? f[i] : 0;
            }
            if (!tab) {  // rows 2 v, 2 v + 1 of the diagonal tile: row i, depth i is lane 2 i + i % 2
                w[2 * v] = f[2 * v], w[2 * v + 1] = (uint32_t) f[2 * v + 1] << 16;
            }
            to[v] = *(const HVX_Vector *) w;
        }
        if (tab) {
            to[1] = Q6_V_vzero();
        }
    }
    atomic_fetch_add(&a->fin[q][t % 2], 1);
}

// What the matrix unit made of the row means, n row tiles from r of job j's row block, its nct column tiles, plus the sums d of the slabs before (add).
// col: x column factor + bias to v [n][nct][4], a bias for every 8 rows; or else back to d [column tile][row tile][2]
static __attribute__((noinline)) void l8_mean_out(const l8_t * a, uint32_t j, uint32_t r, uint32_t n, HVX_Vector * d, bool add, const HVX_Vector * col, const HVX_Vector * bias, HVX_Vector * v) {
    const uint32_t     nct = a->nct, G2 = 2 * a->G;
    const HVX_Vector * out = (const HVX_Vector *) a->out[j % a->n_out] + (size_t) G2 * nct * 16, * rm = a->rs[j / a->cnt % 3] + (size_t) a->G * 32, sign = Q6_Vh_vsplat_R(0x8000);
    for (uint32_t c = 0; c < nct; ++c) {
        const HVX_Vector cf = col ? col[c] : sign, bi = col ? bias[c] : sign;
        for (uint32_t h = r; h < r + n; ++h) {
            const HVX_Vector * hi = out + ((size_t) h / 16 * 2 * nct + c) * 16 + h % 16, y = hi[0], l = hi[(size_t) nct * 16];
            HVX_Vector         q0 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_Vb_vshuffe_VbVb(y, l), sign)), rm[2 * h]);
            HVX_Vector         q1 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_vxor_VV(Q6_Vb_vshuffo_VbVb(y, l), sign)), rm[2 * h + 1]);
            HVX_Vector *       s = d + ((size_t) c * G2 + h) * 2;
            if (add) {
                q0 = Q6_Vqf16_vadd_Vqf16Vhf(q0, s[0]), q1 = Q6_Vqf16_vadd_Vqf16Vhf(q1, s[1]);
            }
            if (!col) {
                s[0] = Q6_Vhf_equals_Vqf16(q0), s[1] = Q6_Vhf_equals_Vqf16(q1);
                continue;
            }
            HVX_Vector * o = v + ((size_t) (h - r) * nct + c) * 4;
            q0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(q0, cf)), q1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(q1, cf));
            o[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vshuffe_VhVh(q0, q0), bi)), o[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vshuffo_VhVh(q0, q0), bi));
            o[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vshuffe_VhVh(q1, q1), bi)), o[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vshuffo_VhVh(q1, q1), bi));
        }
    }
}

static __attribute__((noinline)) bool l8_out(l8_t * a, uint32_t p, HVX_Vector * tm) {
#define L8_RES(h) (a->n_res ? (const HVX_Vector *) a->res[j % a->n_res] + ((size_t) (2 * g + (h)) * nct + c) * 16 : NULL)
    const uint64_t t0 = hex_get_cycles();
    const uint32_t j = p / a->gp, g = p % a->gp, t = j / a->cnt, i = j % a->cnt, s = t % a->ks, r0 = 2 * (t / a->ks * a->G + g), nct = a->nct;
    HVX_Vector *   acc_m = a->ks > 1 ? a->acc_m + (size_t) i * nct * 2 * a->G * 2 : NULL;
    if (g == a->G) {  // slabs: the row means of the whole job
        if (s + 1 < a->ks) {
            l8_mean_out(a, j, 0, hex_smin(2 * a->G, a->n_rt - t / a->ks * 2 * a->G), acc_m, s > 0, NULL, NULL, NULL);
        }
    } else if (r0 < a->n_rt) {
        const HVX_Vector * col = L8_AT(a->e, off_col) + i * nct, * bias = L8_AT(a->e, off_bias) + i * nct, * rs = a->rs[t % 3] + (size_t) g * 32;
        HVX_Vector *       o   = (HVX_Vector *) a->out[j % a->n_out] + (size_t) 2 * g * nct * 16;
        if (a->gm && s + 1 == a->ks) {
            l8_mean_out(a, j, 2 * g, hex_smin(2, a->n_rt - r0), acc_m, a->ks > 1, col, bias, tm);
        }
        for (uint32_t h = 0; s + 1 < a->ks && h < 2 && r0 + h < a->n_rt; ++h) {
            HVX_Vector * d = a->acc + ((size_t) (2 * g + h) * nct + (size_t) i * nct * 2 * a->G) * 16;
            if (s) {
                l8_part(d, o + 8 * h, o + (size_t) nct * 16 + 8 * h, rs + 16 * h, nct, true);
            } else {
                l8_part(d, o + 8 * h, o + (size_t) nct * 16 + 8 * h, rs + 16 * h, nct, false);
            }
        }
        for (uint32_t c = 0; s + 1 == a->ks && c < nct && !(a->probe & 2); ++c) {
            HVX_Vector * X = o + c * 16, * Y = X + (size_t) nct * 16;
            for (uint32_t h = 0; a->ks > 1 && h < 2 && r0 + h < a->n_rt; ++h) {
                HVX_Vector *       d   = a->acc + ((size_t) (2 * g + h) * nct + (size_t) i * nct * 2 * a->G + c) * 16;
                const HVX_Vector * res = L8_RES(h);
                if (a->gm) {
                    l8_tile(d, X + 8 * h, Y + 8 * h, rs + 16 * h, col[c], bias[c], tm + (h * nct + c) * 4, d, res, false, false);
                } else {
                    l8_tile(d, X + 8 * h, Y + 8 * h, rs + 16 * h, col[c], bias[c], NULL, d, res, false, false);
                }
            }
            if (a->ks > 1) {
                continue;
            }
            HVX_Vector hi[16];  // in place: X is overwritten first; the second half of Y is read before it is written
            for (int v = 0; v < 16; v += 4) {
                hi[v] = X[v], hi[v + 1] = X[v + 1], hi[v + 2] = X[v + 2], hi[v + 3] = X[v + 3];
            }
            for (uint32_t h = 0; h < 2 && r0 + h < a->n_rt; ++h) {
#define L8_TILE(mv, res, gelu) l8_tile(h ? Y : X, hi + 8 * h, Y + 8 * h, rs + 16 * h, col[c], bias[c], mv, NULL, res, gelu, false)
                if (a->lean && a->act == 2) {
                    l8_tile(h ? Y : X, hi + 8 * h, Y + 8 * h, rs, col[c], bias[c], NULL, NULL, NULL, true, true);
                } else if (a->lean) {
                    l8_tile(h ? Y : X, hi + 8 * h, Y + 8 * h, rs, col[c], bias[c], NULL, NULL, NULL, false, true);
                } else if (a->act == 2 && a->gm) {
                    L8_TILE(tm + (h * nct + c) * 4, NULL, true);
                } else if (a->act == 2) {
                    L8_TILE(NULL, NULL, true);
                } else if (a->n_res && a->gm) {
                    L8_TILE(tm + (h * nct + c) * 4, L8_RES(h), false);
                } else if (a->n_res) {
                    L8_TILE(NULL, L8_RES(h), false);
                } else if (a->gm) {
                    L8_TILE(tm + (h * nct + c) * 4, NULL, false);
                } else {
                    L8_TILE(NULL, NULL, false);
                }
#undef L8_TILE
            }
        }
    }
#undef L8_RES
    const uint32_t q = a->part[i], ju = a->ju[q];
    bool           fin = false;
    if (a->sq[q]) {
        if (g < a->G && r0 < a->n_rt) {
            const uint32_t f = j - (i - a->j0[q]) % ju;
            l8_sq(a, j, g, r0, q);
            if (atomic_fetch_add(&a->unit[f % L8_RING][g], 1) + 1 == ju) {
                atomic_store(&a->unit[f % L8_RING][g], 0);
                l8_fac(a, f, g, r0, q);
            }
        }
        atomic_fetch_add(&a->done[j % L8_RING], 1);
    } else if (ju == 1) {
        if (!(a->probe & 3)) {
            l8_post(a, j, g, r0, q);
        }
        fin = atomic_fetch_add(&a->done[j % L8_RING], 1) + 1 == a->gp;
    } else {
        const uint32_t f = j - (i - a->j0[q]) % ju;
        if (atomic_fetch_add(&a->unit[f % L8_RING][g], 1) + 1 == ju) {  // the last tiles of these rows: this thread finishes them
            atomic_store(&a->unit[f % L8_RING][g], 0);
            if (!(a->probe & 3)) {
                l8_post(a, f, g, r0, q);
            }
            for (uint32_t u = 0; u < ju; ++u) {
                atomic_fetch_add(&a->done[(f + u) % L8_RING], 1);
            }
        }
    }
    g_wm_ph[6] += hex_get_cycles() - t0;
    return fin;  // the job's last piece (told for jobs whose tiles are finished piece by piece)
}

static __attribute__((noinline)) void l8_work(unsigned int n, unsigned int i, void * data) {
    l8_t *         a   = (l8_t *) data;
    const uint32_t P   = a->n_jobs * a->gp, C = a->n_t * 2 * a->G;
    const size_t   row = (size_t) a->K * WM_TILE;
    wm_dma_t       dq  = { a->ctx->dma[i], 0, 0 };
    HVX_Vector *   x[2] = { (HVX_Vector *) (a->tmp + (size_t) (i - 1) * 2 * row), (HVX_Vector *) (a->tmp + (size_t) (i - 1) * 2 * row + row) };
    uint32_t       own[2];  // row tiles this thread has taken: own[k] is next, the other one is on its way
    // With slabs the thread that finishes a job stores its result and fetches the residual of the job n_res later, on its own engine: the main
    // thread's engine would have to carry weights, residual and result of every job of a last slab (590 KB in 5 us), and the matrix unit waited.
    // tag: what is there when the transfer is through: 0 input rows, 2 j + 1 the result of job j is stored, 2 j + 2 the residual of job j
    uint32_t       xs[2] = { 0, 0 }, tag[256], n_tag = 0;
#define L8_PUSH(t, ...) (tag[dq.pushed & 255] = (t), n_tag += (t) != 0, wm_push(&dq, __VA_ARGS__))
// pops the transfers that are through, or all up to seq, and says what came with them
#define L8_REAP(wait, seq)                                                                                                                                  \
    while (dq.popped != dq.pushed && ((wait) ? (int32_t) (dq.popped - (seq)) <= 0 : (dmpoll(), dq.q->desc[dq.q->pop_idx].done))) {                          \
        const uint32_t t_ = tag[dq.popped & 255];                                                                                                           \
        dma_queue_pop(dq.q);                                                                                                                                \
        dq.popped++, n_tag -= t_ != 0;                                                                                                                      \
        if (t_ & 1) {                                                                                                                                       \
            atomic_store(&a->st_job[t_ / 2 % L8_RING], t_ / 2 + 1);                                                                                         \
        } else if (t_) {                                                                                                                                    \
            atomic_store(&a->r_job[(t_ / 2 - 1) % a->n_res], t_ / 2);                                                                                       \
        }                                                                                                                                                   \
    }
    const uint32_t pb = (a->probe & 16) ? 1 : 0;  // timing probe: the rows arrive as bytes and ready (half the transfer, no input work); the output is wrong
    int            k = 0;
    HVX_Vector *   tm = (HVX_Vector *) (a->tmp + (size_t) a->nw * 2 * row) + (size_t) (i - 1) * 6 * a->K;  // row means of the row tile at work
#define L8_TAKE(slot)                                                                                                                                       \
    do {                                                                                                                                                    \
        own[slot] = atomic_fetch_add(&a->next_in, 1);                                                                                                       \
        if (own[slot] < C && L8_ROW(a, own[slot]) < a->n_rt) {                                                                                               \
            xs[slot] = L8_PUSH(0, x[slot], a->x + L8_ROW(a, own[slot]) * a->x_row + own[slot] / (2 * a->G) % a->ks * row, row >> pb, row >> pb, row >> pb, 1); \
        }                                                                                                                                                   \
    } while (0)
    L8_TAKE(0);
    L8_TAKE(1);
    const uint32_t n_tiles = a->cnt * a->nct, rg = 2 * a->G;
#define L8_SLAB_LAST(j_) ((j_) / a->cnt % a->ks == a->ks - 1)
#define L8_BLOCK(j_)     ((j_) / a->cnt / a->ks)
    for (;;) {
        if (n_tag) {
            L8_REAP(false, 0);
        }
        const uint32_t prog = atomic_load(&a->prog), t = own[k] / (2 * a->G);
        unsigned int   p    = atomic_load(&a->next_out);
        if (p < P && prog > p) {
            if (atomic_compare_exchange_strong(&a->next_out, &p, p + 1) && l8_out(a, p, tm) && a->ks > 1) {
                const uint32_t f = p / a->gp, jr = f + a->n_res;
                if (L8_SLAB_LAST(f)) {
                    L8_PUSH(2 * f + 1, a->to[0] + ((size_t) L8_BLOCK(f) * rg * n_tiles + f % a->cnt * a->nct) * WM_TILE, (const uint8_t *) a->acc + (size_t) (f % a->cnt) * rg * a->nct * WM_TILE,
                            (size_t) n_tiles * WM_TILE, (size_t) a->nct * WM_TILE, (size_t) a->nct * WM_TILE, hex_smin(a->n_rt - L8_BLOCK(f) * rg, rg));
                }
                if (a->rd && jr < a->n_jobs && L8_SLAB_LAST(jr)) {
                    L8_PUSH(2 * jr + 2, a->res[jr % a->n_res], a->rd + ((size_t) L8_BLOCK(jr) * rg * n_tiles + jr % a->cnt * a->nct) * WM_TILE, (size_t) a->nct * WM_TILE,
                            (size_t) n_tiles * WM_TILE, (size_t) a->nct * WM_TILE, hex_smin(a->n_rt - L8_BLOCK(jr) * rg, rg));
                }
            }
        } else if (own[k] < C && (t < 2 || prog >= (t - 1) * a->cnt * a->gp)) {  // the matrix unit is through with the stream before the last one
            if (L8_ROW(a, own[k]) < a->n_rt) {
                L8_REAP(true, xs[k]);
            }
            if (pb) {
                atomic_store(&a->ready[t % 2][own[k] % (2 * a->G)], t + 1);
            } else {
                l8_in(a, own[k], x[k], tm);
            }
            L8_TAKE(k);
            k ^= 1;
        } else if (p >= P) {
            break;
        } else {
            hex_pause();
        }
    }
    if (dq.pushed) {
        L8_REAP(true, dq.pushed - 1);
    }
#undef L8_TAKE
#undef L8_PUSH
#undef L8_REAP
#undef L8_SLAB_LAST
#undef L8_BLOCK
    (void) n;
}

static int wm_lin8(struct htp_ops_context * octx) {
    struct htp_context * const      ctx = octx->ctx;
    const struct htp_tensor * const w = octx->src[0], * const x = octx->src[1], * const res = octx->op_params[3] ? octx->src[2] : NULL, * const dst = octx->dst;
    const l8_ext_t * const          e = (const l8_ext_t *) octx->src[3]->data;
    static l8_t                     a;  // one op at a time; too large for the stack
    memset(&a, 0, sizeof(a));
    a.ctx = ctx, a.e = e, a.act = octx->op_params[6], a.ks = hex_smax(octx->op_params[9], 1), a.G = octx->op_params[10] / 64, a.nct = octx->op_params[11] / 32;
    memcpy(&a.eps, &octx->op_params[0], sizeof(float));
    const uint32_t nw = octx->op_params[1], n_tiles = e->n / 32, k_tiles = e->k / 32, m = x->ne[1];
    a.nw = nw, a.gm = octx->op_params[7] ? hmx_ceil_div(2 * a.G, 16) : 0, a.gp = a.G + (a.gm && a.ks > 1);
    a.b4    = octx->op_params[4] == 4;
    a.lean  = octx->op_params[4] == 2;
    a.fr    = a.b4 || a.lean || octx->op_params[4] == 1;
    a.probe = octx->op_params[5];
    a.n_out = octx->op_params[2] & 15, a.K = k_tiles / a.ks, a.cnt = n_tiles / a.nct, a.n_rt = m / 32, a.nwb = hex_smax(octx->op_params[2] >> 4 & 15, 3);
    if (nw < 1 || nw >= octx->n_threads || m % 32 || dst->ne[1] < m || x->ne[0] != (uint32_t) e->k || (!e->n_parts && dst->ne[0] != (uint32_t) e->n) || !a.G || a.G > L8_MAX_G || k_tiles % a.ks ||
        a.K % e->mix || (e->mix != 16 && e->mix != 32) || n_tiles % a.nct || a.n_out < 2 || a.n_out > L8_MAX_OUT || a.nwb > L8_MAX_W || n_tiles > L8_MAX_CT ||
        (a.ks > 1 && (a.act || e->off_s || e->n_parts || a.cnt <= a.n_out || a.cnt > L8_RING || (octx->op_params[2] >> 12 & 15) > a.cnt)) || (res && (a.act || e->n_parts || res->ne[0] != dst->ne[0])) || a.nct > 64 || (e->n_parts && a.cnt < a.n_out) || (a.gm && 4 * a.nct > 3 * a.K) ||
        (a.fr && (a.ks > 1 || a.gm || e->mix != 16 || !e->off_r)) || (a.b4 && a.nct % 2) || (a.lean && res)) {
        WM_FAIL("wm-lin8: bad shapes or blocks: m %u k %d n %d slabs %u groups %u column tiles %u", m, e->k, e->n, a.ks, a.G, a.nct);
    }
    a.ju[0] = 1, a.to[0] = (uint8_t *) dst->data;
    for (int32_t q = 0; q < e->n_parts; ++q) {
        const uint32_t                  c0 = e->part[q].c0 / 32, c1 = e->part[q].c1 / 32, post = e->part[q].post, nd = e->part[q].nd / 32;
        const struct htp_tensor * const o = e->part[q].src ? octx->src[e->part[q].src] : dst;
        a.j0[q] = c0 / a.nct, a.ju[q] = (post & 1) ? hex_smax(nd / a.nct, 1) : 1, a.to[q] = (uint8_t *) o->data;
        const uint32_t late = post & 16, nb_ = hmx_ceil_div(m / 32, 2 * a.G);  // late: its factors behind the rows, a whole number of row blocks of them
        a.sq[q] = late ? (HVX_Vector *) 1 : NULL;                                // set below
        if (c0 % a.nct || c1 % a.nct || c1 > n_tiles || o->ne[0] != 32 * (c1 - c0) || o->ne[1] < m || (post & 8) || ((post & 2) && (!e->rope || !(post & 1))) ||
            ((post & 1) && (!nd || (a.ju[q] * a.nct) % nd || (c1 - c0) % (a.ju[q] * a.nct))) || ((post & 4) && a.nct % 2) || (!late && a.ju[q] > a.n_out) ||
            (late && (!(post & 1) || a.ks > 1 || a.ju[q] > L8_RING / 2 || a.ju[q] * a.nct != c1 - c0 || ((post & 2) && a.nct % (e->dh / 32)) ||
                      o->size < (size_t) m * (c1 - c0) * 2 + (size_t) nb_ * 2 * a.G * ((post & 32) ? 256 : WM_TILE))) || (!late && (post & 32))) {
            WM_FAIL("wm-lin8: part %d does not fit blocks of %u column tiles", (int) q, a.nct);
        }
        for (uint32_t i = a.j0[q]; i < c1 / a.nct; ++i) {
            a.part[i] = q;
        }
    }
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return 0;
    }
    const uint32_t nb = hmx_ceil_div(a.n_rt, 2 * a.G), rope_row = e->rope ? e->dh / 16 * WM_TILE : 0;
    a.n_t = nb * a.ks, a.n_jobs = a.n_t * a.cnt;
    a.x = (const uint8_t *) x->data, a.x_row = (size_t) k_tiles * WM_TILE;
    const size_t in_size = (size_t) (a.G + a.gm) * a.K * WM_TILE, w_tile = a.b4 ? 512 : 1024, w_size = (size_t) a.nct * a.K * w_tile, o_size = (size_t) 2 * a.G * a.nct * WM_TILE, t_size = (size_t) a.ks * n_tiles * 512, o_gm = (size_t) 2 * a.gm * a.nct * WM_TILE;
    uint8_t *    p = (uint8_t *) ctx->vtcm_base;
    for (uint32_t i = 0; i < 2; ++i) {
        a.in[i] = i && a.n_t == 1 ? a.in[0] : vtcm_seq_alloc(&p, in_size);
    }
    for (uint32_t i = 0; i < hex_smin(a.n_t, 3); ++i) {
        a.rs[i] = (HVX_Vector *) vtcm_seq_alloc(&p, ((size_t) a.G * (a.gm ? 36 : 32) * 128 + WM_TILE - 1) / WM_TILE * WM_TILE);  // tiles come after it
    }
    for (uint32_t i = 0; i < a.nwb; ++i) {
        a.w[i] = vtcm_seq_alloc(&p, w_size);
    }
    for (uint32_t i = 0; i < a.n_out; ++i) {
        a.out[i] = vtcm_seq_alloc(&p, o_size + o_gm);
    }
    a.n_res = !res ? 0 : a.ks == 1 ? a.n_out : hex_smax(octx->op_params[2] >> 12 & 15, 2);
    a.rd    = res ? (const uint8_t *) res->data : NULL;
    for (uint32_t i = 0; i < a.n_res; ++i) {
        a.res[i] = vtcm_seq_alloc(&p, o_size);
    }
    for (uint32_t i = 0; rope_row && i < 2; ++i) {
        a.rope[i] = (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) 2 * a.G * rope_row);
    }
    a.acc = a.ks > 1 ? (HVX_Vector *) vtcm_seq_alloc(&p, o_size * a.cnt) : NULL;
    a.acc_m = a.gm && a.ks > 1 ? (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) n_tiles * 2 * a.G * 256) : NULL;
    a.tab = (const uint32_t *) vtcm_seq_alloc(&p, t_size);
    a.tmp = vtcm_seq_alloc(&p, (size_t) nw * a.K * (2 * WM_TILE + 768));
    for (int32_t q = 0; q < e->n_parts; ++q) {
        if (a.sq[q]) {
            const size_t n = (size_t) 2 * a.G * ((e->part[q].post & 32) ? 256 : WM_TILE);
            a.sq[q] = (HVX_Vector *) vtcm_seq_alloc(&p, (size_t) 2 * a.ju[q] * 2 * a.G * 4 * 128);
            for (uint32_t i = 0; i < 2; ++i) {
                a.fac[q][i] = vtcm_seq_alloc(&p, (n + 127) / 128 * 128);
            }
        }
    }
    uint8_t * const p3 = p;  // all weights beside the rest: every column job keeps its buffer and the bus carries them once, not once per row block
    for (uint32_t i = a.nwb; a.ks == 1 && a.cnt <= L8_MAX_W && !(a.probe & 8) && i < a.cnt; ++i) {
        a.w[i] = vtcm_seq_alloc(&p, w_size);
    }
    const bool keep = a.ks == 1 && a.cnt >= a.nwb && a.cnt <= L8_MAX_W && !(a.probe & 8) && (size_t) (p - (uint8_t *) ctx->vtcm_base) <= ctx->vtcm_size;
    if (keep) {
        a.nwb = a.cnt;
    } else {
        p = p3;
    }
    if ((size_t) (p - (uint8_t *) ctx->vtcm_base) > ctx->vtcm_size) {
        WM_FAIL("wm-lin8: fast memory overflow: %zu of %zu", (size_t) (p - (uint8_t *) ctx->vtcm_base), (size_t) ctx->vtcm_size);
    }
    wm_dma_t        d = { ctx->dma[0], 0, 0 };
    const uint8_t * wd = (const uint8_t *) w->data, * rd = res ? (const uint8_t *) res->data : NULL;
    uint32_t        w_seq[L8_MAX_W], o_seq[L8_RING], r_seq[L8_MAX_OUT] = { 0 }, t_seq[2] = { 0, 0 }, stored = 0;
    uint32_t        f_seq[3][2] = { { 0 } }, f_st[3] = { 0, 0, 0 }, f_all = 0;  // post & 16: stores of the factors, row blocks stored, of all parts
    for (int32_t q = 0; q < e->n_parts; ++q) {
        f_all += a.sq[q] ? nb : 0;
    }
// queues the stores of the factors of the row blocks that are complete
#define L8_FPOLL()                                                                                                                                   \
    for (int32_t q_ = 0; q_ < e->n_parts; ++q_) {                                                                                                    \
        const uint32_t b_ = f_st[q_], rt_ = b_ < nb ? hex_smin(a.n_rt - b_ * 2 * a.G, 2 * a.G) : 0;                                                   \
        if (a.sq[q_] && b_ < nb && atomic_load(&a.fin[q_][b_ % 2]) == (rt_ + 1) / 2) {                                                               \
            const size_t one_ = (e->part[q_].post & 32) ? 256 : WM_TILE, n_ = (e->part[q_].post & 32) ? (size_t) 2 * a.G * 256 : WM_TILE;             \
            f_seq[q_][b_ % 2] = wm_push(&d, a.to[q_] + (size_t) m * (e->part[q_].c1 - e->part[q_].c0) * 2 + (size_t) b_ * 2 * a.G * one_,           \
                                        a.fac[q_][b_ % 2], n_, n_, n_, (e->part[q_].post & 32) ? 1 : rt_);                                           \
            atomic_store(&a.fin[q_][b_ % 2], 0);                                                                                                     \
            ++f_st[q_], --f_all;                                                                                                                     \
        }                                                                                                                                            \
    }
#define L8_W(j) (w_seq[(j) % a.nwb] = wm_push(&d, a.w[(j) % a.nwb], wd + ((size_t) ((j) % a.cnt) * a.nct * k_tiles + (size_t) ((j) / a.cnt % a.ks) * a.K) * w_tile, (size_t) a.K * w_tile, \
                                                (size_t) k_tiles * w_tile, (size_t) a.K * w_tile, a.nct))
#define L8_LAST(j)  ((j) / a.cnt % a.ks == a.ks - 1)
#define L8_ROWS(j)  hex_smin(a.n_rt - (j) / a.cnt / a.ks * 2 * a.G, 2 * a.G)
#define L8_R(j)     (((j) / a.cnt / a.ks * 2 * a.G * n_tiles + (j) % a.cnt * a.nct) * WM_TILE)  // byte offset of job j's columns in the residual
#define L8_FETCH_RES(j) \
    (r_seq[(j) % a.n_res] = wm_push(&d, a.res[(j) % a.n_res], rd + L8_R(j), (size_t) a.nct * WM_TILE, (size_t) n_tiles * WM_TILE, (size_t) a.nct * WM_TILE, L8_ROWS(j)))
#define L8_ROPE(b)                                                                                                                                   \
    if (rope_row && (b) * 2 * a.G < a.n_rt) {                                                                                                       \
        t_seq[(b) % 2] = wm_push(&d, a.rope[(b) % 2], (const uint8_t *) octx->src[e->rope]->data + (size_t) (b) * 2 * a.G * rope_row, rope_row,     \
                                 rope_row, rope_row, hex_smin(a.n_rt - (b) * 2 * a.G, 2 * a.G));                                                    \
    }
// queues the stores of the jobs whose tiles are finished
#define L8_POLL()                                                                                                                                    \
    while (stored < a.n_jobs && atomic_load(&a.next_out) > stored * a.gp && atomic_load(&a.done[stored % L8_RING]) == a.gp) {                                 \
        if (a.ks == 1) {  /* with slabs the vector threads store (l8_work) */                                                                       \
            const uint8_t * from = a.out[stored % a.n_out];                                                                                           \
            const uint32_t  i_ = stored % a.cnt, q_ = a.part[i_], row_ = e->n_parts ? (e->part[q_].c1 - e->part[q_].c0) / 32 : n_tiles;               \
            uint8_t *       to = a.to[q_] + ((size_t) (stored / a.cnt / a.ks) * 2 * a.G * row_ + (i_ - a.j0[q_]) * a.nct) * WM_TILE;                  \
            o_seq[stored % L8_RING] = wm_push(&d, to, from, (size_t) row_ * WM_TILE, (size_t) a.nct * WM_TILE,                                              \
                                        (size_t) a.nct * WM_TILE, L8_ROWS(stored));                                                                  \
        } else {                                                                                                                                     \
            o_seq[stored % L8_RING] = d.pushed - 1;                                                                                                        \
        }                                                                                                                                            \
        atomic_store(&a.done[stored % L8_RING], 0);                                                                                                        \
        ++stored;                                                                                                                                    \
    }                                                                                                                                                \
    L8_FPOLL()
    wm_lap_t = hex_get_cycles();
    wm_push(&d, (void *) a.tab, L8_AT(e, off_tab), t_size, t_size, t_size, 1);
    // The weights of job j + lead are asked for when job j - 1 is done and leaves its buffer. Jobs of a few us need more than 2 of lead, or the
    // matrix unit waits for the bus. (More jobs queued with the matrix unit changed nothing.)
    const uint32_t lead = keep ? 2 : a.nwb - 1;
    for (uint32_t i = 0; i < hex_smin(a.n_jobs, lead); ++i) {
        L8_W(i);
    }
    L8_ROPE(0);
    if (rd && a.ks == 1) {
        L8_FETCH_RES(0);
    }
    l8_end = l8_idle[0] = l8_idle[1] = l8_idle[2] = 0;
    worker_pool_start(ctx->worker_pool, l8_work, &a, nw + 1);
    for (uint32_t j = 0; j < a.n_jobs; ++j) {
        WM_LAP(4);
        // its output buffer: the tiles of job j - n_out are finished and, with one slab, stored. With slabs the first one writes the sums again:
        // the store of the same columns, cnt jobs ago, must be through
        while (j >= a.n_out && stored <= j - a.n_out) {
            L8_POLL();
            hex_pause();
        }
        if (j >= a.n_out && a.ks == 1) {
            wm_wait(&d, o_seq[(j - a.n_out) % L8_RING]);
        }
        while (a.ks > 1 && j >= a.cnt && j / a.cnt % a.ks == 0 && atomic_load(&a.st_job[(j - a.cnt) % L8_RING]) != j - a.cnt + 1) {
            hex_pause();
        }
        WM_LAP(4);
        if (rd && a.ks == 1) {
            wm_wait(&d, r_seq[j % a.n_res]);
        }
        while (rd && a.ks > 1 && L8_LAST(j) && atomic_load(&a.r_job[j % a.n_res]) != j + 1) {
            L8_POLL();
            hex_pause();
        }
        if (rope_row && j % a.cnt == 0) {
            wm_wait(&d, t_seq[j / a.cnt % 2]);
        }
        for (int32_t q = 0; j % a.cnt == 0 && j / a.cnt >= 2 && q < e->n_parts; ++q) {  // the factors of the row block two before are stored: its buffer is written again
            while (a.sq[q] && f_st[q] + 2 <= j / a.cnt) {
                L8_POLL();
                hex_pause();
            }
            if (a.sq[q]) {
                wm_wait(&d, f_seq[q][j / a.cnt % 2]);
            }
        }
        if (rope_row && j % a.cnt == a.n_out - 1) {  // the row block before this one is finished: its tables make room for those of the next one
            L8_ROPE(j / a.cnt + 1);
        }
        wm_wait(&d, w_seq[j % a.nwb]);
        WM_LAP(2);
        a.job[j % L8_RING] = (l8_job_t) { &a, j };
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(l8_job, &a.job[j % L8_RING]));
        L8_POLL();
        if (j + 2 < a.n_jobs && j) {  // job j - 1 is done: its weights make room for those of job j + lead
            WM_LAP(4);
            hmx_queue_pop(ctx->hmx_queue);
            WM_LAP(3);
        }
        if (j + lead < a.n_jobs && ((!keep && !(a.probe & 4)) || j + lead < a.nwb)) {
            L8_W(j + lead);
        }
        if (rd && a.ks == 1 && j + 1 < a.n_jobs) {  // the residual of the next job, once the tiles of the job that used the buffer are finished
            while (j + 1 >= a.n_res && stored <= j + 1 - a.n_res) {
                L8_POLL();
            }
            L8_FETCH_RES(j + 1);
        }
        L8_POLL();
    }
    WM_LAP(4);
    while (stored < a.n_jobs || f_all) {
        L8_POLL();
        hex_pause();
    }
    worker_pool_finish(ctx->worker_pool);
    while (!hmx_queue_empty(ctx->hmx_queue)) {
        hmx_queue_pop(ctx->hmx_queue);
    }
    WM_LAP(3);
    wm_drain(&d);
    WM_LAP(2);
    for (int i = 0; (a.probe & 32) && i < 3; ++i) {
        g_wm_ph[2 + i] = l8_idle[i];
    }
    if (!g_hmx_hold) {
        hmx_queue_suspend(ctx->hmx_queue);
    }
    g_op_direct = true;
    return 0;
}
#endif

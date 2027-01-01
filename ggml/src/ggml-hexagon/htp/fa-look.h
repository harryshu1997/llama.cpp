// Lookahead path of the fused attention kernel (experiment 2026-12-13, op_params[8] = 10).
// Included at the end of hmx-flash-attn-ops.c: it reuses that file's helpers and leaves the old path as it was.
//
// Old order for key block b:  K pack(b) | QK(b) | wait | softmax(b) with the matrix unit idle | O_update(b) during the next pack.
// Here the matrix unit works ahead of the vector threads:
//     vector threads:  softmax(b)               V pack(b+1)  K pack(b+2)
//     matrix unit:     O_update(b-1)  QK(b+1)   O_update(b) ...
// so the softmax does not wait for the matrix unit, and the matrix unit can run at a lower clock level for free.
// What makes it fit in the 8 MB fast memory:
//   - the softmax works in place (P overwrites S): two S/P buffers, the same memory as S + P before;
//   - the rescale matrix D keeps only its diagonal tiles (g_br * 64 bytes; before g_br * g_br * 2);
//   - no mask buffer (this path takes no mask).
// Limits: no mask, no softcap, no ALiBi, 2+ threads, 2+ key blocks.  Otherwise it returns -1 and the old path runs.
// op_params[12], [13]: Br, Bc override for block-size tests (0 = search).
#ifndef FA_LOOK_H
#define FA_LOOK_H
#ifdef HMX_FA_USE_EXP2_HF

static uint64_t g_look_mx_busy;  // cycles inside matrix-unit jobs; written by the queue thread only, read after the last pop

static size_t fa_look_vtcm_usage(size_t G, size_t DK, size_t DV, size_t Br, size_t Bc) {
    const size_t g_br = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);
    return hex_align_up(g_br * DK * sizeof(__fp16), 4096)                                // Q tiles
         + 2 * hex_align_up(g_br * DV * sizeof(__fp16), 4096)                            // O, two
         + 2 * hex_align_up(Bc * hex_round_up(DK * sizeof(__fp16), 128), 4096)           // K as fetched, two
         + 2 * hex_align_up(Bc * hex_round_up(DV * sizeof(__fp16), 128), 4096)           // V as fetched, two
         + 2 * hex_align_up(Bc * DK * sizeof(__fp16), 4096)                              // K tiles, two
         + 2 * hex_align_up(Bc * DV * sizeof(__fp16), 4096)                              // V tiles, two
         + 2 * hex_align_up(g_br * Bc * sizeof(__fp16), 4096)                            // S/P in place, two
         + 2 * hex_align_up(g_br * HMX_FP16_TILE_N_COLS * sizeof(__fp16), 4096)          // D diagonal tiles, two
         + 4 * hex_align_up(g_br * sizeof(__fp16), 256)                                  // m, l, row max, row sum
         + hex_align_up(g_br * HMX_FP16_TILE_N_COLS * sizeof(__fp16), 4096) + 4096       // variant 14: row-sum tiles, tile of ones
         + 2 * 256;                                                                      // matrix-unit scales
}

// The pipelined path (variants 37 - 45) keeps the Q tiles of two groups and never fetches K / V rows: no "as fetched" buffers.
static size_t fa_look_pipe_usage(size_t G, size_t DK, size_t DV, size_t Br, size_t Bc) {
    const size_t g_br = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);
    return fa_look_vtcm_usage(G, DK, DV, Br, Bc) + hex_align_up(g_br * DK * sizeof(__fp16), 4096)
         - 2 * hex_align_up(Bc * hex_round_up(DK * sizeof(__fp16), 128), 4096) - 2 * hex_align_up(Bc * hex_round_up(DV * sizeof(__fp16), 128), 4096);
}

// Same cost model as hmx_fa_find_chunk_size; exhaustive (about a millisecond), so the last answer is kept.
static int fa_look_find_chunk_size(size_t * Br_out, size_t * Bc_out, size_t G, size_t DK, size_t DV, size_t qo_len, size_t kv_len, size_t budget) {
    static size_t key[6], val[2];
    const size_t  now[6] = { G, DK, DV, qo_len, kv_len, budget };
    if (val[0] && memcmp(key, now, sizeof(key)) == 0) {
        *Br_out = val[0];
        *Bc_out = val[1];
        return 0;
    }
    const size_t br_unit = hmx_ceil_div(HMX_FP16_TILE_N_ROWS, G);
    const size_t Br_max  = qo_len >= br_unit ? hex_align_down(qo_len, br_unit) : br_unit;
    const size_t Bc_max  = hex_align_down(kv_len / 2, 64);  // two key blocks at least
    size_t       best_cost = SIZE_MAX, best_Br = 0, best_Bc = 0;
    for (size_t Br = Br_max; Bc_max >= 64; Br -= br_unit) {
        size_t Bc = Bc_max;
        while (Bc >= 64 && hex_smax(fa_look_vtcm_usage(G, DK, DV, Br, Bc), fa_look_pipe_usage(G, DK, DV, Br, Bc)) > budget) {
            Bc -= 64;
        }
        if (Bc >= 64) {
            const size_t cost = ((qo_len + Br - 1) / Br) * (1400 + ((kv_len + Bc - 1) / Bc) * 200);
            if (cost < best_cost || (cost == best_cost && Br * Bc > best_Br * best_Bc)) {
                best_cost = cost;
                best_Br   = Br;
                best_Bc   = Bc;
            }
        }
        if (Br <= br_unit) {
            break;
        }
    }
    if (best_Br == 0) {
        return -1;
    }
    memcpy(key, now, sizeof(key));
    *Br_out = val[0] = best_Br;
    *Bc_out = val[1] = best_Bc;
    return 0;
}

static bool g_look_deep;  // variants 23, 24: the matrix-unit jobs load runs of tiles (as the linear layers do), not one tile per instruction pair

// S = Q K^T with one activation / weight pair per output tile: the depth tiles of a row tile of Q and of a column tile
// of K are back to back, so one pair of instructions covers them (up to 32 tiles).
// Key tiles in the outer loop: the same weight tiles for a whole run of outputs (measured: the matrix unit is 3.8 % less
// busy in the self-attention than with the row tiles outside; same bits).
static __attribute__((noinline)) void fa_look_qk_deep(const hmx_fa_qk_job_t * job) {
    const size_t n_row_tiles = job->n_row_tiles, n_col_tiles = job->n_col_tiles, n_dot_tiles = job->n_dot_tiles;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);
    hmx_job_begin(job->hmx_scales);
    for (size_t c = 0; c < n_col_tiles; ++c) {
        if (job->k_scales) {  // the keys' own factors (fa_look_qs_job_t): a table per key tile, free in this loop order
            Q6_bias_mxmem2_A((void *) (job->k_scales + c * 256));
        }
        for (size_t r = 0; r < n_row_tiles; ++r) {
            const __fp16 * row_tiles = job->q_tiles + r * n_dot_tiles * HMX_FP16_TILE_N_ELMS;
            const __fp16 * col_tiles = job->k_tiles + c * n_dot_tiles * HMX_FP16_TILE_N_ELMS;
            for (size_t k = 0, kb; k < n_dot_tiles; k += kb) {
                kb                   = hex_smin(n_dot_tiles - k, 32);
                const uint32_t range = 2048u * (uint32_t) kb - 1;
                Q6_activation_hf_mxmem_RR_deep((unsigned int) row_tiles, range);
                Q6_weight_hf_mxmem_RR((unsigned int) col_tiles, range);
                row_tiles += kb * HMX_FP16_TILE_N_ELMS;
                col_tiles += kb * HMX_FP16_TILE_N_ELMS;
            }
            hmx_store_hf(job->s_tiles + (r * job->n_tiles_per_bc + c) * HMX_FP16_TILE_N_ELMS);
        }
    }
}

static void fa_look_qk_worker(void * data) {
    const uint64_t t0 = hex_get_cycles();
    if (g_look_deep) {
        fa_look_qk_deep((const hmx_fa_qk_job_t *) data);
    } else {
        hmx_fa_qk_dot_worker(data);
    }
    g_look_mx_busy += hex_get_cycles() - t0;
}

typedef struct {
    __fp16 *       o_curr;
    const __fp16 * o_prev;
    const __fp16 * p_tiles;
    const __fp16 * v_tiles;
    const __fp16 * d_tiles;  // diagonal tiles only: tile r at d_tiles + r * 1024
    uint8_t *      hmx_scales;
    size_t         n_row_tiles, n_col_tiles, n_row_tiles_g_br, n_tiles_per_bc, DV_tiles;
    __fp16 *       l_tiles;    // variant 14: row sums as one more output column tile (column 0), NULL otherwise
    bool           first;      // first key block of a group: O = P @ V, o_prev is not read (it need not be zeroed)
    const __fp16 * ones_tile;  // weight tile with 1.0 in output column 0
} fa_look_ou_job_t;

// variant 14: l_curr = D @ l_prev + P @ ones, the same recurrence as O, so the matrix unit keeps the row sums too.
// In place: the accumulator is written out only after every load of this tile.  A function of its own: the compiler's
// matrix-unit pass takes one multiply sequence per loop body (a second one in the O loop: "activate weight pair exceeds
// limit", and with link-time optimization the build never ends).
static __attribute__((noinline)) void fa_look_l_update(const fa_look_ou_job_t * job) {
    const size_t n_row_tiles = job->n_row_tiles, n_col_tiles = job->n_col_tiles, n_tiles_per_bc = job->n_tiles_per_bc;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    for (size_t r = 0; r < n_row_tiles; ++r) {
        __fp16 *       l_r       = job->l_tiles + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * p_tile_in = job->p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
        Q6_activation_hf_mxmem_RR((unsigned int) (job->d_tiles + r * HMX_FP16_TILE_N_ELMS), 2047);
        Q6_weight_hf_mxmem_RR((unsigned int) l_r, 2047);
        for (size_t k = 0; k < n_col_tiles; ++k) {
            // the same weight tile every pass: hidden from the compiler, which would lift the load out of the loop and
            // leave an activation without its weight
            const __fp16 * w = job->ones_tile;
            __asm__ __volatile__("" : "+r"(w));
            Q6_activation_hf_mxmem_RR((unsigned int) p_tile_in, 2047);
            Q6_weight_hf_mxmem_RR((unsigned int) w, 2047);
            p_tile_in += HMX_FP16_TILE_N_ELMS;
        }
        hmx_store_hf(l_r);
    }
}

// variants 23, 24: the P tiles of a row tile and the V tiles of a column tile are back to back, one pair covers a run
static __attribute__((noinline)) void fa_look_ou_deep(const fa_look_ou_job_t * job) {
    const size_t n_row_tiles = job->n_row_tiles, n_col_tiles = job->n_col_tiles, DV_tiles = job->DV_tiles;
    const size_t n_row_tiles_g_br = job->n_row_tiles_g_br, n_tiles_per_bc = job->n_tiles_per_bc;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(DV_tiles > 0);
    hmx_job_begin(job->hmx_scales);
    for (size_t r = 0; r < n_row_tiles; ++r) {
        for (size_t c = 0; c < DV_tiles; ++c) {
            const __fp16 * d_diag = job->d_tiles + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * o_rc   = job->o_prev + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
            if (!job->first) {
                Q6_activation_hf_mxmem_RR((unsigned int) d_diag, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) o_rc, 2047);
            }

            const __fp16 * p_tile_in = job->p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            const __fp16 * v_tile_in = job->v_tiles + (c * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            for (size_t k = 0, kb; k < n_col_tiles; k += kb) {
                kb                   = hex_smin(n_col_tiles - k, 32);
                const uint32_t range = 2048u * (uint32_t) kb - 1;
                Q6_activation_hf_mxmem_RR_deep((unsigned int) p_tile_in, range);
                Q6_weight_hf_mxmem_RR((unsigned int) v_tile_in, range);
                p_tile_in += kb * HMX_FP16_TILE_N_ELMS;
                v_tile_in += kb * HMX_FP16_TILE_N_ELMS;
            }
            hmx_store_hf(job->o_curr + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS);
        }
    }
}

// O_curr = D @ O_prev + P @ V, as hmx_fa_o_update_worker but with the diagonal tiles of D stored back to back
static void fa_look_ou_worker(void * data) {
    const fa_look_ou_job_t * job = (const fa_look_ou_job_t *) data;
    const uint64_t           t0  = hex_get_cycles();
    if (g_look_deep) {
        fa_look_ou_deep(job);
        if (job->l_tiles) {
            fa_look_l_update(job);
        }
        g_look_mx_busy += hex_get_cycles() - t0;
        return;
    }
    const size_t n_row_tiles = job->n_row_tiles, n_col_tiles = job->n_col_tiles, DV_tiles = job->DV_tiles;
    const size_t n_row_tiles_g_br = job->n_row_tiles_g_br, n_tiles_per_bc = job->n_tiles_per_bc;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    hmx_job_begin(job->hmx_scales);
    for (size_t r = 0; r < n_row_tiles; ++r) {
        for (size_t c = 0; c < DV_tiles; ++c) {
            const __fp16 * d_diag = job->d_tiles + r * HMX_FP16_TILE_N_ELMS;
            const __fp16 * o_rc   = job->o_prev + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS;
            if (!job->first) {
                Q6_activation_hf_mxmem_RR((unsigned int) d_diag, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) o_rc, 2047);
            }

            const __fp16 * p_tile_in = job->p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            const __fp16 * v_tile_in = job->v_tiles + (c * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
            for (size_t k = 0; k < n_col_tiles; ++k) {
                Q6_activation_hf_mxmem_RR((unsigned int) p_tile_in, 2047);
                Q6_weight_hf_mxmem_RR((unsigned int) v_tile_in, 2047);
                p_tile_in += HMX_FP16_TILE_N_ELMS;
                v_tile_in += HMX_FP16_TILE_N_ELMS;
            }
            hmx_store_hf(job->o_curr + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS);
        }
    }
    if (job->l_tiles) {
        fa_look_l_update(job);
    }
    g_look_mx_busy += hex_get_cycles() - t0;
}

// variant 14: l for the final normalization comes from column 0 of the row-sum tiles (rows 2j, 2j+1 = lanes 0, 1 of vector j)
// byte offset of row n (of 64 = two row tiles) inside the pair of tiles: tile n / 32, vector (n % 32) / 2, lane n & 1
static const uint16_t fa_look_l_offsets[64] __attribute__((aligned(128))) = {
       0,    2,  128,  130,  256,  258,  384,  386,  512,  514,  640,  642,  768,  770,  896,  898,
    1024, 1026, 1152, 1154, 1280, 1282, 1408, 1410, 1536, 1538, 1664, 1666, 1792, 1794, 1920, 1922,
    2048, 2050, 2176, 2178, 2304, 2306, 2432, 2434, 2560, 2562, 2688, 2690, 2816, 2818, 2944, 2946,
    3072, 3074, 3200, 3202, 3328, 3330, 3456, 3458, 3584, 3586, 3712, 3714, 3840, 3842, 3968, 3970,
};

static __attribute__((noinline)) void fa_look_l_from_tiles(struct hmx_fa_context * factx, const __fp16 * l_tiles, size_t n_row_tiles) {
    // one gather per pair of tiles (a scalar loop here cost 9 ms per call at 12,090 tokens).  An odd last tile reads the
    // tile after it, which is inside the same fast-memory allocation; those rows do not exist.
    const HVX_Vector v_off = *(const HVX_Vector *) fa_look_l_offsets;
    for (size_t i = 0; i < n_row_tiles; i += 2) {
        HVX_Vector * dst = &factx->vtcm_l_vec[i / 2];
        Q6_vgather_ARMVh(dst, (size_t) (l_tiles + i * HMX_FP16_TILE_N_ELMS), 2 * HMX_FP16_TILE_SIZE - 1, v_off);
        __asm__ __volatile__("" ::: "memory");
        const HVX_Vector v_hf = *(volatile HVX_Vector *) dst;
        *dst                  = Q6_Vqf16_vadd_VhfVhf(v_hf, Q6_V_vzero());
    }
}

typedef struct {
    __fp16 *       o_curr;
    const __fp16 * o_prev;
    const __fp16 * d_tiles;
    uint8_t *      hmx_scales;
    size_t         n_row_tiles, n_row_tiles_g_br, DV_tiles;
} fa_look_on_job_t;

// O = diag(1/l) @ O, as hmx_fa_o_norm_worker with the compact D
static void fa_look_on_worker(void * data) {
    const fa_look_on_job_t * job = (const fa_look_on_job_t *) data;
    const size_t n_row_tiles = job->n_row_tiles, n_row_tiles_g_br = job->n_row_tiles_g_br, DV_tiles = job->DV_tiles;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    hmx_job_begin(job->hmx_scales);
    for (size_t r = 0; r < n_row_tiles; ++r) {
        for (size_t c = 0; c < DV_tiles; ++c) {
            Q6_activation_hf_mxmem_RR((unsigned int) (job->d_tiles + r * HMX_FP16_TILE_N_ELMS), 2047);
            Q6_weight_hf_mxmem_RR((unsigned int) (job->o_prev + (c * n_row_tiles_g_br + r) * HMX_FP16_TILE_N_ELMS), 2047);
            hmx_store_hf(job->o_curr + (r * DV_tiles + c) * HMX_FP16_TILE_N_ELMS);
        }
    }
}

// Row factors that the layer before left out of q and k (wm-lin8.h, post & 16: the 1 / rms of the q / k norm). Both are
// applied by the matrix unit, the vector threads do nothing for them:
//   q: src[3], F16, a 32 x 32 diagonal tile for every row tile of q (all heads): Q <- D Q in place, one job per group
//   k: src[4], F32, a 256-byte output scale table for every row tile of k: factor x score scale x log2(e), loaded per
//      key tile by the score job
// Against q and k that carry their factors: one more rounding to fp16 (q: the product; k: the table entry).
typedef struct {
    __fp16 *       q_tiles;  // [row tile][depth tile]
    const __fp16 * d_tiles;  // of the group's first row tile; the heads of a group share them
    uint8_t *      hmx_scales;
    size_t         n_row_tiles, rt, n_dot_tiles;
} fa_look_qs_job_t;

static void fa_look_qs_worker(void * data) {
    const fa_look_qs_job_t * job = (const fa_look_qs_job_t *) data;
    const uint64_t           t0  = hex_get_cycles();
    hmx_job_begin(job->hmx_scales);
    for (size_t r = 0; r < job->n_row_tiles; ++r) {
        for (size_t k = 0; k < job->n_dot_tiles; ++k) {
            __fp16 * const t = job->q_tiles + (r * job->n_dot_tiles + k) * HMX_FP16_TILE_N_ELMS;
            Q6_activation_hf_mxmem_RR((unsigned int) (job->d_tiles + (r % job->rt) * HMX_FP16_TILE_N_ELMS), 2047);
            Q6_weight_hf_mxmem_RR((unsigned int) t, 2047);
            hmx_store_hf(t);
        }
    }
    g_look_mx_busy += hex_get_cycles() - t0;
}

// Fused pass (variant 11): one worker dispatch per key block runs softmax(b), the V pack of block b and the K pack of
// block b + 2, in place of three dispatches.
typedef struct {
    fa_softmax_args_t * sm;
    fa_v_int_args_t *   v;
    fa_k_int_args_t *   k;  // NULL when there is no block b + 2
    unsigned int        n_sm;
} fa_look_fused_args_t;

static void fa_look_fused_thread(unsigned int n, unsigned int i, void * data) {
    fa_look_fused_args_t * a = (fa_look_fused_args_t *) data;
    if (i < a->n_sm) {
        const int var = a->sm->factx->variant;
        if (var == 28 || var == 39) {
            return;  // timing probe: the worker dispatch alone
        }
        if (var >= 32) {  // 32: rows dealt out in groups of 8 (all threads busy, even shares); 33: 32 + row sums on the matrix unit
            // 34 / 35 / 36: 32 + the workers poll between the key blocks (400 / 100 / 1600 polls) and do not sleep
            // 37: one pipeline across heads; timing probes on it (output wrong on purpose): 38 no softmax, 39 dispatch only,
            // 40 copy only, 41 maxima + copy, 42 no row sums, 43 the exponentials and sums on register values (no memory access)
            // 44 = 43 with qf16 sums, 45 = 43 with eight exponentials per step
            // 46: the exponential from a 64 KB table by vgather (same bits); 47 - 57: timing probes of it (fa-softmax-tile.h)
            // 58: the exponential from two 16-entry tables held in registers (not the bits of 37: another rounding)
            // 59 / 60 / 61: s - m as a fixed-point integer with 0 / 4 / 5 fraction bits, mantissa from a register table, no multiply
            // 62 / 63: timing probes of 59 / 60 on scores the matrix unit has scaled before (output wrong)
            // 64 / 65 / 66: timing probes, the row maximum known before: 37 / 63 without the pass for the maxima; 66 = 65 with the subtraction and the floor done by the matrix unit
            (var == 33 || var == 42 ? fa_softmax_tio_5 : var == 40 ? fa_softmax_tio_9 : var == 41 ? fa_softmax_tio_8 : var == 43 ? fa_softmax_tio_10 : var == 44 ? fa_softmax_tio_11 : var == 45 ? fa_softmax_tio_12 : var == 46 ? fa_softmax_tio_13 : var == 47 ? fa_softmax_tio_14 : var == 66 ? fa_softmax_tio_24 : var == 65 ? fa_softmax_tio_23 : var == 64 ? fa_softmax_tio_22 : var == 63 ? fa_softmax_tio_21 : var == 62 ? fa_softmax_tio_20 : var == 61 ? fa_softmax_tio_19 : var == 60 ? fa_softmax_tio_18 : var == 59 ? fa_softmax_tio_17 : var == 58 ? fa_softmax_tio_16 : var >= 48 ? fa_softmax_tio_15 :
                                                                                                                                      fa_softmax_tio_7)(a->n_sm, i, a->sm);
            return;
        }
        if (var >= 18 && var <= 31) {  // strip-major order: 18 / 19 copy only (16 / 4 row pairs), 20 / 21 / 22 = 14 with 4 / 8 / 16
            // 23 = 20 with multi-tile loads in the matrix unit; 24 / 25 = 23 with the row sums kept by the vector threads (f32 / fp16)
            // timing probes on the tile-order path (output wrong on purpose): 27 copy only, 30 maxima + copy, 31 no row sums
            (var == 18 ? fa_softmax_tile_9s16 : (var == 19 || var == 27) ? fa_softmax_tile_9s4 : (var == 20 || var == 23 || var == 31) ? fa_softmax_tile_5s4 :
             var == 30 ? fa_softmax_tile_8s4 : var == 24 ? fa_softmax_tile_4s4 : var >= 25 ? fa_softmax_tile_7s4 : var == 21 ? fa_softmax_tile_5s8 : fa_softmax_tile_5s16)(a->n_sm, i, a->sm);
        } else if (a->sm->factx->variant == 17) {
            fa_softmax_tile_6(a->n_sm, i, a->sm);  // variant 17: 14 + each score vector read from the fast memory once
        } else if (a->sm->factx->variant == 12 || a->sm->factx->variant >= 14) {
            fa_softmax_tile_5(a->n_sm, i, a->sm);  // variant 12: timing ceiling without the row sums
        } else if (a->sm->factx->variant == 13) {
            fa_softmax_tile_9(a->n_sm, i, a->sm);  // variant 13: timing ceiling without any softmax arithmetic (P = S)
        } else {
            fa_softmax_tile_4(a->n_sm, i, a->sm);
        }
    }
    if (a->sm->factx->variant == 15 && a->sm->q_start > 0) {
        return;  // variant 15: timing ceiling for packing K and V once per head (stale tiles; output wrong on purpose)
    }
    if (!a->v) {
        return;  // variant 26: K and V arrive as tiles, nothing to pack
    }
    fa_v_interleave_thread(n, i, a->v);
    if (a->k) {
        fa_k_interleave_thread(n, i, a->k);
    }
}

static int hmx_fa_look(struct htp_ops_context * octx) {
    const struct htp_tensor * q   = octx->src[0];
    const struct htp_tensor * k   = octx->src[1];
    const struct htp_tensor * v   = octx->src[2];
    const struct htp_tensor * dst = octx->dst;
    struct htp_context * const ctx = octx->ctx;

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale, (float *) octx->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) octx->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) octx->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f || octx->n_threads < 2) {
        return -1;
    }

    uint32_t DK = q->ne[0], neq1 = q->ne[1], neq2 = q->ne[2], neq3 = q->ne[3];
    uint32_t nek1 = k->ne[1], DV = v->ne[0], n_kv_heads = k->ne[2];
    // Variant 26 = 25 with every tensor in the matrix unit's tile order, so nothing is packed or unpacked here:
    //   q   F16 [heads * DK, query rows padded to 32]   as a linear layer writes it (rows = tokens)
    //   k   F16 [kv heads * DK, keys padded to 32]      the same with every tile transposed (wm-linear.h, layout bit 64)
    //   v   F16 [kv heads * DV, keys padded to 32]      as a linear layer writes it
    //   dst F16 [heads * DV, query rows padded to 32]   as a linear layer reads it
    // op params 4..7 = heads, kv heads, query rows, keys.  The G heads of a key / value head are stacked in the row block
    // (each on whole row tiles), not interleaved row by row.
    // op param 15 = h > 0: two query groups, the first and the second half of the query rows (two passes over the same
    // weights computed together, the second pass one frame later): the first group does not see the last h keys, the
    // second not the first h keys.  Their scores are set to the lowest fp16 before the softmax, which gives P = 0.
    const bool tio = octx->op_params[8] >= 26;  // 27 - 31: timing probes of the softmax (fa_look_fused_thread; 29 = no softmax at all)
    if (tio) {
        neq2 = (uint32_t) octx->op_params[4], n_kv_heads = (uint32_t) octx->op_params[5];
        neq1 = (uint32_t) octx->op_params[6], nek1 = (uint32_t) octx->op_params[7], neq3 = 1;
        if (!neq2 || !n_kv_heads || neq2 % n_kv_heads || !neq1 || !nek1 || q->type != HTP_TYPE_F16 || k->type != HTP_TYPE_F16 ||
            v->type != HTP_TYPE_F16 || dst->type != HTP_TYPE_F16 || q->ne[0] % (32 * neq2) || v->ne[0] % (32 * n_kv_heads)) {
            return -1;
        }
        DK = q->ne[0] / neq2, DV = v->ne[0] / n_kv_heads;
        if (k->ne[0] != n_kv_heads * DK || dst->ne[0] != neq2 * DV || q->ne[1] < hex_align_up(neq1, 32) || dst->ne[1] < hex_align_up(neq1, 32) ||
            k->ne[1] < hex_align_up(nek1, 32) || v->ne[1] < hex_align_up(nek1, 32)) {
            return -1;
        }
    }
    const uint32_t G = neq2 / n_kv_heads, n_threads = octx->n_threads;
    // op param 3 = 2 (tile order, variant 37): the keys are two runs of nek1 rows, each padded to whole tiles (a cache of two halves);
    // op param 14 != 0: the second run has that many rows, and both start at the halves of k and v
    const uint32_t n_seg = tio && octx->op_params[3] == 2 ? 2 : 1, nek2 = n_seg == 1 ? 0 : octx->op_params[14] ? (uint32_t) octx->op_params[14] : nek1;
    const uint32_t seg_rt = octx->op_params[14] ? k->ne[1] / 64 : hmx_ceil_div(nek1, 32);
    if (n_seg > 1 && (octx->op_params[8] < 37 || octx->op_params[15] > 1 || seg_rt * 32 < nek1 || k->ne[1] < seg_rt * 32 + hex_align_up(nek2, 32) ||
                      v->ne[1] < seg_rt * 32 + hex_align_up(nek2, 32))) {
        return -1;
    }

    size_t Br, Bc;
    const bool   fused   = octx->op_params[8] >= 11;  // variant 11: softmax and both packs in one worker dispatch
    // variant 37: one pipeline across heads and query blocks (below); needs the tile-order sources of one batch entry
    const bool   pipe    = octx->op_params[8] >= 37 && octx->op_params[8] <= 66 && neq3 == 1;  // 38 - 45, 47 - 57: timing probes
    const size_t br_want = (size_t) octx->op_params[12], bc_want = (size_t) octx->op_params[13];
    const bool   one_blk = pipe && bc_want >= nek1 && br_want && hmx_ceil_div(neq1, br_want) * n_kv_heads > 1;  // all keys in one block
    if (br_want && bc_want && br_want % hmx_ceil_div(HMX_FP16_TILE_N_ROWS, G) == 0 && bc_want % 64 == 0 && (bc_want < nek1 || one_blk) &&
        (octx->op_params[8] >= 37 ? fa_look_pipe_usage(G, DK, DV, br_want, bc_want) : fa_look_vtcm_usage(G, DK, DV, br_want, bc_want)) <= ctx->vtcm_size) {
        Br = br_want;
        Bc = bc_want;
    // tile-order rows are padded to 32: without the rounding 2,640 rows became a block of 2,624 and one of 16
    } else if (fa_look_find_chunk_size(&Br, &Bc, G, DK, DV, tio ? hex_align_up(neq1, 32) : neq1, nek1, ctx->vtcm_size) != 0) {
        return -1;
    }
    const size_t   g_br  = hex_align_up(G * Br, HMX_FP16_TILE_N_ROWS);
    const uint32_t seg_blk = (nek1 + Bc - 1) / Bc, n_blk = seg_blk + (nek2 + Bc - 1) / Bc;
    const struct htp_tensor * const fq = tio && octx->src[3] && octx->src[3]->data ? octx->src[3] : NULL;  // fa_look_qs_job_t
    const struct htp_tensor * const fk = tio && octx->src[4] && octx->src[4]->data ? octx->src[4] : NULL;
    const size_t   n_qrt = hex_align_up(neq1, 32) / 32;
    // fetched in rows of a tile's size. Two runs of keys: the tables of each run stand behind its rows inside k, src[4] = the first run's
    const size_t   ks1_bytes = hex_align_up((size_t) hmx_ceil_div(nek1, 32) * 256, HMX_FP16_TILE_SIZE);
    const size_t   ks2_bytes = n_seg > 1 ? hex_align_up((size_t) hmx_ceil_div(nek2, 32) * 256, HMX_FP16_TILE_SIZE) : 0;
    const size_t   k_run = (size_t) seg_rt * 32 * k->nb[1], k_pad1 = (size_t) hex_align_up(nek1, 32) * k->nb[1];
    if ((fq || fk) && (!pipe || (fq && fq->size < n_qrt * HMX_FP16_TILE_SIZE) || (fk && fk->size < ks1_bytes) ||
                       (fk && n_seg > 1 && ((size_t) fk->data != (size_t) k->data + k_pad1 || k_pad1 + ks1_bytes > k_run ||
                                            k->size < k_run + (size_t) hex_align_up(nek2, 32) * k->nb[1] + ks2_bytes)))) {
        FARF(ERROR, "fa-look: row factors need the pipelined path and a tile / a table per row tile; two runs of keys: the tables behind each run's rows");
        return HTP_STATUS_INVAL_PARAMS;
    }
    const uint32_t mask_h = tio && octx->op_params[15] > 1 ? (uint32_t) octx->op_params[15] : 0;  // 1 = byte counts in the profile (main.c)
    // every row needs a visible key in the first key block: a block of hidden keys only would give P = 1 there
    if ((n_blk < 2 && !one_blk) || (tio && Br % 32) || (mask_h && (mask_h % 32 || neq1 % 64 || mask_h >= Bc))) {
        return -1;
    }

    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.octx        = octx;
    factx.pipeline    = true;
    factx.variant     = octx->op_params[8];
    factx.n_threads   = n_threads;
    factx.scale       = scale * 1.44269504f;  // log2(e): the softmax is base 2, see the old path
    factx.DK          = DK;
    factx.DV          = DV;
    factx.n_kv        = nek1;
    factx.n_kv_heads  = n_kv_heads;
    factx.n_heads     = neq2;
    factx.G           = G;
    factx.div_G       = init_fastdiv_values(G);
    factx.n_kv_blocks = n_blk;
    factx.neq1        = neq1;
    factx.is_q_fp32   = (q->type == HTP_TYPE_F32);
    factx.is_dst_fp32 = (dst->type == HTP_TYPE_F32);
    factx.Br          = (uint32_t) Br;
    factx.Bc          = (uint32_t) Bc;
    factx.g_br        = (uint32_t) g_br;

    const size_t size_k_row        = DK * sizeof(__fp16);
    const size_t size_v_row        = DV * sizeof(__fp16);
    const size_t size_k_row_padded = hex_round_up(size_k_row, 128);
    const size_t size_v_row_padded = hex_round_up(size_v_row, 128);
    const size_t q_tile_bytes      = hex_align_up(g_br * DK * sizeof(__fp16), 4096);
    const size_t o_tile_bytes      = hex_align_up(g_br * DV * sizeof(__fp16), 4096);
    const size_t k_dma_bytes       = hex_align_up(Bc * size_k_row_padded, 4096);
    const size_t v_dma_bytes       = hex_align_up(Bc * size_v_row_padded, 4096);
    const size_t k_tile_bytes      = hex_align_up(Bc * DK * sizeof(__fp16), 4096);
    const size_t v_tile_bytes      = hex_align_up(Bc * DV * sizeof(__fp16), 4096);
    const size_t s_tile_bytes      = hex_align_up(g_br * Bc * sizeof(__fp16), 4096);
    const size_t d_tile_bytes      = hex_align_up(g_br * HMX_FP16_TILE_N_COLS * sizeof(__fp16), 4096);
    const size_t col_vec_bytes     = hex_align_up(g_br * sizeof(__fp16), 256);

    uint8_t * vtcm_cur = ctx->vtcm_base;
    __fp16 *  o_tiles[2], *k_tiles[2], *sp_tiles[2], *d_tiles[2], *q_buf[2];
    factx.vtcm_q_tiles = q_buf[0] = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, q_tile_bytes);
    // the pipeline holds the Q tiles of two groups; the tile-order path never uses the K / V "as fetched" buffers
    q_buf[1] = pipe ? (__fp16 *) vtcm_seq_alloc(&vtcm_cur, q_tile_bytes) : NULL;
    for (int i = 0; i < 2; ++i) {
        o_tiles[i]            = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, o_tile_bytes);
        factx.vtcm_k_fp16[i]  = pipe ? NULL : (__fp16 *) vtcm_seq_alloc(&vtcm_cur, k_dma_bytes);
        factx.vtcm_v_fp16[i]  = pipe ? NULL : (__fp16 *) vtcm_seq_alloc(&vtcm_cur, v_dma_bytes);
        k_tiles[i]            = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, k_tile_bytes);
        factx.vtcm_v_tiles[i] = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, v_tile_bytes);
        sp_tiles[i]           = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, s_tile_bytes);
        d_tiles[i]            = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, d_tile_bytes);
    }
    __fp16 * const dq = fq ? (__fp16 *) vtcm_seq_alloc(&vtcm_cur, hex_align_up(n_qrt * HMX_FP16_TILE_SIZE, 4096)) : NULL;  // all of q's diagonal tiles
    uint8_t * const ks = fk ? vtcm_seq_alloc(&vtcm_cur, hex_align_up(ks1_bytes + ks2_bytes, 4096)) : NULL;  // all of k's scale tables, run after run
    // tiles for the matrix unit go before the row vectors: everything up to here is a multiple of 4096 bytes, so they are
    // tile-aligned for every block size (after the vectors they were not, and four block sizes returned NaN)
    __fp16 * const l_tiles   = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, d_tile_bytes);
    __fp16 * const ones_tile = (__fp16 *) vtcm_seq_alloc(&vtcm_cur, 4096);
    factx.vtcm_m_vec         = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    factx.vtcm_l_vec         = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    factx.vtcm_s_rowmax      = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    factx.vtcm_p_rowsum      = (HVX_Vector *) vtcm_seq_alloc(&vtcm_cur, col_vec_bytes);
    const bool     rs        = (octx->op_params[8] >= 14 && octx->op_params[8] < 24) || octx->op_params[8] == 33;  // variant 14: row sums on the matrix unit (24, 25: back on the vector threads)
    g_look_deep              = octx->op_params[8] >= 23;
    const bool     nopack    = octx->op_params[8] == 15;  // variant 15: 14 + no K / V packing after the first query block
    factx.vtcm_hmx_scales_id = vtcm_seq_alloc(&vtcm_cur, 256);
    factx.vtcm_hmx_scales_qk = vtcm_seq_alloc(&vtcm_cur, 256);
    if ((size_t) (vtcm_cur - ctx->vtcm_base) > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    // pipelined path: with a third O buffer a group's result is stored while the next group computes. Taken only from
    // fast memory that is left over, so the block sizes stay what they were.
    __fp16 * o_spare = NULL;
    if (pipe && hex_align_up((size_t) (vtcm_cur - ctx->vtcm_base), 4096) + o_tile_bytes <= ctx->vtcm_size) {
        o_spare = (__fp16 *) (ctx->vtcm_base + hex_align_up((size_t) (vtcm_cur - ctx->vtcm_base), 4096));
    }
    if (octx->op_params[8] >= 46 && octx->op_params[8] <= 57) {  // the exponential's table, behind everything else: the block sizes stay those of variant 37
        const size_t used = hex_align_up((size_t) (vtcm_cur - ctx->vtcm_base), 4096) + (o_spare ? o_tile_bytes : 0);
        if (hex_align_up(used, FA_TAB_BYTES) + FA_TAB_BYTES > ctx->vtcm_size) {
            return -1;
        }
        if (!(octx->flags & HTP_OPFLAGS_SKIP_COMPUTE)) {
            fa_exp_tab_fill((__fp16 *) (ctx->vtcm_base + hex_align_up(used, FA_TAB_BYTES)));
            g_fa_tp = octx->op_params[8] >= 48 && octx->op_params[8] <= 57 ? octx->op_params[8] - 48 : 0;
        }
    }

    hmx_init_column_scales(factx.vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00));  // 1.0
    hmx_init_column_scales(factx.vtcm_hmx_scales_qk, hvx_vec_splat_f16(factx.scale));
    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return HTP_STATUS_OK;
    }

    dma_queue * const        dma  = ctx->dma[0];
    struct hmx_queue * const hq   = ctx->hmx_queue;
    worker_pool_context_t    wp   = ctx->worker_pool;
    const size_t n_row_tiles_g_br = g_br / HMX_FP16_TILE_N_ROWS;
    const size_t n_tiles_per_bc   = Bc / HMX_FP16_TILE_N_COLS;
    const size_t k_src_stride     = size_k_row_padded / sizeof(__fp16);
    const size_t v_src_stride     = size_v_row_padded / sizeof(__fp16);

    // only the diagonal of these tiles is ever written, so the zeros off the diagonal are set once per call
    hvx_splat_u8_a(d_tiles[0], 0, d_tile_bytes);
    hvx_splat_u8_a(d_tiles[1], 0, d_tile_bytes);

    hmx_fa_qk_job_t  qk_job[2];
    fa_look_qs_job_t qs_job[2];
    fa_look_ou_job_t ou_job[2];
    memset(qk_job, 0, sizeof(qk_job));  // k_scales: set on the pipelined path only
    fa_look_on_job_t on_job;
    for (int i = 0; i < 16; ++i) {  // weight tile: vector j = key rows 2j, 2j+1 interleaved, so lanes 0, 1 = output column 0
        ((HVX_Vector *) ones_tile)[i] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(2 * sizeof(__fp16)), Q6_Vh_vsplat_R(0x3c00), Q6_V_vzero());
    }
    memset(ou_job, 0, sizeof(ou_job));  // first = false on every path but the pipelined one
    ou_job[0].l_tiles = ou_job[1].l_tiles = rs ? l_tiles : NULL;
    ou_job[0].ones_tile = ou_job[1].ones_tile = ones_tile;

    // only inside the attention: polling through the whole layer made the linear stages slower (Waypoint layer +4 %)
    worker_pool_set_spin(wp, factx.variant == 34 || factx.variant >= 37 ? 400 : factx.variant == 35 ? 100 : factx.variant == 36 ? 1600 : 0);
    memset(g_fa_ph, 0, sizeof(g_fa_ph));
    g_look_mx_busy    = 0;
    uint64_t fa_lap_t = hex_get_cycles();

    if (pipe) {
        // One pipeline over all units (head, query block, key block).  The loop further down starts every group with
        // the matrix unit alone (first scores) and ends it the same way (last output update, normalisation) while the
        // vector threads wait.  Here the scores of the next group are computed during this group's last softmax, and
        // this group's last update and normalisation during the next group's first softmax.  Same jobs with the same
        // inputs as variant 34.  Buffers go by the parity of the running block number g, Q tiles by that of the group u.
        // Matrix-unit queue order: QK(0) QK(1) | OU(g) [FIN(u)] QK(g + 2) per block; the pops follow it.
        const uint8_t * const kt_base = (const uint8_t *) k->data, * const vt_base = (const uint8_t *) v->data;
        const size_t          kt_ct = k->nb[1] / (32 * sizeof(__fp16)), vt_ct = v->nb[1] / (32 * sizeof(__fp16));  // views of one q, k, v tensor
        const size_t          q_ct = q->nb[1] / (32 * sizeof(__fp16)), o_ct = dst->nb[1] / (32 * sizeof(__fp16));
        const uint32_t        n_qb = (uint32_t) hmx_ceil_div(neq1, Br), n_g = n_kv_heads * n_qb * n_blk;
        __fp16 * const        d_fin = l_tiles;  // not used otherwise in this variant; only its diagonal is written
        hvx_splat_u8_a(d_fin, 0, d_tile_bytes);
#define PG_HEAD(u) ((u) / n_qb)
#define PG_Q0(u)   (((u) % n_qb) * (uint32_t) Br)
#define PG_QRT(u)  hmx_ceil_div(hex_smin(Br, neq1 - PG_Q0(u)), HMX_FP16_TILE_N_ROWS)
#define PG_ROWS(b) hex_smin(Bc, ((b) < seg_blk ? nek1 : nek2) - (size_t) ((b) < seg_blk ? (b) : (b) - seg_blk) * Bc)
#define PG_KRT(b)  ((b) < seg_blk ? (size_t) (b) * (Bc / 32) : (size_t) seg_rt + (size_t) ((b) - seg_blk) * (Bc / 32))  // first row tile of key block b
#define PG_Q_FETCH(u)                                                                                                             \
    do {                                                                                                                          \
        const size_t rt_ = PG_QRT(u);                                                                                             \
        if (G * rt_ * HMX_FP16_TILE_N_ROWS < g_br) {                                                                              \
            hvx_splat_u8_a(q_buf[(u) & 1], 0, q_tile_bytes);                                                                      \
        }                                                                                                                         \
        for (uint32_t h_ = 0; h_ < G; ++h_) {                                                                                     \
            dma_queue_push(dma,                                                                                                   \
                           dma_make_ptr(q_buf[(u) & 1] + h_ * rt_ * DK * HMX_FP16_TILE_N_ROWS,                                    \
                                        (const uint8_t *) q->data +                                                               \
                                            ((size_t) (PG_Q0(u) / 32) * q_ct + (PG_HEAD(u) * G + h_) * (DK / 32)) * HMX_FP16_TILE_SIZE), \
                           (DK / 32) * HMX_FP16_TILE_SIZE, q_ct * HMX_FP16_TILE_SIZE, (DK / 32) * HMX_FP16_TILE_SIZE, rt_);       \
        }                                                                                                                         \
    } while (0)
#define PG_K_FETCH(u, b, g)                                                                                                       \
    dma_queue_push(dma,                                                                                                           \
                   dma_make_ptr(k_tiles[(g) & 1],                                                                                 \
                                kt_base + (PG_KRT(b) * kt_ct + PG_HEAD(u) * (DK / 32)) * HMX_FP16_TILE_SIZE),                     \
                   (DK / 32) * HMX_FP16_TILE_SIZE, kt_ct * HMX_FP16_TILE_SIZE, (DK / 32) * HMX_FP16_TILE_SIZE, hmx_ceil_div(PG_ROWS(b), 32))
#define PG_PUSH_QK(u, b, g)                                                                  \
    do {                                                                                     \
        hmx_fa_qk_job_t * j_ = &qk_job[(g) & 1];                                             \
        if (fq && (b) == 0) { /* a new group: its Q tiles take their factors first */        \
            qs_job[(u) & 1] = (fa_look_qs_job_t) { q_buf[(u) & 1], dq + (size_t) (PG_Q0(u) / 32) * HMX_FP16_TILE_N_ELMS, factx.vtcm_hmx_scales_id, G * PG_QRT(u), PG_QRT(u), DK / 32 }; \
            hmx_queue_push(hq, hmx_queue_make_desc(fa_look_qs_worker, &qs_job[(u) & 1]));    \
        }                                                                                    \
        j_->k_scales         = !fk ? NULL : (b) < seg_blk ? ks + (size_t) (b) * (Bc / 32) * 256 : ks + ks1_bytes + (size_t) ((b) - seg_blk) * (Bc / 32) * 256; \
        j_->q_tiles          = q_buf[(u) & 1];                                               \
        j_->k_tiles          = k_tiles[(g) & 1];                                             \
        j_->s_tiles          = sp_tiles[(g) & 1];                                            \
        j_->n_row_tiles      = G * PG_QRT(u);                                                \
        j_->n_col_tiles      = hmx_ceil_div(PG_ROWS(b), HMX_FP16_TILE_N_COLS);               \
        j_->n_dot_tiles      = DK / 32;                                                      \
        j_->n_tiles_per_bc   = n_tiles_per_bc;                                               \
        j_->hmx_scales       = factx.vtcm_hmx_scales_qk;                                     \
        hmx_queue_push(hq, hmx_queue_make_desc(fa_look_qk_worker, j_));                      \
    } while (0)

        const uint32_t u_1 = 1 / n_blk, b_1 = 1 % n_blk;  // block 1: of the first group, or the second group when all keys are one block
        if (fq) {
            dma_queue_push(dma, dma_make_ptr(dq, (const uint8_t *) fq->data), HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, n_qrt);
            dma_queue_pop(dma);
        }
        if (fk) {
            dma_queue_push(dma, dma_make_ptr(ks, (const uint8_t *) fk->data), HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, ks1_bytes / HMX_FP16_TILE_SIZE);
            dma_queue_pop(dma);
            if (n_seg > 1) {
                dma_queue_push(dma, dma_make_ptr(ks + ks1_bytes, (const uint8_t *) fk->data + k_run), HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE,
                               ks2_bytes / HMX_FP16_TILE_SIZE);
                dma_queue_pop(dma);
            }
        }
        PG_Q_FETCH(0);
        PG_K_FETCH(0, 0, 0);
        for (uint32_t h = 0; h < G + 1; ++h) {
            dma_queue_pop(dma);
        }
        PG_PUSH_QK(0, 0, 0);
        FA_LAP(0);
        if (u_1) {
            PG_Q_FETCH(1);
        }
        PG_K_FETCH(u_1, b_1, 1);
        for (uint32_t h = 0; h < (u_1 ? G : 0) + 1; ++h) {
            dma_queue_pop(dma);
        }
        PG_PUSH_QK(u_1, b_1, 1);
        FA_LAP(2);
        uint32_t n_store = 0;  // stores of the group before that are still in flight (o_spare)
        for (uint32_t g = 0; g < n_g; ++g) {
            const uint32_t u = g / n_blk, b = g % n_blk, kv_head = PG_HEAD(u), q_start = PG_Q0(u);
            const uint32_t kv_rows = PG_ROWS(b);
            const size_t   q_rt = PG_QRT(u), n_rows_g = G * q_rt * HMX_FP16_TILE_N_ROWS, n_row_tiles = G * q_rt;
            const bool     has2 = g + 2 < n_g;
            const uint32_t u2 = (g + 2) / n_blk, b2 = (g + 2) % n_blk;

            if (b == 0) {  // a new group: its running maximum and sum (the normalisation of the group before has its 1 / l)
                hvx_splat_u8_a(factx.vtcm_l_vec, 0, col_vec_bytes);
                hvx_splat_u16_a(factx.vtcm_m_vec, 0xfbff, col_vec_bytes / 2);
            }
            if (fq && b == 0) {
                hmx_queue_pop(hq);  // the group's Q factors, queued in front of its first scores
            }
            hmx_queue_pop(hq);  // QK(g)
            if (mask_h) {  // hidden keys of each query group inside this key block, whole score tiles
                for (uint32_t rt = 0; rt < G * q_rt; ++rt) {
                    const bool   second = q_start / 32 + rt % q_rt >= neq1 / 64;
                    const size_t lo = hex_smax(second ? 0 : nek1 - mask_h, (size_t) b * Bc);
                    const size_t hi = hex_smin(second ? mask_h : nek1, (size_t) b * Bc + kv_rows);
                    if (lo < hi) {
                        hvx_splat_u16_a(sp_tiles[g & 1] + (rt * n_tiles_per_bc + (lo - (size_t) b * Bc) / 32) * HMX_FP16_TILE_N_ELMS, 0xfbff,
                                        (uint32_t) ((hi - lo) / 32 * HMX_FP16_TILE_N_ELMS));
                    }
                }
            }
            FA_LAP(4);
            // fetched while softmax(g) runs: K(g + 2) (QK(g) is done), V(g) (OU(g - 2) is done), Q of the next group
            uint32_t n_fetch = DV / 32 + n_store;  // the stores were queued first: they are waited for with this block's fetches
            n_store = 0;
            if (has2) {
                PG_K_FETCH(u2, b2, g + 2);
                ++n_fetch;
            }
            for (uint32_t c_ = 0; c_ < DV / 32; ++c_) {
                dma_queue_push(dma,
                               dma_make_ptr(factx.vtcm_v_tiles[g & 1] + c_ * n_tiles_per_bc * HMX_FP16_TILE_N_ELMS,
                                            vt_base + (PG_KRT(b) * vt_ct + kv_head * (DV / 32) + c_) * HMX_FP16_TILE_SIZE),
                               HMX_FP16_TILE_SIZE, vt_ct * HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, hmx_ceil_div(kv_rows, 32));
            }
            if (has2 && b2 == 0) {
                PG_Q_FETCH(u2);
                n_fetch += G;
            }
            FA_LAP(0);  // slot 0 in this path: the transfer calls

            factx.vtcm_s_tiles = sp_tiles[g & 1];
            factx.vtcm_p_tiles = sp_tiles[g & 1];
            factx.vtcm_d_tiles = d_tiles[g & 1];
            factx.vtcm_k_tiles = k_tiles[g & 1];
            fa_softmax_args_t sargs;
            memset(&sargs, 0, sizeof(sargs));
            sargs.factx            = &factx;
            sargs.kv_rows          = kv_rows;
            sargs.n_rows_g         = n_rows_g;
            sargs.n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
            sargs.n_tiles_per_bc   = n_tiles_per_bc;
            sargs.n_row_tiles      = n_row_tiles;
            sargs.n_row_tiles_g_br = n_row_tiles_g_br;
            sargs.Bc               = Bc;
            sargs.G                = G;
            sargs.kv_head          = kv_head;
            sargs.kv_start         = b * Bc;
            sargs.q_start          = q_start;
            fa_look_fused_args_t fargs = { &sargs, NULL, NULL, (unsigned int) hex_smax(1, hex_smin(n_threads, n_rows_g / 8)) };
            if (factx.variant != 38) {
                worker_pool_run_func(wp, fa_look_fused_thread, &fargs, n_threads);
            }
            fa_ml_update_and_build_d(&factx, n_rows_g, n_row_tiles, 0);
            FA_LAP(5);
            for (uint32_t c_ = 0; c_ < n_fetch; ++c_) {
                dma_queue_pop(dma);
            }
            FA_LAP(3);

            if (b == 0) {
                if (u > 0) {
                    // the group before: its last update and its normalisation ran during this softmax
                    const __fp16 * const o_done = o_tiles[(g - 1) & 1];
                    const size_t         rt_p   = PG_QRT(u - 1);
                    hmx_queue_pop(hq);  // OU(g - 1)
                    hmx_queue_pop(hq);  // FIN(u - 1)
                    FA_LAP(4);
                    for (uint32_t h = 0; h < G; ++h) {
                        dma_queue_push(dma,
                                       dma_make_ptr((uint8_t *) dst->data +
                                                        ((size_t) (PG_Q0(u - 1) / 32) * o_ct + (PG_HEAD(u - 1) * G + h) * (DV / 32)) * HMX_FP16_TILE_SIZE,
                                                    o_done + h * rt_p * DV * HMX_FP16_TILE_N_ROWS),
                                       o_ct * HMX_FP16_TILE_SIZE, (DV / 32) * HMX_FP16_TILE_SIZE, (DV / 32) * HMX_FP16_TILE_SIZE, rt_p);
                    }
                    if (o_spare) {
                        n_store = G;  // OU(g) writes the spare; these tiles are next written after block g + 1's fetches
                    } else {
                        for (uint32_t h = 0; h < G; ++h) {
                            dma_queue_pop(dma);  // stored before OU(g) below writes these tiles
                        }
                    }
                }
                FA_LAP(6);
            }
            fa_look_ou_job_t * ou = &ou_job[g & 1];
            ou->first            = b == 0;  // O of this group starts at 0: nothing to zero, nothing to rescale
            ou->o_prev           = o_spare && b == 1 ? o_spare : o_tiles[g & 1];
            ou->o_curr           = o_spare && b == 0 ? o_spare : o_tiles[(g + 1) & 1];
            ou->p_tiles          = sp_tiles[g & 1];
            ou->v_tiles          = factx.vtcm_v_tiles[g & 1];
            ou->d_tiles          = d_tiles[g & 1];
            ou->hmx_scales       = factx.vtcm_hmx_scales_id;
            ou->n_row_tiles      = n_row_tiles;
            ou->n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
            ou->n_row_tiles_g_br = n_row_tiles_g_br;
            ou->n_tiles_per_bc   = n_tiles_per_bc;
            ou->DV_tiles         = DV / 32;
            hmx_queue_push(hq, hmx_queue_make_desc(fa_look_ou_worker, ou));
            FA_LAP(2);  // slot 2 in this path: pushes to the matrix-unit queue
            if (b == n_blk - 1) {
                // O = diag(1/l) @ O of this group, queued behind its last update: o_tiles[(g + 1) & 1] -> o_tiles[g & 1]
                factx.vtcm_d_tiles = d_fin;
                fa_build_d_diag_inv_l(&factx, n_row_tiles, 0);
                on_job.o_prev           = ou->o_curr;  // o_tiles[(g + 1) & 1], or the spare when the group is one block
                on_job.o_curr           = o_tiles[g & 1];
                on_job.d_tiles          = d_fin;
                on_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                on_job.n_row_tiles      = n_row_tiles;
                on_job.n_row_tiles_g_br = n_row_tiles_g_br;
                on_job.DV_tiles         = DV / 32;
                FA_LAP(6);
                hmx_queue_push(hq, hmx_queue_make_desc(fa_look_on_worker, &on_job));
            }
            if (has2) {
                PG_PUSH_QK(u2, b2, g + 2);  // S buffer g & 1: queued behind OU(g), which reads it as P
            }
            FA_LAP(2);
            if (b > 0) {
                hmx_queue_pop(hq);  // OU(g - 1)
            }
            FA_LAP(4);
        }
        for (; n_store; --n_store) {
            dma_queue_pop(dma);  // one key block per group: the last block queued the stores of the group before
        }
        {
            const uint32_t       u_l = n_g / n_blk - 1;
            const __fp16 * const o_done = o_tiles[(n_g - 1) & 1];
            const size_t         rt_p   = PG_QRT(u_l);
            hmx_queue_pop(hq);  // OU(last)
            hmx_queue_pop(hq);  // FIN(last group)
            FA_LAP(4);
            for (uint32_t h = 0; h < G; ++h) {
                dma_queue_push(dma,
                               dma_make_ptr((uint8_t *) dst->data +
                                                ((size_t) (PG_Q0(u_l) / 32) * o_ct + (PG_HEAD(u_l) * G + h) * (DV / 32)) * HMX_FP16_TILE_SIZE,
                                            o_done + h * rt_p * DV * HMX_FP16_TILE_N_ROWS),
                               o_ct * HMX_FP16_TILE_SIZE, (DV / 32) * HMX_FP16_TILE_SIZE, (DV / 32) * HMX_FP16_TILE_SIZE, rt_p);
            }
            for (uint32_t h = 0; h < G; ++h) {
                dma_queue_pop(dma);
            }
            FA_LAP(6);
        }
#undef PG_HEAD
#undef PG_Q0
#undef PG_QRT
#undef PG_ROWS
#undef PG_KRT
#undef PG_Q_FETCH
#undef PG_K_FETCH
#undef PG_PUSH_QK
    } else
    for (uint32_t ib3 = 0; ib3 < neq3; ++ib3) {
        for (uint32_t kv_head = 0; kv_head < n_kv_heads; ++kv_head) {
            const uint8_t * k_head = (const uint8_t *) k->data + kv_head * k->nb[2] + (ib3 / (neq3 / k->ne[3])) * k->nb[3];
            const uint8_t * v_head = (const uint8_t *) v->data + kv_head * v->nb[2] + (ib3 / (neq3 / v->ne[3])) * v->nb[3];

            for (uint32_t q_start = 0; q_start < neq1; q_start += Br) {
                const uint32_t n_q_rows    = hex_smin(Br, neq1 - q_start);
                const size_t   q_rt        = hmx_ceil_div(n_q_rows, HMX_FP16_TILE_N_ROWS);  // tile order: row tiles per head
                const size_t   n_rows_g    = tio ? G * q_rt * HMX_FP16_TILE_N_ROWS : n_q_rows * G;
                const size_t   n_row_tiles = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS) / HMX_FP16_TILE_N_ROWS;
                const uint32_t n_sm_vecs   = (uint32_t) hmx_ceil_div(n_rows_g, 64);

                if (n_rows_g < g_br) {
                    hvx_splat_u8_a(factx.vtcm_q_tiles, 0, q_tile_bytes);
                }
                if (tio) {
                    // the head's DK / 32 tiles of every row tile, back to back as the QK job reads them
                    const size_t q_ct = q->nb[1] / (32 * sizeof(__fp16));  // tiles from one row tile to the next (a view may be wider than q)
                    for (uint32_t h = 0; h < G; ++h) {
                        dma_queue_push(dma,
                                       dma_make_ptr(factx.vtcm_q_tiles + h * q_rt * DK * HMX_FP16_TILE_N_ROWS,
                                                    (const uint8_t *) q->data +
                                                        ((size_t) (q_start / 32) * q_ct + (kv_head * G + h) * (DK / 32)) * HMX_FP16_TILE_SIZE),
                                       (DK / 32) * HMX_FP16_TILE_SIZE, q_ct * HMX_FP16_TILE_SIZE, (DK / 32) * HMX_FP16_TILE_SIZE, q_rt);
                    }
                    for (uint32_t h = 0; h < G; ++h) {
                        dma_queue_pop(dma);
                    }
                } else {
                    fa_phase_q_load(&factx, q, q_start, kv_head, ib3, n_rows_g);
                }
                hvx_splat_u8_a(factx.vtcm_l_vec, 0, col_vec_bytes);
                hvx_splat_u16_a(factx.vtcm_m_vec, 0xfbff, col_vec_bytes / 2);
                hvx_splat_u8_a(o_tiles[0], 0, o_tile_bytes);
                if (rs) {
                    hvx_splat_u8_a(l_tiles, 0, d_tile_bytes);
                }
                FA_LAP(0);

// buffers are picked by block parity: block b uses index b & 1 of every pair
#define LOOK_ROWS(b) hex_smin(Bc, nek1 - (b) * Bc)
#define LOOK_DMA_K(b)                                                                                                                \
    dma_queue_push(dma, dma_make_ptr(factx.vtcm_k_fp16[(b) & 1], k_head + (size_t) (b) * Bc * k->nb[1]), size_k_row_padded, k->nb[1], \
                   size_k_row, LOOK_ROWS(b))
#define LOOK_DMA_V(b)                                                                                                                \
    dma_queue_push(dma, dma_make_ptr(factx.vtcm_v_fp16[(b) & 1], v_head + (size_t) (b) * Bc * v->nb[1]), size_v_row_padded, v->nb[1], \
                   size_v_row, LOOK_ROWS(b))
#define LOOK_PACK_K_PUSH_QK(b)                                                               \
    do {                                                                                     \
        factx.vtcm_k_tiles = k_tiles[(b) & 1];                                               \
        if (!(nopack && q_start > 0)) {                                                      \
            fa_phase_k_interleave(&factx, LOOK_ROWS(b), k_src_stride, (b) & 1);              \
        }                                                                                    \
        LOOK_PUSH_QK(b);                                                                     \
    } while (0)
#define LOOK_PUSH_QK(b)                                                                      \
    do {                                                                                     \
        hmx_fa_qk_job_t * j_ = &qk_job[(b) & 1];                                             \
        j_->q_tiles          = factx.vtcm_q_tiles;                                           \
        j_->k_tiles          = k_tiles[(b) & 1];                                             \
        j_->s_tiles          = sp_tiles[(b) & 1];                                            \
        j_->n_row_tiles      = n_row_tiles;                                                  \
        j_->n_col_tiles      = hmx_ceil_div(LOOK_ROWS(b), HMX_FP16_TILE_N_COLS);             \
        j_->n_dot_tiles      = DK / 32;                                                      \
        j_->n_tiles_per_bc   = n_tiles_per_bc;                                               \
        j_->hmx_scales       = factx.vtcm_hmx_scales_qk;                                     \
        hmx_queue_push(hq, hmx_queue_make_desc(fa_look_qk_worker, j_));                      \
    } while (0)

                if (tio) {
                    // K block b goes straight to where the QK job reads it, V block b to where the O update reads it.
                    // K(b + 2) and V(b) are fetched while softmax(b) runs: at that point QK(b) and O_update(b - 2) are done.
                    const uint8_t * const kt_base = (const uint8_t *) k->data, * const vt_base = (const uint8_t *) v->data;
                    const size_t          kt_ct = k->nb[1] / (32 * sizeof(__fp16)), vt_ct = v->nb[1] / (32 * sizeof(__fp16));  // views of one q, k, v tensor
#define LOOK_T_K(b)                                                                                                                       \
    dma_queue_push(dma,                                                                                                                   \
                   dma_make_ptr(k_tiles[(b) & 1],                                                                                         \
                                kt_base + ((size_t) (b) * (Bc / 32) * kt_ct + kv_head * (DK / 32)) * HMX_FP16_TILE_SIZE),                 \
                   (DK / 32) * HMX_FP16_TILE_SIZE, kt_ct * HMX_FP16_TILE_SIZE, (DK / 32) * HMX_FP16_TILE_SIZE, hmx_ceil_div(LOOK_ROWS(b), 32))
#define LOOK_T_V(b)                                                                                                                       \
    for (uint32_t c_ = 0; c_ < DV / 32; ++c_) {                                                                                           \
        dma_queue_push(dma,                                                                                                               \
                       dma_make_ptr(factx.vtcm_v_tiles[(b) & 1] + c_ * n_tiles_per_bc * HMX_FP16_TILE_N_ELMS,                              \
                                    vt_base + ((size_t) (b) * (Bc / 32) * vt_ct + kv_head * (DV / 32) + c_) * HMX_FP16_TILE_SIZE),        \
                       HMX_FP16_TILE_SIZE, vt_ct * HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, hmx_ceil_div(LOOK_ROWS(b), 32));               \
    }
                    LOOK_T_K(0);
                    LOOK_T_K(1);
                    dma_queue_pop(dma);
                    dma_queue_pop(dma);
                    LOOK_PUSH_QK(0);
                    LOOK_PUSH_QK(1);
                    FA_LAP(2);
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        const uint32_t kv_rows = LOOK_ROWS(b);
                        const bool     has_k2  = b + 2 < n_blk;

                        hmx_queue_pop(hq);  // QK(b)
                        if (mask_h) {  // hidden keys of each query group inside this key block, whole score tiles
                            for (uint32_t rt = 0; rt < G * q_rt; ++rt) {
                                const bool   second = q_start / 32 + rt % q_rt >= neq1 / 64;
                                const size_t lo = hex_smax(second ? 0 : nek1 - mask_h, (size_t) b * Bc);
                                const size_t hi = hex_smin(second ? mask_h : nek1, (size_t) b * Bc + kv_rows);
                                if (lo < hi) {
                                    hvx_splat_u16_a(sp_tiles[b & 1] + (rt * n_tiles_per_bc + (lo - (size_t) b * Bc) / 32) * HMX_FP16_TILE_N_ELMS, 0xfbff,
                                                    (uint32_t) ((hi - lo) / 32 * HMX_FP16_TILE_N_ELMS));
                                }
                            }
                        }
                        FA_LAP(4);
                        if (has_k2) {
                            LOOK_T_K(b + 2);
                        }
                        LOOK_T_V(b);
                        FA_LAP(3);

                        factx.vtcm_s_tiles = sp_tiles[b & 1];
                        factx.vtcm_p_tiles = sp_tiles[b & 1];
                        factx.vtcm_d_tiles = d_tiles[b & 1];
                        factx.vtcm_k_tiles = k_tiles[b & 1];
                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx            = &factx;
                        sargs.kv_rows          = kv_rows;
                        sargs.n_rows_g         = n_rows_g;
                        sargs.n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        sargs.n_tiles_per_bc   = n_tiles_per_bc;
                        sargs.n_row_tiles      = n_row_tiles;
                        sargs.n_row_tiles_g_br = n_row_tiles_g_br;
                        sargs.Bc               = Bc;
                        sargs.G                = G;
                        sargs.kv_head          = kv_head;
                        sargs.kv_start         = b * Bc;
                        sargs.q_start          = q_start;
                        sargs.ib3              = ib3;
                        fa_look_fused_args_t fargs = { &sargs, NULL, NULL,
                                                       (unsigned int) hex_smax(1, hex_smin(n_threads, factx.variant >= 32 ? n_rows_g / 8 : n_sm_vecs)) };
                        if (factx.variant != 29) {
                            worker_pool_run_func(wp, fa_look_fused_thread, &fargs, n_threads);
                        }
                        fa_ml_update_and_build_d(&factx, n_rows_g, n_row_tiles, 0);
                        FA_LAP(5);
                        for (uint32_t c_ = 0; c_ < DV / 32 + (has_k2 ? 1 : 0); ++c_) {
                            dma_queue_pop(dma);
                        }
                        FA_LAP(3);

                        fa_look_ou_job_t * ou = &ou_job[b & 1];
                        ou->o_prev           = o_tiles[b & 1];
                        ou->o_curr           = o_tiles[(b + 1) & 1];
                        ou->p_tiles          = sp_tiles[b & 1];
                        ou->v_tiles          = factx.vtcm_v_tiles[b & 1];
                        ou->d_tiles          = d_tiles[b & 1];
                        ou->hmx_scales       = factx.vtcm_hmx_scales_id;
                        ou->n_row_tiles      = n_row_tiles;
                        ou->n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        ou->n_row_tiles_g_br = n_row_tiles_g_br;
                        ou->n_tiles_per_bc   = n_tiles_per_bc;
                        ou->DV_tiles         = DV / 32;
                        hmx_queue_push(hq, hmx_queue_make_desc(fa_look_ou_worker, ou));
                        if (has_k2) {
                            LOOK_PUSH_QK(b + 2);
                        }
                        if (b > 0) {
                            hmx_queue_pop(hq);  // O_update(b-1)
                        }
                        FA_LAP(4);
                    }
#undef LOOK_T_K
#undef LOOK_T_V
                } else if (fused) {
                    // Fetch order is V(b + 1), K(b + 3) per block; the pops below follow it.
                    LOOK_DMA_K(0);
                    LOOK_DMA_K(1);
                    LOOK_DMA_V(0);
                    dma_queue_pop(dma);
                    LOOK_PACK_K_PUSH_QK(0);
                    dma_queue_pop(dma);
                    LOOK_PACK_K_PUSH_QK(1);
                    if (n_blk > 2) {
                        LOOK_DMA_K(2);
                    }
                    FA_LAP(2);
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        const uint32_t kv_rows = LOOK_ROWS(b);
                        const bool     has_k2  = b + 2 < n_blk;

                        hmx_queue_pop(hq);  // QK(b): S(b) is complete; K tiles b & 1 and V tiles b & 1 are free
                        FA_LAP(4);
                        dma_queue_pop(dma);  // V(b)
                        if (has_k2) {
                            dma_queue_pop(dma);  // K(b+2)
                        }
                        if (b + 1 < n_blk) {
                            LOOK_DMA_V(b + 1);
                        }
                        if (b + 3 < n_blk) {
                            LOOK_DMA_K(b + 3);
                        }
                        FA_LAP(3);

                        factx.vtcm_s_tiles = sp_tiles[b & 1];
                        factx.vtcm_p_tiles = sp_tiles[b & 1];
                        factx.vtcm_d_tiles = d_tiles[b & 1];
                        factx.vtcm_k_tiles = k_tiles[b & 1];
                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx            = &factx;
                        sargs.kv_rows          = kv_rows;
                        sargs.n_rows_g         = n_rows_g;
                        sargs.n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        sargs.n_tiles_per_bc   = n_tiles_per_bc;
                        sargs.n_row_tiles      = n_row_tiles;
                        sargs.n_row_tiles_g_br = n_row_tiles_g_br;
                        sargs.Bc               = Bc;
                        sargs.G                = G;
                        sargs.kv_head          = kv_head;
                        sargs.kv_start         = b * Bc;
                        sargs.q_start          = q_start;
                        sargs.ib3              = ib3;
                        fa_v_int_args_t      vargs = { &factx, (int) kv_rows, v_src_stride, b & 1, n_tiles_per_bc };
                        fa_k_int_args_t      kargs = { &factx, has_k2 ? (int) LOOK_ROWS(b + 2) : 0, k_src_stride, b & 1 };
                        fa_look_fused_args_t fargs = { &sargs, &vargs, has_k2 ? &kargs : NULL,
                                                       (unsigned int) hex_smax(1, hex_smin(n_threads, n_sm_vecs)) };
                        worker_pool_run_func(wp, fa_look_fused_thread, &fargs, n_threads);
                        fa_ml_update_and_build_d(&factx, n_rows_g, n_row_tiles, 0);
                        FA_LAP(5);

                        fa_look_ou_job_t * ou = &ou_job[b & 1];
                        ou->o_prev           = o_tiles[b & 1];
                        ou->o_curr           = o_tiles[(b + 1) & 1];
                        ou->p_tiles          = sp_tiles[b & 1];
                        ou->v_tiles          = factx.vtcm_v_tiles[b & 1];
                        ou->d_tiles          = d_tiles[b & 1];
                        ou->hmx_scales       = factx.vtcm_hmx_scales_id;
                        ou->n_row_tiles      = n_row_tiles;
                        ou->n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        ou->n_row_tiles_g_br = n_row_tiles_g_br;
                        ou->n_tiles_per_bc   = n_tiles_per_bc;
                        ou->DV_tiles         = DV / 32;
                        hmx_queue_push(hq, hmx_queue_make_desc(fa_look_ou_worker, ou));
                        if (has_k2) {
                            LOOK_PUSH_QK(b + 2);  // S buffer b & 1: queued behind O_update(b), which reads it as P
                        }
                        if (b > 0) {
                            hmx_queue_pop(hq);  // O_update(b-1)
                        }
                        FA_LAP(4);
                    }
                } else {
                // start: the first two QK products are queued before the first softmax
                LOOK_DMA_K(0);
                LOOK_DMA_V(0);
                LOOK_DMA_K(1);
                dma_queue_pop(dma);
                dma_queue_pop(dma);
                LOOK_PACK_K_PUSH_QK(0);
                dma_queue_pop(dma);
                LOOK_PACK_K_PUSH_QK(1);
                FA_LAP(2);
                fa_phase_v_interleave(&factx, LOOK_ROWS(0), v_src_stride, 0, n_tiles_per_bc);
                if (n_blk > 2) {
                    LOOK_DMA_K(2);
                }
                LOOK_DMA_V(1);
                FA_LAP(3);

                for (uint32_t b = 0; b < n_blk; ++b) {
                    const uint32_t kv_rows = LOOK_ROWS(b);

                    hmx_queue_pop(hq);  // QK(b): S(b) is complete
                    FA_LAP(4);

                    // softmax(b) in place, then the running max / sum and the diagonal tiles
                    factx.vtcm_s_tiles = sp_tiles[b & 1];
                    factx.vtcm_p_tiles = sp_tiles[b & 1];
                    factx.vtcm_d_tiles = d_tiles[b & 1];
                    fa_softmax_args_t sargs;
                    memset(&sargs, 0, sizeof(sargs));
                    sargs.factx            = &factx;
                    sargs.kv_rows          = kv_rows;
                    sargs.n_rows_g         = n_rows_g;
                    sargs.n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                    sargs.n_tiles_per_bc   = n_tiles_per_bc;
                    sargs.n_row_tiles      = n_row_tiles;
                    sargs.n_row_tiles_g_br = n_row_tiles_g_br;
                    sargs.Bc               = Bc;
                    sargs.G                = G;
                    sargs.kv_head          = kv_head;
                    sargs.kv_start         = b * Bc;
                    sargs.q_start          = q_start;
                    sargs.ib3              = ib3;
                    if (n_sm_vecs >= 2) {
                        worker_pool_run_func(wp, fa_softmax_tile_4, &sargs, hex_smin(n_threads, n_sm_vecs));
                    } else {
                        fa_softmax_tile_4(1, 0, &sargs);
                    }
                    fa_ml_update_and_build_d(&factx, n_rows_g, n_row_tiles, 0);  // 0: diagonal tiles back to back
                    FA_LAP(5);

                    fa_look_ou_job_t * ou = &ou_job[b & 1];
                    ou->o_prev           = o_tiles[b & 1];
                    ou->o_curr           = o_tiles[(b + 1) & 1];
                    ou->p_tiles          = sp_tiles[b & 1];
                    ou->v_tiles          = factx.vtcm_v_tiles[b & 1];
                    ou->d_tiles          = d_tiles[b & 1];
                    ou->hmx_scales       = factx.vtcm_hmx_scales_id;
                    ou->n_row_tiles      = n_row_tiles;
                    ou->n_col_tiles      = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                    ou->n_row_tiles_g_br = n_row_tiles_g_br;
                    ou->n_tiles_per_bc   = n_tiles_per_bc;
                    ou->DV_tiles         = DV / 32;
                    hmx_queue_push(hq, hmx_queue_make_desc(fa_look_ou_worker, ou));
                    if (b > 0) {
                        hmx_queue_pop(hq);  // O_update(b-1): its V tiles and D tiles are free again
                    }
                    FA_LAP(4);

                    // fetched data for the two packs below, then the next fetches
                    if (b + 2 < n_blk) {
                        dma_queue_pop(dma);  // K(b+2)
                    }
                    if (b + 1 < n_blk) {
                        dma_queue_pop(dma);  // V(b+1)
                    }
                    if (b + 3 < n_blk) {
                        LOOK_DMA_K(b + 3);
                    }
                    if (b + 2 < n_blk) {
                        LOOK_DMA_V(b + 2);
                    }
                    if (b + 1 < n_blk) {
                        fa_phase_v_interleave(&factx, LOOK_ROWS(b + 1), v_src_stride, (b + 1) & 1, n_tiles_per_bc);
                    }
                    FA_LAP(3);
                    if (b + 2 < n_blk) {
                        LOOK_PACK_K_PUSH_QK(b + 2);  // S buffer b & 1: queued behind O_update(b), which reads it as P
                    }
                    FA_LAP(2);
                }
                }  // !fused
                hmx_queue_pop(hq);  // O_update(n_blk - 1): the result is in o_tiles[n_blk & 1]
                FA_LAP(4);

                // O = diag(1/l) @ O
                factx.vtcm_d_tiles = d_tiles[0];
                if (rs) {
                    fa_look_l_from_tiles(&factx, l_tiles, n_row_tiles);
                }
                fa_build_d_diag_inv_l(&factx, n_row_tiles, 0);
                on_job.o_prev           = o_tiles[n_blk & 1];
                on_job.o_curr           = o_tiles[(n_blk + 1) & 1];
                on_job.d_tiles          = d_tiles[0];
                on_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                on_job.n_row_tiles      = n_row_tiles;
                on_job.n_row_tiles_g_br = n_row_tiles_g_br;
                on_job.DV_tiles         = DV / 32;
                hmx_queue_push(hq, hmx_queue_make_desc(fa_look_on_worker, &on_job));
                hmx_queue_pop(hq);
                if (tio) {
                    const size_t o_ct = dst->nb[1] / (32 * sizeof(__fp16));
                    for (uint32_t h = 0; h < G; ++h) {
                        dma_queue_push(dma,
                                       dma_make_ptr((uint8_t *) dst->data +
                                                        ((size_t) (q_start / 32) * o_ct + (kv_head * G + h) * (DV / 32)) * HMX_FP16_TILE_SIZE,
                                                    o_tiles[(n_blk + 1) & 1] + h * q_rt * DV * HMX_FP16_TILE_N_ROWS),
                                       o_ct * HMX_FP16_TILE_SIZE, (DV / 32) * HMX_FP16_TILE_SIZE, (DV / 32) * HMX_FP16_TILE_SIZE, q_rt);
                    }
                    for (uint32_t h = 0; h < G; ++h) {
                        dma_queue_pop(dma);  // the O tiles are reused by the next query block
                    }
                } else {
                    fa_phase_o_store(&factx, dst, o_tiles[(n_blk + 1) & 1], q_start, kv_head, ib3, n_rows_g);
                }
                FA_LAP(6);
#undef LOOK_ROWS
#undef LOOK_DMA_K
#undef LOOK_DMA_V
#undef LOOK_PACK_K_PUSH_QK
            }
        }
    }

    worker_pool_set_spin(wp, 0);
    extern int g_hmx_hold;
    if (!g_hmx_hold) {
        hmx_queue_suspend(hq);
    }
    extern int g_op_direct;
    g_op_direct = pipe && tio;  // Q, K, V in and O out through the transfer engine
    g_fa_ph[1] = g_look_mx_busy;  // slot 1 in this path: cycles the matrix unit was busy (fetch waits are inside slots 2 and 3)
    g_fa_ph[7] = ((uint64_t) (((uint32_t) factx.variant << 28) | (factx.n_threads << 24) | ((uint32_t) Br << 12) | (uint32_t) (Bc / 32))) << 4;
    return HTP_STATUS_OK;
}

// for the whole-layer op (wm-linear.h, layout bit 512), which is compiled in matmul-ops.c
int hmx_fa_look_ext(struct htp_ops_context * octx);
int hmx_fa_look_ext(struct htp_ops_context * octx) {
    return hmx_fa_look(octx);
}

// Fast memory the kernel asks for when nothing limits its blocks: given at least this much it picks the same blocks
// (the whole-layer op parks weight chunks of its next stages in the rest while the attention runs)
size_t hmx_fa_look_need(size_t G, size_t DK, size_t DV, size_t qo_len, size_t kv_len);
size_t hmx_fa_look_need(size_t G, size_t DK, size_t DV, size_t qo_len, size_t kv_len) {
    const size_t br_unit = hmx_ceil_div(HMX_FP16_TILE_N_ROWS, G);
    return fa_look_vtcm_usage(G, DK, DV, qo_len >= br_unit ? hex_align_down(qo_len, br_unit) : br_unit, hex_align_down(kv_len / 2, 64));
}

#endif  // HMX_FA_USE_EXP2_HF
#endif  // FA_LOOK_H

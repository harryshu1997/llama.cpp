// Overlap test (experiment 2026-12-12): while the vector threads run the softmax of a block, the matrix unit
// repeats that block's QK^T into a scratch buffer. Kept in its own file so the kernel's own code is compiled as before.
#include <stddef.h>
#include <stdint.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>

#include "hex-utils.h"
#include "hmx-queue.h"
#include "hmx-utils.h"

extern uint64_t g_fa_ph[8];

static struct {
    const __fp16 * q_tiles;
    const __fp16 * k_tiles;
    __fp16 *       s_tiles;
    size_t         n_row_tiles, n_col_tiles, n_dot_tiles, n_tiles_per_bc;
    uint8_t *      hmx_scales;
    int            reps;
} g_co;

static void fa_corun_worker(void * data) {
    (void) data;
    Q6_bias_mxmem2_A((void *) g_co.hmx_scales);
    for (int rep = 0; rep < g_co.reps; ++rep) {
        for (size_t r = 0; r < g_co.n_row_tiles; ++r) {
            for (size_t c = 0; c < g_co.n_col_tiles; ++c) {
                const __fp16 * row_tiles = g_co.q_tiles + r * HMX_FP16_TILE_N_ROWS * g_co.n_dot_tiles * HMX_FP16_TILE_N_COLS;
                const __fp16 * col_tiles = g_co.k_tiles + c * HMX_FP16_TILE_N_COLS * g_co.n_dot_tiles * HMX_FP16_TILE_N_COLS;
                __fp16 *       out_tile  = g_co.s_tiles + (r * g_co.n_tiles_per_bc + c) * HMX_FP16_TILE_N_ELMS;
                for (size_t k = 0; k < g_co.n_dot_tiles; ++k) {
                    Q6_activation_hf_mxmem_RR((unsigned int) row_tiles, 2047);
                    Q6_weight_hf_mxmem_RR((unsigned int) col_tiles, 2047);
                    row_tiles += HMX_FP16_TILE_N_ELMS;
                    col_tiles += HMX_FP16_TILE_N_ELMS;
                }
                Q6_mxmem_AR_after_hf(out_tile, 0);
            }
        }
    }
}

void fa_corun_push(struct hmx_queue * q, const __fp16 * q_tiles, const __fp16 * k_tiles, __fp16 * s_tiles, size_t n_row_tiles, size_t n_col_tiles,
                   size_t n_dot_tiles, size_t n_tiles_per_bc, uint8_t * hmx_scales, int reps) {
    g_co.q_tiles = q_tiles; g_co.k_tiles = k_tiles; g_co.s_tiles = s_tiles;
    g_co.n_row_tiles = n_row_tiles; g_co.n_col_tiles = n_col_tiles; g_co.n_dot_tiles = n_dot_tiles; g_co.n_tiles_per_bc = n_tiles_per_bc;
    g_co.hmx_scales = hmx_scales; g_co.reps = reps;
    hmx_queue_push(q, hmx_queue_make_desc(fa_corun_worker, NULL));
}

void fa_corun_pop(struct hmx_queue * q) {
    const uint64_t t0 = hex_get_cycles();
    hmx_queue_pop(q);
    const uint64_t dt = hex_get_cycles() - t0;
    g_fa_ph[1] += dt;  // time the matrix unit still needed after the softmax ended
    g_fa_ph[5] -= dt;  // the caller's lap adds it to the softmax slot
}

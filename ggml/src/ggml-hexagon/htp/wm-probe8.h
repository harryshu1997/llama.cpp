// wm-probe8.h: speed of 8-bit products on the matrix unit (timing probe, only with -DHTP_PROBE_HMX8: every op of wm-linear.h then runs this instead).
// u8 activation tiles (2 KB: 64 rows x 32 inputs) times s8 weight tiles (1 KB: 32 x 32) against fp16 (2 KB each, 32 rows).
// Call 0 of 3: slots 0 - 6 = cycles * 1000 per activation tile, see v; call 1: wrong 16-bit results of 2048 in slot 0; call 2: weights of fewer bits:
// slots 0 - 6 = 8 bit, 4 bit, 4 bit :2x (two sets of 32 outputs), 2 bit, 1 bit, 8 bit and 2 bit on the same inputs, 8 bit and 4 bit.
#define P8_K 48
#define P8_R 8
#define P8_N 32
typedef struct {
    uint8_t *  a, * o;
    int8_t *   w;
    uint32_t * t;  // tables of 64 words: high byte, low byte, fp16
    int        v;
    uint64_t   cyc;
} p8_t;

// the products and stores as small functions: as one loop nest the compiler did not finish
static void __attribute__((noinline)) p8_hf(uint32_t a, uint32_t w, uint32_t n) {
    Q6_activation_hf_mxmem_RR_deep(a, n * 2048 - 1);
    Q6_weight_hf_mxmem_RR(w, n * 2048 - 1);
}
static void __attribute__((noinline)) p8_ub(uint32_t a, uint32_t w, uint32_t n) {
    Q6_activation_ub_mxmem_RR_deep(a, n * 2048 - 1);
    Q6_weight_b_mxmem_RR(w, n * 1024 - 1);
}
static void __attribute__((noinline)) p8_n(uint32_t a, uint32_t w, uint32_t n) {
    Q6_activation_ub_mxmem_RR_deep(a, n * 2048 - 1);
    Q6_weight_n_mxmem_RR(w, n * 512 - 1);
}
static void __attribute__((noinline)) p8_n2x(uint32_t a, uint32_t w, uint32_t n) {
    Q6_activation_ub_mxmem_RR_deep(a, n * 2048 - 1);
    Q6_weight_n_mxmem_RR_2x(w, n * 1024 - 1);
}
static void __attribute__((noinline)) p8_c(uint32_t a, uint32_t w, uint32_t n) {
    Q6_activation_ub_mxmem_RR_deep(a, n * 2048 - 1);
    Q6_weight_c_mxmem_RR(w, n * 256 - 1);
}
static void __attribute__((noinline)) p8_sbit(uint32_t a, uint32_t w, uint32_t n) {
    Q6_activation_ub_mxmem_RR_deep(a, n * 2048 - 1);
    Q6_weight_sbit_mxmem_RR(w, n * 128 - 1);
}
static void __attribute__((noinline)) p8_begin(const uint32_t * t) {
    Q6_bias_mxmem2_A((void *) t);
    Q6_mxclracc();
}
static void __attribute__((noinline)) p8_out16(uint32_t o, const uint32_t * t) {
    Q6_mxmem_AR_after_retain_sat_ub((void *) o, 0);
    Q6_bias_mxmem2_A((void *) (t + 64));
    Q6_mxmem_AR_after_ub((void *) (o + 2048), 0);
}
static void __attribute__((noinline)) p8_out8(uint32_t o) {
    Q6_mxmem_AR_after_sat_ub((void *) o, 0);
}

static void __attribute__((optnone, noinline)) p8_job(void * data) {
    p8_t *         p  = (p8_t *) data;
    const int      v  = p->v;
    const uint64_t t0 = hex_get_cycles();
    for (int rep = 0; rep < 4; ++rep) {
        for (int i = 0; i < P8_R; ++i) {
            for (int j = 0; j < P8_N; ++j) {
                const uint32_t a = (uint32_t) p->a + i * P8_K * 2048, o = (uint32_t) p->o + (i * P8_N + j) * 4096, w = (uint32_t) p->w;
                if (v == 0 || v == 3) {  // fp16, with / without the store
                    if (!j) {
                        hmx_job_begin(p->t + 128);
                    }
                    p8_hf(a, w + j * P8_K * 2048, 24);
                    p8_hf(a + 24 * 2048, w + (j * P8_K + 24) * 2048, 24);
                    if (v == 0) {
                        hmx_store_hf((void *) o);
                    }
                    continue;
                }
                p8_begin(p->t);
                if (v >= 10) {
                    for (uint32_t k = 0; k < P8_K; k += 24) {
                        const uint32_t ak = a + k * 2048, wk = w + (j * P8_K + k) * 128;  // same start for all formats
                        if (v == 10 || v == 15 || v == 16) {
                            p8_ub(ak, wk, 24);
                        }
                        if (v == 11 || v == 16) {
                            p8_n(ak, wk, 24);
                        }
                        if (v == 12) {
                            p8_n2x(ak, wk, 24);
                        }
                        if (v == 13 || v == 15) {
                            p8_c(ak, wk, 24);
                        }
                        if (v == 14) {
                            p8_sbit(ak, wk, 24);
                        }
                    }
                    p8_out16(o, p->t);
                    continue;
                }
                p8_ub(a, w + j * P8_K * 1024, 24);
                p8_ub(a + 24 * 2048, w + (j * P8_K + 24) * 1024, 24);
                if (v == 5) {  // one more tile: the zero points of the rows
                    p8_ub(a, w, 1);
                }
                if (v == 2) {
                    p8_out8(o);
                } else if (v != 4) {
                    p8_out16(o, p->t);
                }
                if (v == 6) {  // the 32 widest inputs in fp16: two row tiles, one input tile
                    hmx_job_begin(p->t + 128);
                    p8_hf(a, w + j * 2048, 1);
                    hmx_store_hf((void *) o);
                    p8_hf(a + 2048, w + j * 2048, 1);
                    hmx_store_hf((void *) (o + 2048));
                }
            }
        }
    }
    p->cyc = hex_get_cycles() - t0;
}

static int __attribute__((optnone, noinline)) p8_probe(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    static int           calls;
    uint8_t *            m = (uint8_t *) ctx->vtcm_base;
    p8_t p = { m, m + 0x100000 + 0x300000, (int8_t *) m + 0x100000, (uint32_t *) (m + 0x100000 + 0x300000 + 0x100000), 0, 0 };
    uint32_t             x = 1;
    for (uint32_t i = 0; i < 0x400000; ++i) {
        x    = x * 1103515245u + 12345u;
        m[i] = x >> 16;
    }
    for (int i = 0; i < 32; ++i) {  // sum / 2^11 as 16 bits
        p.t[i] = 5u << 10 | 1u << 30, p.t[64 + i] = 13u << 10, p.t[128 + i] = 0x3c00, p.t[32 + i] = p.t[96 + i] = p.t[160 + i] = 0;
    }
    memset(g_wm_ph, 0, sizeof(g_wm_ph));
    g_wm_ph[7]      = 1;
    const int call = calls++ % 3, check = call == 1;
    for (int v = check ? 1 : 0; v < (check ? 2 : 7); ++v) {
        p.v = v + (call == 2 ? 10 : 0);
        hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(p8_job, &p));
        hmx_queue_pop(ctx->hmx_queue);
        g_wm_ph[v] = p.cyc * 1000 / (4 * P8_R * P8_N * P8_K) << 4;
    }
    if (check) {
        const int i = 5, j = 17;
        int       bad = 0;
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < 32; ++c) {
                int s = 0;
                for (int k = 0; k < 32 * P8_K; ++k) {
                    s += (int) p.a[(i * P8_K + k / 32) * 2048 + r / 4 * 128 + k % 32 * 4 + r % 4] * p.w[(j * P8_K + k / 32) * 1024 + k % 32 / 4 * 128 + c * 4 + k % 4];
                }
                const uint8_t * o = p.o + (i * P8_N + j) * 4096 + r / 4 * 128 + c * 4 + r % 4;
                bad += (o[0] - 128) * 256 + o[2048] != s >> 11;
            }
        }
        g_wm_ph[0] = (uint64_t) bad << 4;
        g_wm_ph[1] = 0;
    }
    return HTP_STATUS_OK;
}

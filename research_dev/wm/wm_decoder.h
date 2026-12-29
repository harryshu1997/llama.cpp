// wm_decoder.h: the streaming video decoder of vae_export.py (vae.prog, vae.bin) on the NPU: one latent in, 1 picture (the first
// latent) or 4 out, as 8-bit RGBA. Used by wm_vae.cpp (alone) and wm_model.cpp (behind the transformer, in one process).
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <thread>

#include "wm_prog.h"

struct wm_decoder {
    static const int W = 640, H = 352, ZW = 80, ZH = 44, ZP = 96;  // picture; latent, and its padded width
    struct latent {
        ggml_cgraph *            gf;
        std::string              in, out;
        int                      pics = 0;
        std::vector<std::string> zero;
    };
    wm_prog              m;
    std::vector<latent>  lats;
    std::vector<__fp16>  u;
    std::vector<uint8_t> rgba;
    size_t               at = 0;                         // latents so far
    const latent *       last = nullptr;
    double               t_in = 0, t_npu = 0, t_out = 0;  // of the last latent, ms

    void load(const std::string & dir, ggml_backend_t be = nullptr) {
        m.be = be;
        m.load(dir, "vae");
        for (wm_graph & g : m.graphs) {
            lats.push_back({});
            latent & l = lats.back();
            l.gf = g.gf[0];
            for (auto & h : g.host) {
                std::istringstream is(h.second);
                std::string        name;
                if (h.first == "I") {
                    is >> l.in;
                } else if (h.first == "P") {
                    is >> l.out >> l.pics;
                } else if (h.first == "0") {
                    is >> name;
                    l.zero.push_back(name);
                }
            }
        }
        if (lats.size() < 7) { fail("vae.prog: fewer than 7 latents"); }
        u.resize((size_t) ZP * ZH * 32);
        rgba.resize((size_t) W * H * 4 * 4);
    }

    void reset() {  // a new stream: empty histories
        for (auto & n : m.order) {
            if (m.parent[n] == "-") { memset(m.t[n]->data, 0, ggml_nbytes(m.t[n])); }
        }
        at = 0;
    }

    // picture p of the output tensor (tile order, 32 channels, the first three are the picture) as RGBA, rows of tiles [t0, t1)
    static void to_rgba(const __fp16 * t, uint8_t * rgba, int t0, int t1) {
        const float16x8_t half = vdupq_n_f16(127.5f);
        for (int i = t0; i < t1; i++) {
            uint8x8x4_t o[4];
            for (int j = 0; j < 4; j++) {
                o[j].val[3] = vdup_n_u8(255);
            }
            for (int c = 0; c < 3; c++) {
                __fp16 v[32];
                for (int j = 0; j < 16; j++) {
                    memcpy(v + 2 * j, t + (size_t) i * 1024 + j * 64 + c * 2, 4);
                }
                for (int j = 0; j < 4; j++) {  // the conversion saturates, which clamps to [-1, 1]
                    o[j].val[c] = vqmovun_s16(vcvtnq_s16_f16(vfmaq_f16(half, vld1q_f16(v + 8 * j), half)));
                }
            }
            for (int j = 0; j < 4; j++) {
                vst4_u8(rgba + (size_t) i * 128 + j * 32, o[j]);
            }
        }
    }

    // the next latent [16, 44, 80] of the stream -> its pictures in rgba; returns their number
    int step(const float * z) {
        const latent & l = lats[at < 7 ? at : 1 + (at - 1) % 6];  // vae_export.py: the graphs repeat every 6 latents
        const float *  A = (const float *) m.t["in.a"]->data;
        const double   t0 = now_ms();
        std::fill(u.begin(), u.end(), (__fp16) 0);
        for (int y = 0; y < ZH; y++) {
            for (int c = 0; c < 16; c++) {
                float row[ZW];
                for (int x = 0; x < ZW; x++) { row[x] = A[c * 17 + 16]; }
                for (int k = 0; k < 16; k++) {
                    const float a = A[c * 17 + k], * s = z + (size_t) (k * ZH + y) * ZW;
                    for (int x = 0; x < ZW; x++) { row[x] += a * s[x]; }
                }
                for (int x = 0; x < ZW; x++) { u[(size_t) (y * ZP + x) / 32 * 1024 + x % 32 / 2 * 64 + c * 2 + (x & 1)] = (__fp16) row[x]; }
            }
        }
        ggml_backend_tensor_set(m.t[l.in], u.data(), 0, u.size() * 2);
        const double t1 = now_ms();
        if (ggml_backend_graph_compute(m.be, l.gf) != GGML_STATUS_SUCCESS) { fail("decoder graph"); }
        const double t2 = now_ms();
        const __fp16 * o = (const __fp16 *) m.t[l.out]->data;
        std::vector<std::thread> th;
        for (int i = 0; i < l.pics; i++) {
            th.emplace_back(to_rgba, o + (size_t) i * W * H * 32, rgba.data() + (size_t) i * W * H * 4, 0, W * H / 32);
        }
        for (auto & x : th) { x.join(); }
        t_in = t1 - t0, t_npu = t2 - t1, t_out = now_ms() - t2;
        for (auto & n : l.zero) { memset(m.t[n]->data, 0, ggml_nbytes(m.t[n])); }
        last = &l;
        at++;
        return l.pics;
    }

    // the pictures of the last latent, fp16 [n, 3, 352, 640], clamped to [-1, 1]
    void write(FILE * f) {
        const __fp16 *      o = (const __fp16 *) m.t[last->out]->data;
        std::vector<__fp16> pic((size_t) 3 * W * H);
        for (int i = 0; i < last->pics; i++) {
            for (size_t r = 0; r < (size_t) W * H; r++) {
                for (int c = 0; c < 3; c++) {
                    const __fp16 v = o[((size_t) i * W * H + r) / 32 * 1024 + r % 32 / 2 * 64 + c * 2 + (r & 1)];
                    pic[c * (size_t) W * H + r] = v < -1 ? (__fp16) -1 : v > 1 ? (__fp16) 1 : v;
                }
            }
            fwrite(pic.data(), 2, pic.size(), f);
        }
    }
};

// wm_model: Matrix-Game 2.0's transformer with its real weights on the NPU, from the op list of model_export.py (model.prog, model.bin,
// host.bin in DIR): BLOCKS blocks of 3 latent frames, each 3 denoising passes and the pass that writes the history. Writes the latents
// [3 * BLOCKS, 16, 44, 80] f32 to OUT and prints the time of every pass. With VAE_DIR (vae_export.py) the video decoder runs in the
// same process: every block's latents become pictures (8-bit RGBA) in front of the history pass; PICTURES as in wm_vae.cpp.
// usage: wm_model DIR OUT.f32 [BLOCKS [VAE_DIR [PICTURES.f16]]]
// env WM_SPLIT=1: every op its own graph, with its time; WM_DUMP="PASS:OP:TENSOR ..." (needs WM_SPLIT): after OP of that pass
// (counted over all blocks) writes TENSOR to DIR/d_PASS_OP_TENSOR.f16, tile order. WM_COOL_MS: pause before every pass.
// WM_PASS1: the first denoising pass gets pure noise, and only 1 - sigma of the second = 9 % of its result is used. "skip" = not computed, the last
// frame of the block before stands in for its result (first block: the picture's latent); "quarter" = computed for 224 of the 880 tokens
// of every frame, which correct that frame everywhere. Not the same video as "full", see README step 31.
// WM_HIST: the pass that writes the history. "short" = it ends after 20 of the 30 layers (HN of model_export.py), "skip" = there is none: the other
// layers' history is then what the third denoising pass left. Not the same video either, see README step 32.
#include <future>

#include "wm_decoder.h"

static const int C = 16, H = 44, W = 80, F = 3, IN = 160;
static const size_t LAT = (size_t) F * C * H * W;  // one block of latents [F, C, H, W]

static inline size_t tile_at(int row, int col, int cols) {
    return ((size_t) (row / 32) * (cols / 32) + col / 32) * 1024 + row % 32 / 2 * 64 + col % 32 * 2 + (row & 1);
}

// channels [c0, c0 + n) of the patches (2 x 2) of a picture stack p [F, n, H, W]
static void to_tokens(__fp16 * t, const float * p, int c0, int n) {
    for (int r = 0; r < F * 880; r++) {
        for (int c = 0; c < n; c++) {
            const float * q = p + (size_t) (r / 880 * n + c) * H * W + (size_t) (r % 880 / 40 * 2) * W + r % 40 * 2;
            __fp16 *      o = t + tile_at(r, (c0 + c) * 4, IN);
            o[0] = (__fp16) q[0], o[2] = (__fp16) q[1], o[4] = (__fp16) q[W], o[6] = (__fp16) q[W + 1];
        }
    }
}

// v: planes [n, H, W], blurred (gaussian, sigma 2 latent pixels, 0 beyond the border); tmp: one plane
static void blur(float * v, int n, float * tmp) {
    float w[13];
    for (int i = 0; i < 13; i++) { w[i] = std::exp(-(float) ((i - 6) * (i - 6)) / 8); }
    for (; n--; v += H * W) {
        std::fill(tmp, tmp + H * W, 0.f);
        for (int y = 0; y < H; y++) {
            for (int i = std::max(0, 6 - y); i < 13 && y + i - 6 < H; i++) {
                for (int x = 0; x < W; x++) { tmp[y * W + x] += w[i] * v[(y + i - 6) * W + x]; }
            }
        }
        std::fill(v, v + H * W, 0.f);
        for (int y = 0; y < H; y++) {
            for (int i = 0; i < 13; i++) {
                for (int x = std::max(0, 6 - i); x < std::min(W, W + 6 - i); x++) { v[y * W + x] += w[i] * tmp[y * W + x + i - 6]; }
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fail("usage: wm_model DIR OUT.f32 [BLOCKS [VAE_DIR [PICTURES.f16]]]");
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argv[1];
    const bool        split = getenv("WM_SPLIT") != nullptr;
    const std::string pass1 = getenv("WM_PASS1") ? getenv("WM_PASS1") : "full";
    const bool        quarter = pass1 == "quarter";
    if (!quarter && pass1 != "skip" && pass1 != "full") { fail("WM_PASS1"); }
    const std::string hist = getenv("WM_HIST") ? getenv("WM_HIST") : "full";
    if (hist != "short" && hist != "skip" && hist != "full") { fail("WM_HIST"); }
    const int         cool = getenv("WM_COOL_MS") ? atoi(getenv("WM_COOL_MS")) : 0;
    wm_prog           m;
    m.load(dir, "model", split);
    int    blocks = 0;
    size_t dyn    = 0;
    double sigma[4];
    if (m.head.empty() || sscanf(m.head[0].c_str(), "S %d %zu %lf %lf %lf %lf", &blocks, &dyn, sigma, sigma + 1, sigma + 2, sigma + 3) != 6 || (m.graphs.size() != 12 && m.graphs.size() != 15 && m.graphs.size() != 18)) {
        fail("model.prog");
    }
    std::vector<int> sel;  // tokens of a frame that the quarter pass computes
    if (m.head.size() > 1 && m.head[1][0] == 'I') {
        std::istringstream is(m.head[1].substr(2));
        for (int i; is >> i;) { sel.push_back(i); }
    }
    if (quarter && (sel.empty() || m.graphs.size() < 15)) { fail("model.prog has no quarter pass"); }
    if (hist == "short" && m.graphs.size() != 18) { fail("model.prog has no short history pass"); }
    std::vector<float> mask(H * W), mask_b, d, tmp(H * W);
    for (int i : sel) {
        for (int j = 0; j < 4; j++) { mask[(i / 40 * 2 + j / 2) * W + i % 40 * 2 + j % 2] = 1; }
    }
    mask_b = mask;
    blur(mask_b.data(), 1, tmp.data());
    if (argc > 3) { blocks = std::min(blocks, atoi(argv[3])); }
    std::vector<float> h(3 * LAT + (size_t) F * 20 * H * W), h2(h.size()), x(LAT), out;  // three draws of noise, conditions
    std::vector<char>  tab(dyn), tab2(dyn);
    std::ifstream      hf(dir + "/host.bin", std::ios::binary);
    const auto         read_next = [&] { return hf.read((char *) h2.data(), (std::streamsize) (h2.size() * 4)) && hf.read(tab2.data(), (std::streamsize) dyn); };
    std::future<bool>  next      = std::async(std::launch::async, read_next);  // while the NPU works on the block before
    std::map<std::string, std::vector<std::string>> dump;  // "PASS:OP" -> tensors
    if (const char * e = getenv("WM_DUMP")) {
        std::istringstream is(e);
        for (std::string s; is >> s;) { dump[s.substr(0, s.rfind(':'))].push_back(s.substr(s.rfind(':') + 1)); }
    }
    wm_decoder dec;
    if (argc > 4) { dec.load(argv[4], m.be); }
    FILE * fo = argc > 5 ? fopen(argv[5], "wb") : nullptr;
    printf("READY graphs %zu ops per pass %zu buffers %zu, %.0f MB, %.0f of them beyond 4 GB; decoder: buffers %zu, %.0f MB, %.0f\n", m.graphs.size(),
           m.graphs[0].ops.size(), m.n_buf, m.total / 1e6, m.total_far / 1e6, dec.m.n_buf, dec.m.total / 1e6, dec.m.total_far / 1e6);
    double sum_npu = 0, sum_all = 0;
    for (int b = 0; b < blocks; b++) {
        double tb = now_ms(), slept = 0, npu = 0, dec_in = 0, dec_npu = 0, dec_out = 0, first = 0;
        int    pics = 0;
        if (!next.get()) { fail("host.bin"); }
        h.swap(h2), tab.swap(tab2);
        if (b + 1 < blocks) { next = std::async(std::launch::async, read_next); }
        for (auto & n : m.order) {
            if (m.parent[n] == "D") { ggml_backend_tensor_set(m.t[n], tab.data() + m.off[n], 0, ggml_nbytes(m.t[n])); }
        }
        std::copy(h.begin(), h.begin() + LAT, x.begin());
        __fp16 * in = (__fp16 *) m.t["in"]->data;
        to_tokens(in, h.data() + 3 * LAT, 16, 20);
        if (pass1 != "full") {
            const size_t  one = (size_t) C * H * W;
            const float * g = b ? out.data() + out.size() - one : h.data() + 3 * LAT + (size_t) 4 * H * W;  // conditions: 4 masks, 16 channels
            const float   s0 = (float) sigma[0], s1 = (float) sigma[1];
            d.assign(LAT, 0);  // what the computed tokens add to the guess g
            if (quarter) {
                if (cool) { usleep(cool * 1000); slept += cool; }
                const double t0 = now_ms();
                const int    n  = (int) sel.size();
                __fp16 *     xs = (__fp16 *) m.t["ins"]->data;
                for (int r = 0; r < F * n; r++) {
                    const int i = sel[r % n];
                    for (int c = 0; c < C + 20; c++) {  // 16 latent channels, then 20 of the conditions
                        const float * p = (c < C ? x.data() + (size_t) (r / n * C + c) * H * W : h.data() + 3 * LAT + (size_t) (r / n * 20 + c - C) * H * W);
                        for (int j = 0; j < 4; j++) { xs[tile_at(r, c * 4 + j, IN)] = (__fp16) p[(i / 40 * 2 + j / 2) * W + i % 40 * 2 + j % 2]; }
                    }
                }
                wm_graph &   gr = m.graphs[12 + (b == 0 ? 0 : 2 - b % 2)];
                const double t1 = now_ms();
                for (size_t i = 0; i < gr.gf.size(); i++) {
                    const double o0 = now_ms();
                    if (ggml_backend_graph_compute(m.be, gr.gf[i]) != GGML_STATUS_SUCCESS) { fail("graph " + gr.id); }
                    if (split) { printf("OP q%d:%s %.3f\n", b, gr.ops[i]->name, now_ms() - o0); }
                }
                const double   t2 = now_ms();
                const __fp16 * o  = (const __fp16 *) m.t["out"]->data;
                for (int r = 0; r < F * n; r++) {
                    const int i = sel[r % n];
                    for (int j = 0; j < 4; j++) {
                        const size_t at = (size_t) (i / 40 * 2 + j / 2) * W + i % 40 * 2 + j % 2;
                        for (int c = 0; c < C; c++) {
                            const size_t k = (size_t) (r / n * C + c) * H * W + at;
                            d[k] = x[k] - s0 * (float) o[tile_at(r, j * C + c, 64)] - g[k % one];
                        }
                    }
                }
                std::vector<float> e = d;
                blur(e.data(), F * C, tmp.data());
                for (size_t i = 0; i < LAT; i++) { d[i] = mask[i % (H * W)] ? d[i] : e[i] / mask_b[i % (H * W)]; }
                npu += t2 - t1;
                printf("PASS %d host_in %.2f npu %.2f host_out %.2f ms, a quarter\n", b * 4, t1 - t0, t2 - t1, now_ms() - t2);
            }
            for (size_t i = 0; i < LAT; i++) { x[i] = (1 - s1) * (g[i % one] + d[i]) + s1 * h[LAT + i]; }
        }
        for (int t = pass1 == "full" ? 0 : 1; t < (hist == "skip" ? 3 : 4); t++) {
            if (cool) { usleep(cool * 1000); slept += cool; }
            const double t0 = now_ms();
            to_tokens(in, x.data(), 0, 16);
            wm_graph & g = m.graphs[(t == 3 && hist == "short" ? 5 : t) * 3 + (b == 0 ? 0 : 2 - b % 2)];
            const double t1 = now_ms();
            for (size_t i = 0; i < g.gf.size(); i++) {
                const double o0 = now_ms();
                if (ggml_backend_graph_compute(m.be, g.gf[i]) != GGML_STATUS_SUCCESS) { fail("graph " + g.id); }
                if (split) {
                    const std::string key = std::to_string(b * 4 + t) + ":" + g.ops[i]->name;
                    printf("OP %s %.3f\n", key.c_str(), now_ms() - o0);
                    for (auto & n : dump[key]) { m.save(n, dir + "/d_" + std::to_string(b * 4 + t) + "_" + g.ops[i]->name + "_" + n + ".f16"); }
                }
            }
            const double t2 = now_ms();
            if (t < 3) {  // x0 = x - sigma * flow, then the next step's noise on it
                const __fp16 * o = (const __fp16 *) m.t["out"]->data;
                const float    s = (float) sigma[t], s1 = (float) sigma[t + 1];
                const float *  z = h.data() + (size_t) (t + 1) * LAT;
                for (int r = 0; r < F * 880; r++) {
                    for (int j = 0; j < 4; j++) {
                        const __fp16 * v = o + tile_at(r, j * C, 64);
                        size_t         i = ((size_t) (r / 880 * C) * H + r % 880 / 40 * 2 + j / 2) * W + r % 40 * 2 + j % 2;
                        for (int c = 0; c < C; c++, i += H * W) {
                            const float x0 = x[i] - s * (float) v[2 * c];
                            x[i]           = t < 2 ? (1 - s1) * x0 + s1 * z[i] : x0;
                        }
                    }
                }
                if (t == 2) { out.insert(out.end(), x.begin(), x.end()); }
            }
            const double t3 = now_ms();
            npu += t2 - t1;
            for (int f = 0; t == 2 && argc > 4 && f < F; f++) {
                if (cool) { usleep(cool * 1000); slept += cool; }
                pics += dec.step(x.data() + (size_t) f * C * H * W);
                dec_in += dec.t_in, dec_npu += dec.t_npu, dec_out += dec.t_out;
                if (f == 0) { first = now_ms() - tb - slept; }
                if (fo) {
                    const double w0 = now_ms();
                    dec.write(fo);
                    slept += now_ms() - w0;
                }
            }
            printf("PASS %d host_in %.2f npu %.2f host_out %.2f ms\n", b * 4 + t, t1 - t0, t2 - t1, t3 - t2);
        }
        const double all = now_ms() - tb - slept;
        sum_npu += npu, sum_all += all;
        printf("BLOCK %d npu %.1f all %.1f ms\n", b, npu, all);
        if (pics) {
            printf("VIDEO %d pictures %d decoder host_in %.1f npu %.1f host_out %.1f ms, first pictures after %.1f ms, %.2f pictures/s\n",
                   b, pics, dec_in, dec_npu, dec_out, first, pics * 1e3 / all);
        }
    }
    if (fo) { fclose(fo); }
    std::ofstream(argv[2], std::ios::binary).write((const char *) out.data(), (std::streamsize) (out.size() * 4));
    printf("DONE npu %.1f all %.1f ms per block\n", sum_npu / blocks, sum_all / blocks);
    fflush(stdout);
    _exit(0);  // the NPU session is released by the process end
}

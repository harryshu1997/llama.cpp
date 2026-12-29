// wm_stock: Matrix-Game 2.0's transformer as an ordinary ggml graph (ggml_norm, ggml_mul_mat, ggml_rope_multi, ggml_flash_attn_ext ..) on
// an unmodified llama.cpp through its own scheduler, NPU first, CPU for what the NPU backend refuses. The comparison run for wm_model.cpp:
// same weights (stock_export.py), same noise and conditions (host.bin of model_export.py), same output file.
// usage: wm_stock DIR OUT.f32 [BLOCKS]   env WM_COOL_MS as in wm_model; WM_CPU=1: CPU only; WM_FRAMES=1: the mouse
// attention over the frames written out in elementwise ops
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

static const int    C = 16, H = 44, W = 80, F = 3, M = 2640, S = 880, D = 1536, L = 30;
static const size_t LAT = (size_t) F * C * H * W;
typedef ggml_tensor * T;

static double now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static void fail(const std::string & what) {
    fprintf(stderr, "FAIL %s\n", what.c_str());
    exit(4);
}

struct model {
    std::map<std::string, T> t;
    ggml_context *           c = nullptr;  // of the graph being built
    T w(const std::string & n) { if (!t.count(n)) { fail("no tensor " + n); } return t[n]; }
    T col(T x, int i) { return ggml_view_1d(c, x, x->ne[0], i * x->nb[1]); }
    T lin(const std::string & n, T x) {
        x = ggml_mul_mat(c, w(n + ".w"), x);
        return t.count(n + ".b") ? ggml_add(c, x, w(n + ".b")) : x;
    }
    // rows [0, M) of the cache half this block writes
    void store(ggml_cgraph * g, T cur, T cache, int half) {
        ggml_build_forward_expand(g, ggml_cpy(c, cur, ggml_view_2d(c, cache, cache->ne[0], M, cache->nb[1], (size_t) half * M * cache->nb[1])));
    }
    T heads(T x, int h, int rows) { return ggml_permute(c, ggml_view_3d(c, x, x->ne[0] / h, h, rows, x->nb[1] / h, x->nb[1], 0), 0, 2, 1, 3); }

    ggml_cgraph * build(ggml_context * ctx, int step, int phase, int block) {
        c = ctx;
        ggml_cgraph *     g    = ggml_new_graph_custom(c, 8192, false);
        const int         half = phase == 1, rows = phase ? 2 * M : M;
        const std::string e = "e" + std::to_string(step), b = "b" + std::to_string(block) + ".";
        int               sect[4] = { 22, 21, 21, 0 };
        T                 x = lin("emb", w("in"));
        for (int i = 0; i < L; i++) {
            char n_[8];
            snprintf(n_, sizeof(n_), "l%02d.", i);
            const std::string n = n_;
            T                 E = w(n + e);
            // self-attention
            T y = ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), col(E, 1)), col(E, 0));
            T q = ggml_mul(c, ggml_rms_norm(c, lin(n + "q", y), 1e-6f), w(n + "q.n")), k = ggml_mul(c, ggml_rms_norm(c, lin(n + "k", y), 1e-6f), w(n + "k.n"));
            q = ggml_rope_multi(c, ggml_reshape_3d(c, q, 128, 12, M), w("pos"), w("ropef"), 128, sect, GGML_ROPE_TYPE_MROPE, 0, 10000.f, 1, 0, 1, 0, 0);
            k = ggml_rope_multi(c, ggml_reshape_3d(c, k, 128, 12, M), w("pos"), w("ropef"), 128, sect, GGML_ROPE_TYPE_MROPE, 0, 10000.f, 1, 0, 1, 0, 0);
            store(g, ggml_reshape_2d(c, k, D, M), w(n + "k"), half);
            store(g, lin(n + "v", y), w(n + "v"), half);
            T a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), heads(w(n + "k"), 12, rows), heads(w(n + "v"), 12, rows), nullptr, 1.f / sqrtf(128), 0, 0);
            x   = ggml_add(c, x, ggml_mul(c, lin(n + "o", ggml_reshape_2d(c, a, D, M)), col(E, 2)));
            // cross-attention to the first picture
            y = ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), w(n + "n3.w")), w(n + "n3.b"));
            q = ggml_mul(c, ggml_rms_norm(c, lin(n + "xq", y), 1e-6f), w(n + "xq.n"));
            a = ggml_flash_attn_ext(c, heads(q, 12, M), heads(w(n + "xk"), 12, 257), heads(w(n + "xv"), 12, 257), nullptr, 1.f / sqrtf(128), 0, 0);
            x = ggml_add(c, x, lin(n + "xo", ggml_reshape_2d(c, a, D, M)));
            if (t.count(n + "a1.w")) {
                // mouse: every position attends to itself in the 3 or 6 frames
                y = ggml_gelu(c, lin(n + "a1", ggml_concat(c, x, w(b + "mouse"), 0)));
                y = ggml_add(c, ggml_mul(c, ggml_norm(c, lin(n + "a2", y), 1e-5f), w(n + "a2.n")), w(n + "a2.nb"));
                y = lin(n + "a3", y);  // [3 * 1024, M]
                T p[3];
                for (int j = 0; j < 3; j++) {
                    p[j] = ggml_view_3d(c, y, 64, 16, M, 64 * 4, y->nb[1], (size_t) j * 1024 * 4);
                    if (j < 2) { p[j] = ggml_rope_ext(c, ggml_rms_norm(c, p[j], 1e-6f), w("posf"), nullptr, 8, 0, 0, 256.f, 1, 0, 1, 0, 0); }
                }
                store(g, ggml_reshape_2d(c, p[1], 1024, M), w(n + "mk"), half);
                store(g, ggml_view_2d(c, y, 1024, M, y->nb[1], 2 * 1024 * 4), w(n + "mv"), half);
                auto frames = [&](T z, int f) {  // [1024, S * f] -> [64, f, 16, S]
                    const size_t r = z->nb[1];
                    return ggml_permute(c, ggml_view_4d(c, z, 64, 16, S, f, r / 16, r, r * S, 0), 0, 2, 3, 1);
                };
                if (getenv("WM_FRAMES")) {  // the same attention element by element: the NPU's attention op is slow with 880 small batches
                    const int nf = rows / S, N = 16 * S;
                    T         Q = ggml_reshape_3d(c, p[0], 64, N, 3), sc = nullptr;
                    auto      fr = [&](const char * z, int j) { T x_ = w(n + z); return ggml_view_3d(c, x_, 64, N, 1, 128, 128 * N, (size_t) j * S * x_->nb[1]); };
                    for (int j = 0; j < nf; j++) {
                        T d = ggml_sum_rows(c, ggml_mul(c, Q, fr("mk", j)));
                        sc  = sc ? ggml_concat(c, sc, d, 0) : d;
                    }
                    sc = ggml_soft_max_ext(c, sc, nullptr, 1.f / 8, 0);  // [nf, N, 3]
                    a  = nullptr;
                    for (int j = 0; j < nf; j++) {
                        T pj = ggml_cont(c, ggml_view_3d(c, sc, 1, N, 3, sc->nb[1], sc->nb[2], (size_t) j * 4));
                        T d  = ggml_mul(c, ggml_repeat(c, ggml_cast(c, fr("mv", j), GGML_TYPE_F32), Q), pj);
                        a    = a ? ggml_add(c, a, d) : d;
                    }
                    a = ggml_reshape_2d(c, a, 1024, M);
                } else {
                    a = ggml_flash_attn_ext(c, frames(ggml_reshape_2d(c, p[0], 1024, M), 3), frames(w(n + "mk"), rows / S), frames(w(n + "mv"), rows / S), nullptr, 1.f / 8, 0, 0);
                    a = ggml_cont_2d(c, ggml_permute(c, a, 0, 1, 3, 2), 1024, M);  // from [64, 16, 3, S]
                }
                x = ggml_add(c, x, lin(n + "a4", a));
                // keyboard: keys and values of the 6 frames, the same for all positions
                q = ggml_rms_norm(c, ggml_reshape_3d(c, lin(n + "a5", x), 64, 16, M), 1e-6f);
                q = ggml_rope_ext(c, q, w("posf"), nullptr, 8, 0, 0, 256.f, 1, 0, 1, 0, 0);
                T kk = w(b + n + "kk"), kv = w(b + n + "kv");
                a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), heads(kk, 16, kk->ne[1]), heads(kv, 16, kv->ne[1]), nullptr, 1.f / 8, 0, 0);
                x = ggml_add(c, x, lin(n + "a6", ggml_reshape_2d(c, a, 1024, M)));
            }
            // feed-forward
            y = ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), col(E, 4)), col(E, 3));
            x = ggml_add(c, x, ggml_mul(c, lin(n + "dn", ggml_gelu(c, lin(n + "up", y))), col(E, 5)));
        }
        T E = w("head." + e);
        x   = lin("head", ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-6f), col(E, 1)), col(E, 0)));
        ggml_set_name(x, "out");
        ggml_build_forward_expand(g, x);
        return g;
    }
};

static void to_tokens(std::vector<float> & t, const float * p, int c0, int n) {  // as in wm_model.cpp, rows of 144
    for (int f = 0; f < F; f++) {
        for (int c = 0; c < n; c++, p += H * W) {
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) { t[(size_t) (f * S + y / 2 * 40 + x / 2) * 144 + (c0 + c) * 4 + y % 2 * 2 + x % 2] = p[y * W + x]; }
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) { fail("usage: wm_stock DIR OUT.f32 [BLOCKS]"); }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir  = argv[1];
    const int         cool = getenv("WM_COOL_MS") ? atoi(getenv("WM_COOL_MS")) : 0;
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), be = nullptr;
    if (!getenv("WM_CPU")) {
        be = ggml_backend_dev_init(ggml_backend_dev_by_name("HTP0"), nullptr);
        if (!be) { fail("no HTP0 backend"); }
    }
    ggml_backend_cpu_set_n_threads(cpu, 6);
    ggml_backend_t main_be = be ? be : cpu;

    std::ifstream f(dir + "/stock.idx");
    std::string   line;
    int           blocks = 0;
    double        sigma[4];
    if (!std::getline(f, line) || sscanf(line.c_str(), "S %d %lf %lf %lf %lf", &blocks, sigma, sigma + 1, sigma + 2, sigma + 3) != 5) { fail("stock.idx"); }
    model                                      m;
    std::map<std::string, size_t>              off;
    std::map<std::string, std::vector<T>>      groups;  // one buffer per layer
    std::map<std::string, ggml_context *>      ctxs;
    auto make = [&](const std::string & n, ggml_type type, int64_t a, int64_t b) {
        const size_t      l = n.find("l") == 0 || n.find(".l") == 2 ? n.find('l') : std::string::npos;
        const bool        rw = !off.count(n);  // caches and inputs: not in a buffer marked as weights, as llama.cpp does it
        const std::string k = (rw ? "rw." : "") + (l == std::string::npos ? "rest" : n.substr(l, 3));
        if (!ctxs.count(k)) { ctxs[k] = ggml_init({ 1u << 20, nullptr, true }); }
        T x = ggml_new_tensor_2d(ctxs[k], type, a, b);
        ggml_set_name(x, n.c_str());
        m.t[n] = x;
    };
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string n; int half; int64_t a, b; size_t o;
        if (!(is >> n >> half >> a >> b >> o)) { fail(line); }
        off[n] = o;
        make(n, half ? GGML_TYPE_F16 : GGML_TYPE_F32, a, b);
    }
    make("in", GGML_TYPE_F32, 144, M); make("pos", GGML_TYPE_I32, 4 * M, 1); make("posf", GGML_TYPE_I32, M, 1);
    for (int i = 0; i < L; i++) {
        char n[8];
        snprintf(n, sizeof(n), "l%02d.", i);
        for (const char * s : { "k", "v" }) { make(std::string(n) + s, GGML_TYPE_F16, D, 2 * M); }
        if (m.t.count(std::string(n) + "a1.w")) { for (const char * s : { "mk", "mv" }) { make(std::string(n) + s, GGML_TYPE_F16, 1024, 2 * M); } }
    }
    size_t total = 0;
    for (auto & c : ctxs) {
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c.second, main_be);
        if (!b) { fail("buffer"); }
        if (c.first.find("rw.") != 0) { ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS); }
        ggml_backend_buffer_clear(b, 0);
        total += ggml_backend_buffer_get_size(b);
    }
    FILE * wf = fopen((dir + "/stock.bin").c_str(), "rb");
    std::vector<char> tmp;
    for (auto & o : off) {
        T x = m.t[o.first];
        tmp.resize(ggml_nbytes(x));
        if (!wf || fseek(wf, (long) o.second, SEEK_SET) || fread(tmp.data(), 1, tmp.size(), wf) != tmp.size()) { fail("weights of " + o.first); }
        ggml_backend_tensor_set(x, tmp.data(), 0, tmp.size());
    }
    if (argc > 3) { blocks = std::min(blocks, atoi(argv[3])); }

    std::vector<ggml_backend_t> bes;
    if (be) { bes.push_back(be); }
    bes.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes.data(), nullptr, (int) bes.size(), 16384, false, true);
    std::ifstream        hf(dir + "/host.bin", std::ios::binary);
    size_t               dyn = 0;  // host.bin also carries the tables of wm_model, skipped here
    hf.seekg(0, std::ios::end);
    std::vector<float> h(3 * LAT + (size_t) F * 20 * H * W), x(LAT), out, tok((size_t) M * 144), o((size_t) M * 64);
    dyn = (size_t) hf.tellg() / 3 - h.size() * 4;
    hf.seekg(0);
    printf("READY %.0f MB of weights and caches\n", total / 1e6);
    double sum = 0;
    for (int b = 0; b < blocks; b++) {
        double npu = 0;
        if (!hf.read((char *) h.data(), (std::streamsize) (h.size() * 4))) { fail("host.bin"); }
        hf.seekg((std::streamoff) dyn, std::ios::cur);
        std::vector<int32_t> pos(4 * M), pf(M);
        for (int i = 0; i < M; i++) { pf[i] = pos[i] = 3 * b + i / S; pos[M + i] = i % S / 40; pos[2 * M + i] = i % 40; }
        ggml_backend_tensor_set(m.t["pos"], pos.data(), 0, pos.size() * 4);
        ggml_backend_tensor_set(m.t["posf"], pf.data(), 0, pf.size() * 4);
        std::copy(h.begin(), h.begin() + LAT, x.begin());
        to_tokens(tok, h.data() + 3 * LAT, 16, 20);
        for (int t = 0; t < 4; t++) {
            ggml_context * c = ggml_init({ 16u << 20, nullptr, true });
            ggml_cgraph *  g = m.build(c, t, b == 0 ? 0 : 2 - b % 2, b);
            ggml_backend_sched_reset(sched);
            if (!ggml_backend_sched_alloc_graph(sched, g)) { fail("graph memory"); }
            if (b == 0 && t == 0) {
                std::map<std::string, int> on;
                for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
                    T n = ggml_graph_node(g, i);
                    if (n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_PERMUTE) {
                        on[std::string(ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched, n))) + " " + ggml_op_desc(n)]++;
                    }
                }
                for (auto & p : on) { printf("OPS %s x %d\n", p.first.c_str(), p.second); }
                printf("SPLITS %d, compute buffer %.0f MB\n", ggml_backend_sched_get_n_splits(sched), ggml_backend_sched_get_buffer_size(sched, main_be) / 1e6);
            }
            if (cool) { usleep(cool * 1000); }
            to_tokens(tok, x.data(), 0, 16);
            ggml_backend_tensor_set(m.t["in"], tok.data(), 0, tok.size() * 4);
            const double t1 = now_ms();
            if (ggml_backend_sched_graph_compute(sched, g) != GGML_STATUS_SUCCESS) { fail("graph"); }
            const double t2 = now_ms();
            if (t < 3) {
                ggml_backend_tensor_get(ggml_graph_get_tensor(g, "out"), o.data(), 0, o.size() * 4);
                const float   s = (float) sigma[t], s1 = (float) sigma[t + 1];
                const float * z = h.data() + (size_t) (t + 1) * LAT;
                for (size_t i = 0; i < LAT; i++) {
                    const int   xx = i % W, y = i / W % H, ch = i / (W * H) % C, fr = i / (W * H * C);
                    const float x0 = x[i] - s * o[(size_t) (fr * S + y / 2 * 40 + xx / 2) * 64 + (y % 2 * 2 + xx % 2) * C + ch];
                    x[i] = t < 2 ? (1 - s1) * x0 + s1 * z[i] : x0;
                }
                if (t == 2) { out.insert(out.end(), x.begin(), x.end()); }
            }
            npu += t2 - t1;
            printf("PASS %d npu %.2f ms\n", b * 4 + t, t2 - t1);
            ggml_free(c);
        }
        sum += npu;
        printf("BLOCK %d npu %.1f ms\n", b, npu);
    }
    std::ofstream(argv[2], std::ios::binary).write((const char *) out.data(), (std::streamsize) (out.size() * 4));
    printf("DONE npu %.1f ms per block\n", sum / blocks);
    fflush(stdout);
    _exit(0);
}

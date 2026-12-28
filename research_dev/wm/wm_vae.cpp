// wm_vae: runs a video decoder on the NPU from the op list of vae_export.py (vae.prog, vae.bin, z.bin in DIR), latent by latent
// as a stream, and reports the time of every latent: host work in front, ops, host work behind (8-bit RGBA).
// usage: wm_vae DIR [PICTURES.f16]   PICTURES: all output pictures, fp16 [n, 3, 352, 640], clamped to [-1, 1]
// env VAE_DUMP="LATENT:TENSOR ..." writes DIR/d_LATENT_TENSOR.f16 after that latent (tile order). VAE_REPS: whole streams.
#include <arm_neon.h>
#include <unistd.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

static const int W = 640, H = 352, ZW = 80, ZH = 44, ZP = 96;  // picture; latent, and its padded width

static double now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void fail(const std::string & what) {
    fprintf(stderr, "FAIL %s\n", what.c_str());
    exit(4);
}

struct latent {
    ggml_cgraph *                                  gf;
    std::string                                    in, out;
    int                                            pics = 0;
    std::vector<std::string>                       zero;
};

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

int main(int argc, char ** argv) {
    if (argc < 2) {
        fail("usage: wm_vae DIR [PICTURES.f16]");
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argv[1];
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_dev_init(ggml_backend_dev_by_name("HTP0"), nullptr);
    if (!be) {
        fail("no HTP0 backend");
    }
    std::ifstream f(dir + "/vae.prog");
    ggml_context * ctx = ggml_init({ 64u << 20, nullptr, true });
    std::map<std::string, ggml_tensor *> t;
    std::map<std::string, std::string>   parent;
    std::map<std::string, size_t>        off;
    std::vector<std::string>             order;
    std::vector<latent>                  lats;
    std::vector<ggml_tensor *>           ops;
    std::vector<std::string>             ops_dst;
    for (std::string line, k, name; std::getline(f, line);) {
        std::istringstream is(line);
        is >> k;
        if (k == "T") {
            int type; int64_t a, b; std::string par; size_t o;
            if (!(is >> name >> type >> a >> b >> par >> o)) { fail(line); }
            t[name] = ggml_new_tensor_2d(ctx, (ggml_type) type, a, b);
            parent[name] = par, off[name] = o;
            order.push_back(name);
        } else if (k == "L") {
            lats.push_back({});
            lats.back().gf = ggml_new_graph_custom(ctx, 1024, false);
        } else if (k == "I") {
            is >> lats.back().in;
        } else if (k == "P") {
            is >> lats.back().out >> lats.back().pics;
        } else if (k == "0") {
            is >> name;
            lats.back().zero.push_back(name);
        } else if (k == "O") {
            int op, ns; std::string dst, s; int32_t par[16];
            is >> name >> op >> dst;
            for (int32_t & p : par) { is >> p; }
            is >> ns;
            if (!is || !t.count(dst)) { fail(line); }
            ggml_tensor * n = ggml_new_tensor_2d(ctx, t[dst]->type, t[dst]->ne[0], t[dst]->ne[1]);
            n->op = (ggml_op) op;
            n->flags |= GGML_TENSOR_FLAG_COMPUTE;
            memcpy(n->op_params, par, sizeof(par));
            ggml_set_name(n, name.c_str());
            for (int i = 0; i < ns; i++) {
                if (!(is >> s) || !t.count(s)) { fail(line); }
                n->src[i] = t[s];
            }
            ggml_graph_add_node(lats.back().gf, n);
            ops.push_back(n);
            ops_dst.push_back(dst);
        }
    }
    // memory: tensors side by side in buffers of up to 512 MB (a larger tensor gets its own)
    const size_t big = 512u << 20;
    std::vector<std::vector<std::string>> groups(1);
    size_t at = 0, total = 0;
    for (const std::string & n : order) {
        if (parent[n] != "W" && parent[n] != "-") { continue; }
        const size_t b = GGML_PAD(ggml_nbytes(t[n]), 4096);
        if (at && at + b > big) { groups.push_back({}); at = 0; }
        groups.back().push_back(n);
        at += b, total += b;
    }
    FILE * w = fopen((dir + "/vae.bin").c_str(), "rb");
    std::vector<char> tmp;
    for (auto & g : groups) {
        size_t size = 0;
        for (auto & n : g) { size += GGML_PAD(ggml_nbytes(t[n]), 4096); }
        ggml_backend_buffer_t b = ggml_backend_alloc_buffer(be, size);
        if (!b) { fail("buffer"); }
        ggml_backend_buffer_clear(b, 0);
        size = 0;
        for (auto & n : g) {
            ggml_backend_tensor_alloc(b, t[n], (char *) ggml_backend_buffer_get_base(b) + size);
            size += GGML_PAD(ggml_nbytes(t[n]), 4096);
            if (parent[n] == "W") {
                tmp.resize(ggml_nbytes(t[n]));
                if (!w || fseek(w, (long) off[n], SEEK_SET) || fread(tmp.data(), 1, tmp.size(), w) != tmp.size()) { fail("weights of " + n); }
                ggml_backend_tensor_set(t[n], tmp.data(), 0, tmp.size());
            }
        }
    }
    for (auto & n : order) {
        if (parent[n] != "W" && parent[n] != "-") {
            ggml_tensor * p = t[parent[n]];
            if (!p || off[n] + ggml_nbytes(t[n]) > ggml_nbytes(p)) { fail("view " + n); }
            ggml_backend_tensor_alloc(p->buffer, t[n], (char *) p->data + off[n]);
        }
    }
    for (size_t i = 0; i < ops.size(); i++) {
        ggml_backend_tensor_alloc(t[ops_dst[i]]->buffer, ops[i], t[ops_dst[i]]->data);
    }
    std::vector<float> z(lats.size() * 16 * ZW * ZH);
    std::ifstream zf(dir + "/z.bin", std::ios::binary);
    if (!zf.read((char *) z.data(), (std::streamsize) (z.size() * 4))) { fail("z.bin"); }
    std::map<std::string, std::string> dump;
    if (const char * e = getenv("VAE_DUMP")) {
        std::istringstream is(e);
        for (std::string s; is >> s;) { dump[s] = ""; }
    }
    printf("READY latents %zu ops %zu buffers %zu, %.0f MB\n", lats.size(), ops.size(), groups.size(), total / 1e6);

    const float *        A = (const float *) t["in.a"]->data;
    std::vector<__fp16>  u((size_t) ZP * ZH * 32);
    std::vector<uint8_t> rgba((size_t) W * H * 4 * 4);
    FILE *               fo = argc > 2 ? fopen(argv[2], "wb") : nullptr;
    const int            reps = getenv("VAE_REPS") ? atoi(getenv("VAE_REPS")) : 1;
    for (int rep = 0; rep < reps; rep++) {
        for (auto & n : order) {  // a new stream: empty histories
            if (rep && parent[n] == "-") { memset(t[n]->data, 0, ggml_nbytes(t[n])); }
        }
        for (size_t l = 0; l < lats.size(); l++) {
            const double t0 = now_ms();
            const float * zl = z.data() + l * 16 * ZW * ZH;
            std::fill(u.begin(), u.end(), (__fp16) 0);
            for (int y = 0; y < ZH; y++) {
                for (int c = 0; c < 16; c++) {
                    float row[ZW];
                    for (int x = 0; x < ZW; x++) { row[x] = A[c * 17 + 16]; }
                    for (int k = 0; k < 16; k++) {
                        const float a = A[c * 17 + k], * s = zl + (size_t) (k * ZH + y) * ZW;
                        for (int x = 0; x < ZW; x++) { row[x] += a * s[x]; }
                    }
                    for (int x = 0; x < ZW; x++) { u[(size_t) (y * ZP + x) / 32 * 1024 + x % 32 / 2 * 64 + c * 2 + (x & 1)] = (__fp16) row[x]; }
                }
            }
            ggml_backend_tensor_set(t[lats[l].in], u.data(), 0, u.size() * 2);
            const double t1 = now_ms();
            if (ggml_backend_graph_compute(be, lats[l].gf) != GGML_STATUS_SUCCESS) { fail("graph"); }
            const double t2 = now_ms();
            const __fp16 * o = (const __fp16 *) t[lats[l].out]->data;
            std::vector<std::thread> th;
            for (int i = 0; i < lats[l].pics; i++) {
                th.emplace_back(to_rgba, o + (size_t) i * W * H * 32, rgba.data() + (size_t) i * W * H * 4, 0, W * H / 32);
            }
            for (auto & x : th) { x.join(); }
            const double t3 = now_ms();
            printf("LATENT %d %zu pictures %d host_in %.2f npu %.2f host_out %.2f total %.2f ms\n", rep, l, lats[l].pics, t1 - t0, t2 - t1, t3 - t2, t3 - t0);
            for (auto & n : lats[l].zero) { memset(t[n]->data, 0, ggml_nbytes(t[n])); }
            for (auto & d : dump) {
                const size_t c = d.first.find(':');
                if (rep == 0 && (size_t) atoi(d.first.c_str()) == l) {
                    ggml_tensor * x = t[d.first.substr(c + 1)];
                    if (!x) { fail("dump " + d.first); }
                    std::ofstream(dir + "/d_" + std::to_string(l) + "_" + d.first.substr(c + 1) + ".f16", std::ios::binary).write((const char *) x->data, (std::streamsize) ggml_nbytes(x));
                }
            }
            if (fo && rep == 0) {
                std::vector<__fp16> pic((size_t) 3 * W * H);
                for (int i = 0; i < lats[l].pics; i++) {
                    for (size_t r = 0; r < (size_t) W * H; r++) {
                        for (int c = 0; c < 3; c++) {
                            const __fp16 v = o[((size_t) i * W * H + r) / 32 * 1024 + r % 32 / 2 * 64 + c * 2 + (r & 1)];
                            pic[c * (size_t) W * H + r] = v < -1 ? (__fp16) -1 : v > 1 ? (__fp16) 1 : v;
                        }
                    }
                    fwrite(pic.data(), 2, pic.size(), fo);
                }
            }
        }
    }
    if (fo) { fclose(fo); }
    printf("DONE\n");
    fflush(stdout);
    _exit(0);  // the NPU session is released by the process end
}

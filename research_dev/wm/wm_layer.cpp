// wm_layer.cpp   replays a list of NPU operators in order, again and again, and logs the phone's sensors after every step.
// Meant for the operator sequence of one Cosmos 3 Edge transformer layer at world-model size: the steps come from
// gen_ops.py (same line format as test-backend-ops --test-file: op type ne0..3 n_params p... n_src [type ne0..3 nb0..3]... name).
// The steps are NOT chained: every step gets random inputs of its real shape (inputs of one shape are shared between
// steps), and all outputs share one region. The NPU does the same work in the same order as the layer would.
// A step-file line "sleep US NAME" is an idle step. Usage: wm_layer STEPS.txt SECONDS "SENSOR FILES"; one line per step:
//   STEP pass index name start_ms(wall clock) run_ms sensor_read_ms sensor values...
// A step name with "_linkK" (and "_lsS", default source 1, attention 0) takes the output tensor of op step K as its source
// S: the hand-off then goes through the same memory on the phone, with no host in between.
// WM_ALLOC_REV=1 (with WM_LAYERS): the layers' buffers are allocated last layer first.
// WM_ALLOC_GAP_MS=N: wait N ms after every input buffer allocation.
// WM_BALLAST_MB=N: N MB of unused buffers (256 MB each) are allocated before all others.
// WM_BUF_LAYERS=N (with WM_LAYERS): N layers' fp16 tensors share one buffer (default 1: a buffer per layer).
// WM_ONE=1: all steps as one graph, one submission to the NPU per pass (one STEP line per pass).
// WM_REST_MS=R WM_BURST=B (with WM_ONE): R ms of idle after every B passes (default 1).
// Env: WM_BACKEND=NAME (default HTP0). WM_CHECK=10: convolution pairs (steps/check_conv.txt). WM_CHECK=11: direct and fast convolution (steps/check_convx.txt). WM_CHECK=12: the fused forms (steps/check_convf.txt). WM_PASSES=N stops after N passes. WM_CHECK=1: squared-ReLU pairs. WM_CHECK=3: fused GELU / SiLU pairs. WM_CHECK=4: residual pairs. WM_CHECK=5: the last two steps must agree. WM_CHECK=6: m rows against 2m rows. WM_CHECK=7: attention, two passes in one call against one pass twice. WM_CHECK=8: a whole layer as one op against its four ops. WM_CHECK=2: tile-order layouts (op param 8),
// see the check loop; WM_XSCALE=F scales the f32 inputs (keeps a chained MLP inside the fp16 range).
// WM_WFILL=V: every f16 input (the weights of a linear step with f32 input) holds the one value V, not random numbers.
// WM_WZERO=P: a share P of the f16 inputs, at random places, is 0 (the others keep their random values). WM_XFILL=V: every f32 input = V.
// WM_WHEAD=P: the first share P of every f16 input (memory order) is 0: the same share of zeros as WM_WZERO, in one block.
// WM_WMANT=M / WM_XMANT=M: every f16 input / every f32 input keeps only the top M mantissa bits of its fp16 value (mant.h).
// WM_WQ4=1: every f16 input goes through ggml's Q4_0 and back (16 levels times one fp16 scale per GGUF block = one hidden
// channel x 32 input channels of a tile; the input is in pack_w order). Applied before WM_WMANT; works with WM_WFILE too.
// Every run prints the bits that differ between neighbouring f16 input words (memory order), the 12-22 toggle metric.
// WM_LAYERS=N: the step file is run as N layers in a row; every layer has f16 inputs (weights, history keys and values)
// of its own in a buffer of its own, the f32 inputs (activations) are shared: the memory and the weight stream of a whole
// model pass. Prints MEM lines (buffer sizes, process memory).
// WM_DUMP=PREFIX: run one pass and write the first WM_DUMP_N (default 4M) values of every step's output to PREFIX_<step>.bin, then exit (with WM_ONE: after two passes as one graph)
// (output comparison between backends: the inputs are the same numbers in every build of this driver).
// WM_WFILE=PATH: every f16 input takes its values from that raw little-endian fp16 file (memory order): real weights.
#include "ggml.h"
#include "ggml-backend.h"
#include "mant.h"
#include <algorithm>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

// --- tile order of the NPU's matrix unit (htp_rs/wm-linear.h); host copies for the output checks ---
// weights: row-major F16 [k per row, n rows] -> [column tile][depth tile][2,048 bytes], vector d / 2 = depths d, d + 1 of 32 columns
static void pack_w(const ggml_fp16_t * w, ggml_fp16_t * t, int64_t k, int64_t n) {
    const int64_t kt = k / 32;
    for (int64_t ct = 0; ct < n / 32; ct++) {
        for (int64_t ki = 0; ki < kt; ki++) {
            ggml_fp16_t * tile = t + (ct * kt + ki) * 1024;
            for (int j = 0; j < 16; j++) {
                for (int c = 0; c < 32; c++) {
                    const ggml_fp16_t * row  = w + (ct * 32 + c) * k + ki * 32;
                    tile[j * 64 + 2 * c]     = row[2 * j];
                    tile[j * 64 + 2 * c + 1] = row[2 * j + 1];
                }
            }
        }
    }
}

// activations: element (row r, column c) of a matrix with k columns: tile (r / 32, c / 32), vector (r % 32) / 2, lane 2 (c % 32) + (r & 1)
static inline size_t tile_at(int64_t r, int64_t c, int64_t k) {
    return ((r / 32) * (k / 32) + c / 32) * 1024 + ((r % 32) / 2) * 64 + 2 * (c % 32) + (r & 1);
}

// the same element in a tile written transposed (layout bit 64; what the attention kernel reads keys in)
static inline size_t tile_at_w(int64_t r, int64_t c, int64_t k) {
    return ((r / 32) * (k / 32) + c / 32) * 1024 + ((c % 32) / 2) * 64 + 2 * (r % 32) + (c & 1);
}

// Weights [F, N] of the fast convolution (wm-conv.h, param 4 = 1 or 2 = pair) from the plain ones [9 T C, N], both tile order.
static std::vector<ggml_fp16_t> conv_fast_weights(const std::vector<ggml_fp16_t> & w, int64_t T, int64_t C, int64_t N, int64_t F, bool pair) {
    const double             G[6][3] = { { 1. / 4, 0, 0 }, { -1. / 6, -1. / 6, -1. / 6 }, { -1. / 6, 1. / 6, -1. / 6 }, { 1. / 24, 1. / 12, 1. / 6 }, { 1. / 24, -1. / 12, 1. / 6 }, { 0, 0, 1 } };
    const double             U[4][3] = { { 1, 0, 0 }, { .5, .5, .5 }, { .5, -.5, .5 }, { 0, 0, 1 } };
    std::vector<ggml_fp16_t> g(F * N);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t k = 0; k < F; k++) {  // weights are pairs of inputs by outputs, inputs ordered as wm-conv.h says
            const int64_t c = k % C, t = pair ? 0 : k / C % T, dy = pair ? k / C % 3 : k / C / T % 3, u = pair ? k / C / 3 % 4 : 0, p = pair ? k / C / 12 : k / C / T / 3;
            double        v = 0;
            for (int dx = 0; dx < 3; dx++) {
                for (int64_t s = pair ? 0 : t; s < (pair ? 3 : t + 1); s++) {
                    v += G[p][dx] * (pair ? U[u][s] : 1) * ggml_fp16_to_fp32(w[tile_at_w(n, ((s * 3 + dy) * 3 + dx) * C + c, 9 * T * C)]);
                }
            }
            g[tile_at_w(n, k, F)] = ggml_fp32_to_fp16((float) v);
        }
    }
    return g;
}

static double now_ms() {
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

struct step {
    std::string   name;
    ggml_cgraph * gf;  // null: an idle step of us microseconds (step-file line "sleep US NAME")
    long          us;
    int           link = -1, ls = 1;  // name with _linkK: source ls of this step is the output tensor of op step K (a real hand-off)
};

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s STEPS.txt SECONDS \"SENSOR FILES\"\n", argv[0]);
        return 2;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    ggml_backend_load_all();
    const char *   bn = getenv("WM_BACKEND") ? getenv("WM_BACKEND") : "HTP0";  // GPUOpenCL: a GPU load next to an NPU run
    ggml_backend_t be = ggml_backend_dev_init(ggml_backend_dev_by_name(bn), nullptr);
    if (!be) {
        fprintf(stderr, "no %s backend\n", bn);
        return 3;
    }
    ggml_context * ctx = ggml_init({ 64u << 20, nullptr, true });

    std::vector<step>                    steps;
    std::map<std::string, ggml_tensor *> shared;  // inputs by type, shape and position among equal inputs of a node
    std::vector<ggml_tensor *>           outs;
    std::vector<bool>                    own;  // outputs that another step reads: memory of their own
    std::ifstream                        f(argv[1]);
    const int                            layers = getenv("WM_LAYERS") ? atoi(getenv("WM_LAYERS")) : 1;
    const int                            buf_layers = getenv("WM_BUF_LAYERS") && atoi(getenv("WM_BUF_LAYERS")) > 0 ? atoi(getenv("WM_BUF_LAYERS")) : 1;
    std::map<std::string, int>           grp;  // input -> buffer: 0 = shared by all layers, 1 + layer = f16 inputs of that layer
    std::vector<std::string>             lines;
    for (std::string line; std::getline(f, line);) {
        lines.push_back(line);
    }
    for (int rep = 0; rep < layers; rep++) {
    const int base = (int) outs.size();
    for (const std::string & line : lines) {
        if (line.rfind("sleep ", 0) == 0) {
            step               z = { "", nullptr, 0 };
            std::istringstream zs(line.substr(6));
            zs >> z.us >> z.name;
            steps.push_back(z);
            continue;
        }
        std::istringstream is(line);
        long               op, type, np, ns;
        int64_t            ne[4];
        int32_t            par[16] = { 0 };
        if (!(is >> op >> type >> ne[0] >> ne[1] >> ne[2] >> ne[3] >> np) || np > 16) {
            continue;
        }
        for (long i = 0; i < np; i++) {
            is >> par[i];
        }
        ggml_tensor * out = ggml_new_tensor_4d(ctx, (ggml_type) type, ne[0], ne[1], ne[2], ne[3]);
        out->op           = (ggml_op) op;
        out->flags       |= GGML_TENSOR_FLAG_COMPUTE;  // set by ggml_build_forward_expand in a normal graph; the NPU backend skips nodes without it
        memcpy(out->op_params, par, sizeof(par));
        is >> ns;
        std::map<std::string, int> seen;
        for (long i = 0; i < ns; i++) {
            long    st;
            int64_t sne[4], snb[4];
            is >> st >> sne[0] >> sne[1] >> sne[2] >> sne[3] >> snb[0] >> snb[1] >> snb[2] >> snb[3];
            char key[128];
            snprintf(key, sizeof(key), "%ld:%lld:%lld:%lld:%lld", st, (long long) sne[0], (long long) sne[1], (long long) sne[2], (long long) sne[3]);
            std::string k = std::string(key) + "#" + std::to_string(seen[key]++);
            if (op == GGML_OP_MUL_MAT && (par[8] & 1) && i != 1) {
                k += "t";  // weights in tile order: a tensor of their own, next to the row-major one of the same shape
            }
            if (layers > 1 && st == GGML_TYPE_F16) {
                k += "L" + std::to_string(rep);
            }
            if (!shared.count(k)) {
                shared[k] = ggml_new_tensor_4d(ctx, (ggml_type) st, sne[0], sne[1], sne[2], sne[3]);
                grp[k]    = layers > 1 && st == GGML_TYPE_F16 ? 1 + rep / buf_layers : 0;
            }
            out->src[i] = shared[k];
        }
        step s = { "", nullptr, 0 };
        if (!(is >> s.name)) {
            fprintf(stderr, "bad step line: %s\n", line.c_str());
            return 4;
        }
        const size_t lk = s.name.find("_link"), lsp = s.name.find("_ls");
        if (lk != std::string::npos) {
            s.link = base + atoi(s.name.c_str() + lk + 5);
            s.ls   = lsp != std::string::npos ? atoi(s.name.c_str() + lsp + 3) : (op == GGML_OP_FLASH_ATTN_EXT ? 0 : 1);
            if (s.link < 0 || s.link >= (int) outs.size() || s.ls >= ns || outs[s.link]->type != out->src[s.ls]->type ||
                !ggml_are_same_shape(outs[s.link], out->src[s.ls])) {
                fprintf(stderr, "bad link in step %s\n", s.name.c_str());
                return 4;
            }
            out->src[s.ls] = outs[s.link];
            own.resize(outs.size() + 1, false);
            own[s.link] = true;
        }
        own.resize(outs.size() + 1, false);
        s.gf = ggml_new_graph_custom(ctx, 8, false);
        ggml_graph_add_node(s.gf, out);
        steps.push_back(s);
        outs.push_back(out);
    }
    }

    // inputs side by side in one buffer, every output at the start of a second one
    const size_t pad = 4096;
    size_t       in_bytes = 0, out_bytes = 0;
    std::vector<size_t> gbytes(layers + 1, 0), goff(layers + 1, 0);
    for (auto & kv : shared) {
        in_bytes += GGML_PAD(ggml_nbytes(kv.second), pad);
        gbytes[grp[kv.first]] += GGML_PAD(ggml_nbytes(kv.second), pad);
    }
    const int check = getenv("WM_CHECK") ? atoi(getenv("WM_CHECK")) : 0;
    if (getenv("WM_DUMP") && getenv("WM_ONE")) {
        own.assign(outs.size(), true);  // read after the whole graph has run
    }
    size_t shared_out = 0;  // check 2 and linked outputs: side by side; the other outputs share one region at the start
    for (size_t i = 0; i < outs.size(); i++) {
        if (check == 2 || own[i]) {
            out_bytes += GGML_PAD(ggml_nbytes(outs[i]), pad);
        } else {
            shared_out = ggml_nbytes(outs[i]) > shared_out ? ggml_nbytes(outs[i]) : shared_out;
        }
    }
    shared_out = GGML_PAD(shared_out, pad);
    out_bytes += shared_out;
    for (int mb = getenv("WM_BALLAST_MB") ? atoi(getenv("WM_BALLAST_MB")) : 0; mb > 0; mb -= 256) {
        if (!ggml_backend_alloc_buffer(be, (size_t) 256 << 20)) {  // held to the end, never used: takes memory first
            fprintf(stderr, "ballast allocation failed\n");
            return 5;
        }
    }
    ggml_backend_buffer_t              b_out = ggml_backend_alloc_buffer(be, GGML_PAD(out_bytes, pad));
    std::vector<ggml_backend_buffer_t> b_ins(gbytes.size(), nullptr);
    const bool                         rev = getenv("WM_ALLOC_REV") != nullptr;  // last layer's buffer first: does a layer's speed follow its memory?
    for (size_t gi = 0; gi < gbytes.size(); gi++) {
        const size_t g = rev ? gbytes.size() - 1 - gi : gi;
        b_ins[g] = gbytes[g] ? ggml_backend_alloc_buffer(be, gbytes[g]) : nullptr;
        if (getenv("WM_ALLOC_GAP_MS")) {  // time for the kernel to refill its pool of large pages before the next buffer
            usleep(1000 * atoi(getenv("WM_ALLOC_GAP_MS")));
        }
        if (b_ins[g]) {  // which host mapping holds which group's inputs
            printf("BUF %zu %p %zu\n", g, ggml_backend_buffer_get_base(b_ins[g]), gbytes[g]);
        }
        if ((gbytes[g] && !b_ins[g]) || !b_out) {
            fprintf(stderr, "buffer allocation failed (input buffer %zu of %zu bytes; all inputs %zu, outputs %zu bytes)\n", g, gbytes[g], in_bytes, out_bytes);
            return 5;
        }
    }
    uint32_t                 x   = 2463534242u;
    const float              xscale = getenv("WM_XSCALE") ? (float) atof(getenv("WM_XSCALE")) : 1.0f;
    const char *             wfill  = getenv("WM_WFILL");
    const char *             xfill  = getenv("WM_XFILL");
    const float              wzero  = getenv("WM_WZERO") ? (float) atof(getenv("WM_WZERO")) : 0.0f;
    const float              whead  = getenv("WM_WHEAD") ? (float) atof(getenv("WM_WHEAD")) : 0.0f;
    const int                wmant  = getenv("WM_WMANT") ? atoi(getenv("WM_WMANT")) : -1;
    const bool               wq4    = getenv("WM_WQ4") != nullptr;
    std::vector<uint8_t>     q4(1024 / 32 * 18);  // one tile = 32 Q4_0 blocks (fp16 scale + 16 bytes of codes each)
    std::vector<float>       g32(1024);
    size_t                   nq4 = 0, cq4 = 0, tgb = 0, tgn = 0;
    const int                xmant  = getenv("WM_XMANT") ? atoi(getenv("WM_XMANT")) : -1;
    size_t                   nwm = 0, nxm = 0, cwm = 0, cxm = 0;  // values rounded, values changed by it
    if (wmant > 10 || xmant > 10) {
        fprintf(stderr, "WM_WMANT / WM_XMANT: 0 to 10 mantissa bits\n");
        return 9;
    }
    uint32_t                 zs     = 88172645u;  // places of the zeros: a stream of its own, the values stay those of the random run
    size_t                   n16 = 0, z16 = 0;
    FILE *                   wfile = getenv("WM_WFILE") ? fopen(getenv("WM_WFILE"), "rb") : nullptr;
    unsigned long long       wsum  = 0;
    if (getenv("WM_WFILE") && !wfile) {
        fprintf(stderr, "WM_WFILE: cannot open %s\n", getenv("WM_WFILE"));
        return 9;
    }
    if (wfill) {
        fprintf(stderr, "WM_WFILL: f16 inputs = %g\n", atof(wfill));
    }
    const size_t             blk = 1 << 20;
    std::vector<float>       r32(blk);
    std::vector<ggml_fp16_t> r16(blk);
    for (auto & kv : shared) {
        ggml_tensor * t = kv.second;
        const int g = grp[kv.first];
        ggml_backend_tensor_alloc(b_ins[g], t, (char *) ggml_backend_buffer_get_base(b_ins[g]) + goff[g]);
        goff[g] += GGML_PAD(ggml_nbytes(t), pad);
        if (wfile && t->type == GGML_TYPE_F16) {
            rewind(wfile);
            wsum = 0;
        }
        for (size_t done = 0, n = ggml_nelements(t); done < n; done += blk) {  // uniform in [-1, 1], as test-backend-ops
            const size_t c = n - done < blk ? n - done : blk;
            for (size_t i = 0; i < c; i++) {
                x ^= x << 13, x ^= x >> 17, x ^= x << 5;
                r32[i] = (float) (x >> 8) / 8388608.0f - 1.0f;
            }
            if (t->type == GGML_TYPE_F16 && wfill) {
                r32.assign(blk, (float) atof(wfill));
            }
            if (t->type == GGML_TYPE_F32 && xfill) {
                r32.assign(blk, (float) atof(xfill));
            }
            if (t->type == GGML_TYPE_F16 && whead > 0.0f) {
                const size_t lim = (size_t) (whead * n);
                for (size_t i = 0; i < c && done + i < lim; i++) {
                    r32[i] = 0.0f;
                    z16++;
                }
                n16 += c;
            }
            if (t->type == GGML_TYPE_F16 && wzero > 0.0f) {
                for (size_t i = 0; i < c; i++) {
                    zs ^= zs << 13, zs ^= zs >> 17, zs ^= zs << 5;
                    if ((zs >> 8) < (uint32_t) (wzero * 16777216.0f)) {
                        r32[i] = 0.0f;
                        z16++;
                    }
                }
                n16 += c;
            }
            if (t->type == GGML_TYPE_F32 && xscale != 1.0f) {
                for (size_t i = 0; i < c; i++) {
                    r32[i] *= xscale;
                }
            }
            if (t->type == GGML_TYPE_F16 && wfile) {
                if (fread(r16.data(), 2, c, wfile) != c) {
                    fprintf(stderr, "WM_WFILE: the file is shorter than the %zu values of the input\n", n);
                    return 9;
                }
                for (size_t i = 0; i < c; i++) {
                    wsum += r16[i];
                }
                if (done + c == n) {
                    fprintf(stderr, "WM_WFILE %s: %zu f16 values, word sum %llu\n", getenv("WM_WFILE"), n, wsum);
                }
            } else if (t->type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(r32.data(), r16.data(), c);
            } else if (xmant >= 0) {  // the kernel turns the f32 activations into fp16: round what it will see
                ggml_fp32_to_fp16_row(r32.data(), r16.data(), c);
                for (size_t i = 0; i < c; i++) {
                    const ggml_fp16_t v = mant_round(r16[i], xmant);
                    cxm += v != r16[i];
                    r16[i] = v;
                }
                nxm += c;
                ggml_fp16_to_fp32_row(r16.data(), r32.data(), c);
            }
            if (t->type == GGML_TYPE_F16 && wq4) {
                if (c % 1024) {
                    fprintf(stderr, "WM_WQ4: %zu values is not a whole number of tiles\n", c);
                    return 9;
                }
                for (size_t o = 0; o < c; o += 1024) {  // tile word j * 64 + 2 * ch + b -> GGUF block ch, element 2 * j + b
                    for (int i = 0; i < 1024; i++) {
                        g32[(i % 64 / 2) * 32 + (i / 64) * 2 + i % 2] = ggml_fp16_to_fp32(r16[o + i]);
                    }
                    ggml_quantize_chunk(GGML_TYPE_Q4_0, g32.data(), q4.data(), 0, 1, 1024, nullptr);
                    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(q4.data(), g32.data(), 1024);
                    for (int ch = 0; nq4 == 0 && o == 0 && ch < 32; ch++) {  // self-check on the first tile: a block holds at most 16 values
                        std::vector<float> u(g32.begin() + ch * 32, g32.begin() + ch * 32 + 32);
                        std::sort(u.begin(), u.end());
                        if (std::unique(u.begin(), u.end()) - u.begin() > 16) {
                            fprintf(stderr, "WM_WQ4: more than 16 values in a block\n");
                            return 9;
                        }
                    }
                    for (int i = 0; i < 1024; i++) {
                        const ggml_fp16_t v = ggml_fp32_to_fp16(g32[(i % 64 / 2) * 32 + (i / 64) * 2 + i % 2]);
                        cq4 += v != r16[o + i];
                        r16[o + i] = v;
                    }
                }
                nq4 += c;
            }
            if (t->type == GGML_TYPE_F16) {
                for (size_t i = 0; wmant >= 0 && i < c; i++) {
                    const ggml_fp16_t v = mant_round(r16[i], wmant);
                    cwm += v != r16[i];
                    r16[i] = v;
                }
                nwm += wmant >= 0 ? c : 0;
                for (size_t i = 1; i < c; i++) {
                    tgb += __builtin_popcount((uint16_t) (r16[i] ^ r16[i - 1]));
                }
                tgn += c - 1;
                ggml_backend_tensor_set(t, r16.data(), done * 2, c * 2);
            } else {
                ggml_backend_tensor_set(t, r32.data(), done * 4, c * 4);
            }
        }
    }
    if (wq4) {
        fprintf(stderr, "WM_WQ4: %zu f16 inputs, %zu changed\n", nq4, cq4);
    }
    if (tgn) {
        fprintf(stderr, "f16 inputs: %.2f bits differ between neighbouring words\n", (double) tgb / tgn);
    }
    if (wmant >= 0 || xmant >= 0) {
        fprintf(stderr, "WM_WMANT %d: %zu f16 inputs, %zu changed; WM_XMANT %d: %zu f32 inputs, %zu changed\n", wmant, nwm, cwm, xmant, nxm, cxm);
    }
    if (wzero > 0.0f || whead > 0.0f || xfill) {
        fprintf(stderr, "WM_WZERO %g WM_WHEAD %g: %zu of %zu f16 inputs are 0 (%.2f %%); WM_XFILL %s\n", wzero, whead, z16, n16, n16 ? 100.0 * z16 / n16 : 0.0, xfill ? xfill : "off");
    }
    size_t o_off = shared_out;
    for (size_t i = 0; i < outs.size(); i++) {
        const bool mine = check == 2 || own[i];
        ggml_backend_tensor_alloc(b_out, outs[i], (char *) ggml_backend_buffer_get_base(b_out) + (mine ? o_off : 0));
        o_off += mine ? GGML_PAD(ggml_nbytes(outs[i]), pad) : 0;
    }
    printf("READY steps %zu inputs %.0f MB outputs %.0f MB\n", steps.size(), in_bytes / 1048576.0, out_bytes / 1048576.0);
    if (layers > 1) {
        printf("MEM layers %d: f16 inputs of one layer %.1f MB, of all layers %.1f MB in %d buffers; shared f32 inputs %.1f MB; outputs %.1f MB\n", layers,
               gbytes[1] / 1048576.0, (in_bytes - gbytes[0]) / 1048576.0, layers, gbytes[0] / 1048576.0, out_bytes / 1048576.0);
        std::ifstream st("/proc/self/status");
        for (std::string l; std::getline(st, l);) {
            if (l.rfind("VmRSS", 0) == 0 || l.rfind("VmHWM", 0) == 0 || l.rfind("RssAnon", 0) == 0 || l.rfind("RssFile", 0) == 0 || l.rfind("RssShmem", 0) == 0) {
                printf("MEM %s\n", l.c_str());
            }
        }
    }

    // check of the fused activation (env WM_CHECK=1): the steps come in pairs, the same linear layer without and with the
    // squared ReLU in its output store; the second output must be the clamped square of the first. The plain linear layer
    // is checked against the phone CPU by test-backend-ops.
    // check of the tile-order layouts (env WM_CHECK=2). A step with op param 8 = 0 is a reference (stock kernel; a name
    // with "chain" takes the previous reference output as its input). A step with op param 8 != 0 is tested against the
    // last reference: its tile-order weights and input are packed here from the row-major tensors of the same shape, and
    // a tile-order output is unpacked before the comparison.
    if (check == 2) {
        int                bad = 0;
        std::vector<float> yref;
        int64_t            ref_n = 0, ref_m = 0;
        auto report = [&](const std::string & name, const std::vector<float> & y, const std::vector<float> & r) {
            double err = 0, ref = 0, mx = 0, nz = 0;
            for (size_t j = 0; j < y.size(); j++) {
                const double e = (double) y[j] - r[j];
                err += e * e, ref += (double) r[j] * r[j], nz += y[j] != 0;
                mx = fabs(e) > mx ? fabs(e) : mx;
            }
            const bool ok = y.size() == r.size() && ref > 0 && err / ref < 1e-5 && err == err;
            bad += !ok;
            printf("CHECK %s: %zu values, %.1f %% non-zero, error %.3g of the signal, largest difference %.3g (rms of the reference %.3g): %s\n",
                   name.c_str(), y.size(), 100.0 * nz / y.size(), err / ref, mx, sqrt(ref / y.size()), ok ? "OK" : "FAIL");
        };
        ggml_tensor *      att_ref = nullptr;
        std::vector<float>       yatt;
        std::vector<ggml_fp16_t> oprev;
        for (size_t i = 0; i < steps.size(); i++) {
            ggml_tensor * out = outs[i];
            const int     lay = out->op_params[8];
            if (out->op == GGML_OP_FLASH_ATTN_EXT) {
                // variant 26 (tile-order tensors) against the last other variant: Q, K, V are packed here from its inputs
                if (lay >= 26 && !att_ref) {
                    printf("CHECK %s: no reference attention step before it: FAIL\n", steps[i].name.c_str());
                    return 7;
                }
                if (lay >= 26) {
                    const int64_t H = out->op_params[4], Hk = out->op_params[5], nq = out->op_params[6], nk = out->op_params[7];
                    const int64_t DK = out->src[0]->ne[0] / H, DV = out->src[2]->ne[0] / Hk;
                    if (steps[i].link < 0) {
                        std::vector<float>       q(ggml_nelements(att_ref->src[0]));
                        std::vector<ggml_fp16_t> t(ggml_nelements(out->src[0]), 0);
                        ggml_backend_tensor_get(att_ref->src[0], q.data(), 0, q.size() * 4);
                        for (int64_t h = 0; h < H; h++) {
                            for (int64_t r = 0; r < nq; r++) {
                                for (int64_t d = 0; d < DK; d++) {
                                    t[tile_at(r, h * DK + d, H * DK)] = ggml_fp32_to_fp16(q[d + DK * (r + nq * h)]);
                                }
                            }
                        }
                        ggml_backend_tensor_set(out->src[0], t.data(), 0, t.size() * 2);
                    }
                    for (int si = 1; si <= 2; si++) {
                        const int64_t            D = si == 1 ? DK : DV;
                        std::vector<ggml_fp16_t> a(ggml_nelements(att_ref->src[si])), t(ggml_nelements(out->src[si]), 0);
                        ggml_backend_tensor_get(att_ref->src[si], a.data(), 0, a.size() * 2);
                        for (int64_t g = 0; g < Hk; g++) {
                            for (int64_t r = 0; r < nk; r++) {
                                for (int64_t d = 0; d < D; d++) {
                                    t[si == 1 ? tile_at_w(r, g * D + d, Hk * D) : tile_at(r, g * D + d, Hk * D)] = a[d + D * (r + nk * g)];
                                }
                            }
                        }
                        ggml_backend_tensor_set(out->src[si], t.data(), 0, t.size() * 2);
                    }
                    ggml_backend_graph_compute(be, steps[i].gf);
                    ggml_backend_synchronize(be);
                    std::vector<ggml_fp16_t> o(ggml_nelements(out));
                    std::vector<float>       y(yatt.size());
                    ggml_backend_tensor_get(out, o.data(), 0, o.size() * 2);
                    for (int64_t r = 0; r < nq; r++) {  // the reference output is [DV, heads, rows]: one row of heads * DV per token
                        for (int64_t c = 0; c < H * DV; c++) {
                            y[r * H * DV + c] = ggml_fp16_to_fp32(o[tile_at(r, c, H * DV)]);
                        }
                    }
                    report(steps[i].name, y, yatt);
                    if (o.size() == oprev.size()) {  // against the tile-order step before it (same inputs): bits
                        size_t nd = 0;
                        for (size_t j = 0; j < o.size(); j++) {
                            nd += o[j] != oprev[j];
                        }
                        printf("CHECK %s: %zu of %zu values differ in their bits from the tile-order step before it\n", steps[i].name.c_str(), nd, o.size());
                    }
                    oprev = o;
                    yref = yatt, ref_n = H * DV, ref_m = nq;  // a following "chain" reference step continues from the reference output
                } else {
                    ggml_backend_graph_compute(be, steps[i].gf);
                    ggml_backend_synchronize(be);
                    att_ref = out;
                    oprev.clear();
                    yatt.resize(ggml_nelements(out));
                    ggml_backend_tensor_get(out, yatt.data(), 0, yatt.size() * 4);
                    yref = yatt, ref_n = out->ne[0] * out->ne[1], ref_m = out->ne[2];
                    printf("REF %s: variant %d\n", steps[i].name.c_str(), lay);
                }
                continue;
            }
            if (lay == 0) {
                if (steps[i].name.find("chain") != std::string::npos) {
                    if ((size_t) ggml_nelements(out->src[1]) != yref.size()) {
                        printf("CHECK %s: chain input does not fit the previous reference: FAIL\n", steps[i].name.c_str());
                        return 7;
                    }
                    ggml_backend_tensor_set(out->src[1], yref.data(), 0, yref.size() * 4);
                }
                ggml_backend_graph_compute(be, steps[i].gf);
                ggml_backend_synchronize(be);
                yref.resize(ggml_nelements(out));
                ggml_backend_tensor_get(out, yref.data(), 0, yref.size() * 4);
                ref_n = out->ne[0], ref_m = out->ne[1];
                printf("REF %s: %lld x %lld\n", steps[i].name.c_str(), (long long) ref_n, (long long) ref_m);
                continue;
            }
            for (int si = 0; si < 3; si += 2) {  // weights: src 0, and src 2 of the fused MLP
                ggml_tensor * wt = out->src[si];
                if (!wt || !(lay & 1)) {
                    continue;
                }
                ggml_tensor * plain = nullptr;
                for (auto & kv : shared) {
                    if (kv.second->type == GGML_TYPE_F16 && kv.second != wt && kv.first.back() != 't' && kv.second->ne[0] == wt->ne[0] &&
                        kv.second->ne[1] == wt->ne[1]) {
                        plain = kv.second;
                    }
                }
                if (!plain) {
                    printf("CHECK %s: no row-major weights of shape %lld x %lld: FAIL\n", steps[i].name.c_str(), (long long) wt->ne[0], (long long) wt->ne[1]);
                    return 7;
                }
                std::vector<ggml_fp16_t> a(ggml_nelements(wt)), b(ggml_nelements(wt));
                ggml_backend_tensor_get(plain, a.data(), 0, a.size() * 2);
                pack_w(a.data(), b.data(), wt->ne[0], wt->ne[1]);
                ggml_backend_tensor_set(wt, b.data(), 0, b.size() * 2);
            }
            ggml_tensor * xin = out->src[1];
            ggml_tensor * xf  = nullptr;  // the f32 input this step stands for
            for (auto & kv : shared) {
                if (kv.second->type == GGML_TYPE_F32 && kv.second->ne[0] == xin->ne[0] &&
                    (lay & 2 ? GGML_PAD(kv.second->ne[1], 32) == xin->ne[1] : kv.second == xin)) {
                    xf = kv.second;
                }
            }
            if (!xf && steps[i].link < 0) {
                printf("CHECK %s: no f32 input to pack: FAIL\n", steps[i].name.c_str());
                return 7;
            }
            const int64_t      k = xf ? xf->ne[0] : 0, m = xf ? xf->ne[1] : 0;
            std::vector<float> xv(k * m);
            if (xf) {
                ggml_backend_tensor_get(xf, xv.data(), 0, xv.size() * 4);
            }
            if ((lay & 2) && steps[i].link < 0) {  // a linked input was written by the step before, on the phone
                std::vector<ggml_fp16_t> t(ggml_nelements(xin), 0);
                for (int64_t r = 0; r < m; r++) {
                    for (int64_t c = 0; c < k; c++) {
                        t[tile_at(r, c, k)] = ggml_fp32_to_fp16(xv[r * k + c]);
                    }
                }
                ggml_backend_tensor_set(xin, t.data(), 0, t.size() * 2);
            }
            if (lay & 32) {  // conversion only: the reference is the input itself
                yref = xv, ref_n = k, ref_m = m;
            }
            if (ggml_backend_graph_compute(be, steps[i].gf) != GGML_STATUS_SUCCESS) {
                printf("CHECK %s: compute failed: FAIL\n", steps[i].name.c_str());
                return 7;
            }
            ggml_backend_synchronize(be);
            const int64_t      n = out->ne[0];
            std::vector<float> y(n * ref_m);
            if (n != ref_n || out->ne[1] < ref_m) {
                printf("CHECK %s: output %lld x %lld against reference %lld x %lld: FAIL\n", steps[i].name.c_str(), (long long) n, (long long) out->ne[1],
                       (long long) ref_n, (long long) ref_m);
                return 7;
            }
            if (out->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> t(ggml_nelements(out));
                ggml_backend_tensor_get(out, t.data(), 0, t.size() * 2);
                size_t pad_nz = 0;  // rows past the last real one must be zeros for a tile-order reader
                for (int64_t r = 0; r < out->ne[1]; r++) {
                    for (int64_t c = 0; c < n; c++) {
                        // layout bit 64: transposed tiles, in all columns or only in [op_params[1], op_params[2])
                        const bool        trc = (lay & 64) && (out->op_params[2] <= out->op_params[1] || (c >= out->op_params[1] && c < out->op_params[2]));
                        const ggml_fp16_t v = t[trc ? tile_at_w(r, c, n) : tile_at(r, c, n)];
                        if (r < ref_m) {
                            y[r * n + c] = ggml_fp16_to_fp32(v);
                        } else {
                            pad_nz += (v & 0x7fff) != 0;
                        }
                    }
                }
                if (pad_nz) {
                    printf("NOTE %s: %zu non-zero values in the padding rows\n", steps[i].name.c_str(), pad_nz);
                }
            } else {
                ggml_backend_tensor_get(out, y.data(), 0, y.size() * 4);
            }
            report(steps[i].name, y, yref);
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 3) {  // pairs: one linear step without and with the fused GELU / SiLU (op param 6 = 2 / 3), both F16 outputs in tile order
        int bad = 0;
        for (size_t i = 0; i + 1 < steps.size(); i += 2) {
            const size_t             n = ggml_nelements(outs[i]);
            std::vector<ggml_fp16_t> y(n), z(n);
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i], y.data(), 0, n * 2);
            ggml_backend_graph_compute(be, steps[i + 1].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i + 1], z.data(), 0, n * 2);
            double err = 0, ref = 0, mx = 0, err_q = 0, x2 = 0;
            size_t mid = 0;
            const bool silu = outs[i + 1]->op_params[6] == 3;
            for (size_t j = 0; j < n; j++) {
                const double x = ggml_fp16_to_fp32(y[j]);
                const double r = silu ? x / (1.0 + exp(-x)) : 0.5 * x * (1.0 + tanh(0.79788456080286535588 * x * (1.0 + 0.044715 * x * x)));  // ggml's formulas
                const double q = silu ? r : x / (1.0 + exp(-1.702 * x));  // the stock NPU GELU operator's formula
                const double d = ggml_fp16_to_fp32(z[j]) - r;
                err += d * d, ref += r * r, err_q += (q - r) * (q - r), x2 += x * x, mid += fabs(x) < 4;
                mx = fabs(d) > mx ? fabs(d) : mx;
            }
            const bool ok = ref > 0 && err / ref < 1e-5 && err == err;
            bad += !ok;
            printf("CHECK %s vs %s(%s): %zu values, input rms %.3g, %.1f %% inside +-4, error %.3g of the signal, largest difference %.3g; the stock formula x*sigmoid(1.702x) would be off by %.3g of the signal: %s\n",
                   steps[i + 1].name.c_str(), silu ? "SiLU" : "GELU", steps[i].name.c_str(), n, sqrt(x2 / n), 100.0 * mid / n, err / ref, mx, err_q / ref, ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 8) {  // steps 0..3 = q,k,v | attention | o + residual | MLP, step 4 = the same layer as ONE op (layout bit 512).
        // The chain's intermediates are carried by hand: q, k, v are cut out of step 0's output, k and v become the last
        // keys of the history. Inputs are written right before every step: steps share tensors of equal shape.
        if (steps.size() != 5) {
            printf("CHECK layer: the file needs 5 steps: FAIL\n");
            return 8;
        }
        ggml_tensor * A = outs[0], * B = outs[1], * C = outs[2], * D = outs[3], * E = outs[4];
        ggml_tensor * blob = E->src[0], * X = E->src[1], * K = E->src[2], * V = E->src[3];
        auto get = [](ggml_tensor * t) {
            std::vector<uint8_t> v(ggml_nbytes(t));
            ggml_backend_tensor_get(t, v.data(), 0, v.size());
            return v;
        };
        auto put = [](ggml_tensor * t, const std::vector<uint8_t> & v, size_t off) { ggml_backend_tensor_set(t, v.data() + off, 0, ggml_nbytes(t)); };
        auto run = [&](int i) {
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
        };
        const std::vector<uint8_t> w = get(blob), x0 = get(X), k0 = get(K), v0 = get(V);
        const size_t tile = 2048, nt = A->ne[0] / 32, qt = X->ne[0] / 32, kt = K->ne[0] / 32, rt = X->ne[1] / 32;
        const size_t keys = (size_t) E->op_params[5], r0 = (keys - X->ne[1]) / 32;
        ggml_tensor * wt[4] = { A->src[0], C->src[0], D->src[0], D->src[2] };
        size_t        off   = 0;
        for (ggml_tensor * t : wt) {
            off += ggml_nbytes(t);
        }
        if (off != w.size() || nt != qt + 2 * kt || ggml_nbytes(B->src[0]) != rt * qt * tile || ggml_nbytes(B->src[1]) != k0.size() ||
            ggml_nbytes(B->src[2]) != v0.size() || ggml_nbytes(C->src[1]) != ggml_nbytes(B) || ggml_nbytes(D) != ggml_nbytes(E) || (r0 + rt) * kt * tile > k0.size()) {
            printf("CHECK layer: the five steps do not fit each other: FAIL\n");
            return 8;
        }
        off = 0;
        for (ggml_tensor * t : wt) {  // the chain's weights = the parts of the blob
            put(t, w, off);
            off += ggml_nbytes(t);
        }
        put(A->src[1], x0, 0);
        run(0);
        const std::vector<uint8_t> a = get(A);
        std::vector<uint8_t>       q(rt * qt * tile), kk = k0, vv = v0;
        for (size_t r = 0; r < rt; r++) {
            memcpy(q.data() + r * qt * tile, a.data() + r * nt * tile, qt * tile);
            memcpy(kk.data() + (r0 + r) * kt * tile, a.data() + (r * nt + qt) * tile, kt * tile);
            memcpy(vv.data() + (r0 + r) * kt * tile, a.data() + (r * nt + qt + kt) * tile, kt * tile);
        }
        put(B->src[0], q, 0), put(B->src[1], kk, 0), put(B->src[2], vv, 0);
        run(1);
        put(C->src[1], get(B), 0), put(C->src[2], x0, 0);
        run(2);
        const std::vector<uint8_t> c = get(C);
        put(D->src[1], c, 0), put(D->src[3], c, 0);
        run(3);
        const std::vector<uint8_t> ref = get(D);
        put(X, x0, 0), put(K, k0, 0), put(V, v0, 0);
        put(E->src[4], std::vector<uint8_t>(ref.size(), 0), 0);  // the scratch may be a tensor the chain used: no leftovers
        put(E, std::vector<uint8_t>(ref.size(), 0), 0);  // zeros: an op the NPU refuses writes nothing
        run(4);
        const std::vector<uint8_t> e = get(E), ke = get(K), ve = get(V);
        const float * pe = (const float *) e.data(), * pr = (const float *) ref.data();
        double        err = 0, sig = 0;
        size_t        nbit = 0, nk = 0, nv = 0;
        for (size_t j = 0; j < e.size() / 4; j++) {
            err += ((double) pe[j] - pr[j]) * ((double) pe[j] - pr[j]), sig += (double) pr[j] * pr[j];
            nbit += memcmp(pe + j, pr + j, 4) != 0;
        }
        for (size_t j = 0; j < ke.size(); j += 2) {
            nk += memcmp(ke.data() + j, kk.data() + j, 2) != 0, nv += memcmp(ve.data() + j, vv.data() + j, 2) != 0;
        }
        const bool ok = sig > 0 && err == err && err / sig < 1e-5 && nk == 0 && nv == 0;
        printf("CHECK %s against the four ops one after the other: %zu of %zu output values differ in their bits (error %.3g of the signal, rms %.3g); "
               "history after the call: %zu key and %zu value words differ: %s\n",
               steps[4].name.c_str(), nbit, e.size() / 4, err / sig, sqrt(sig / (e.size() / 4)), nk, nv, ok ? "OK" : "FAIL");
        ggml_backend_free(be);
        return ok ? 0 : 8;
    }
    if (check == 7) {  // step 0: tile-order attention for one pass; step 1: the same for two passes in one call (2x the query
        // rows, h more keys, op param 15 = h). Pass 1 = first half of the rows on the keys without the last h, pass 2 = second
        // half on the keys without the first h: each computed by step 0 on its slice of step 1's inputs.
        ggml_tensor * a = outs[0], * b = outs[1];
        const size_t  qb = ggml_nbytes(a->src[0]), ob = ggml_nbytes(a);
        const int64_t h = b->src[1]->ne[1] - a->src[1]->ne[1];  // the mask of step 1 (op param 15) must hide exactly these
        if (steps.size() != 2 || ggml_nbytes(b->src[0]) != 2 * qb || ggml_nbytes(b) != 2 * ob || h <= 0 || h % 32) {
            printf("CHECK two passes: the two steps do not fit: FAIL\n");
            return 7;
        }
        std::vector<uint8_t> in[3], y(2 * ob), z(2 * ob, 0);
        for (int si = 0; si < 3; si++) {
            in[si].resize(ggml_nbytes(b->src[si]));
            ggml_backend_tensor_get(b->src[si], in[si].data(), 0, in[si].size());
        }
        for (int pass = 0; pass < 2; pass++) {
            ggml_backend_tensor_set(a->src[0], in[0].data() + pass * qb, 0, qb);
            for (int si = 1; si < 3; si++) {  // keys and values by row tile: pass 2 starts h / 32 row tiles later
                const size_t tile_row = (size_t) (a->src[si]->ne[0] / 32) * 2048;
                ggml_backend_tensor_set(a->src[si], in[si].data() + pass * (h / 32) * tile_row, 0, ggml_nbytes(a->src[si]));
            }
            ggml_backend_tensor_set(a, z.data(), 0, ob);  // zeros: an op the NPU refuses writes nothing
            ggml_backend_graph_compute(be, steps[0].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(a, y.data() + pass * ob, 0, ob);
        }
        ggml_backend_tensor_set(b, z.data(), 0, 2 * ob);
        ggml_backend_graph_compute(be, steps[1].gf);
        ggml_backend_synchronize(be);
        ggml_backend_tensor_get(b, z.data(), 0, 2 * ob);
        int bad = 0;
        for (int pass = 0; pass < 2; pass++) {  // same tile order on both sides: compare value by value
            const ggml_fp16_t * py = (const ggml_fp16_t *) (y.data() + pass * ob), * pz = (const ggml_fp16_t *) (z.data() + pass * ob);
            double err = 0, ref = 0, mx = 0;
            for (size_t j = 0; j < ob / 2; j++) {
                const double d = (double) ggml_fp16_to_fp32(pz[j]) - ggml_fp16_to_fp32(py[j]);
                err += d * d, ref += (double) ggml_fp16_to_fp32(py[j]) * ggml_fp16_to_fp32(py[j]), mx = fabs(d) > mx ? fabs(d) : mx;
            }
            const bool ok = ref > 0 && err / ref < 1e-5 && err == err;
            bad += !ok;
            printf("CHECK %s, pass %d against %s on its own keys: %zu values, error %.3g of the signal, largest difference %.3g (rms of the reference %.3g): %s\n",
                   steps[1].name.c_str(), pass + 1, steps[0].name.c_str(), ob / 2, err / ref, mx, sqrt(ref / (ob / 2)), ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 6) {  // pairs: one step on m rows and on 2m rows; both halves of the 2m-row output must equal the m-row output
        int bad = 0;
        for (size_t i = 0; i + 1 < steps.size(); i += 2) {
            ggml_tensor * a = outs[i], * b = outs[i + 1];
            for (int k = 0; k < GGML_MAX_SRC && a->src[k] && b->src[k]; k++) {  // the m-row f32 inputs, twice, into the 2m-row inputs
                ggml_tensor * sa = a->src[k], * sb = b->src[k];
                // f32 rows, or fp16 in tile order (m a multiple of 32: whole row tiles): the m-row bytes twice
                if (sa->type == sb->type && sa->ne[0] == sb->ne[0] && 2 * sa->ne[1] == sb->ne[1]) {
                    std::vector<uint8_t> v(ggml_nbytes(sa));
                    ggml_backend_tensor_get(sa, v.data(), 0, v.size());
                    ggml_backend_tensor_set(sb, v.data(), 0, v.size());
                    ggml_backend_tensor_set(sb, v.data(), v.size(), v.size());
                }
            }
            const bool    f16 = a->type == GGML_TYPE_F16;  // tile-order fp16 output [n, rows padded to 32]
            const int64_t n = a->ne[0], m = f16 ? b->ne[1] / 2 : a->ne[1];
            std::vector<uint8_t> ya(ggml_nbytes(a)), yb(ggml_nbytes(b));
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(a, ya.data(), 0, ya.size());  // the two outputs share one region: read before the next step runs,
            ggml_backend_tensor_set(b, yb.data(), 0, yb.size());  // and clear it (yb is still zeros; an op the NPU refuses writes nothing)
            ggml_backend_graph_compute(be, steps[i + 1].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(b, yb.data(), 0, yb.size());
            size_t diff = 0;
            double err = 0, ref = 0;  // f32 outputs: how far the first m rows of the 2m-row result are from the m-row result
            for (int64_t r = 0; r < m; r++) {
                for (int64_t c = 0; c < n; c++) {
                    if (f16) {
                        const uint16_t * pa = (const uint16_t *) ya.data(), * pb = (const uint16_t *) yb.data();
                        diff += pa[tile_at(r, c, n)] != pb[tile_at(r, c, n)] || pa[tile_at(r, c, n)] != pb[tile_at(r + m, c, n)];
                    } else {
                        const uint32_t * pa = (const uint32_t *) ya.data(), * pb = (const uint32_t *) yb.data();
                        diff += pa[r * n + c] != pb[r * n + c] || pa[r * n + c] != pb[(r + m) * n + c];
                        const double d = (double) ((const float *) pb)[r * n + c] - ((const float *) pa)[r * n + c];
                        err += d * d, ref += (double) ((const float *) pa)[r * n + c] * ((const float *) pa)[r * n + c];
                    }
                }
            }
            bad += diff != 0;
            printf("CHECK %s (2 x %lld rows) vs %s: %zu of %lld values differ in their bits (error %.3g of the signal): %s\n", steps[i + 1].name.c_str(), (long long) m,
                   steps[i].name.c_str(), diff, (long long) (m * n), ref > 0 ? err / ref : 0.0, diff ? "FAIL" : "OK");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 5) {  // the last two steps must agree (f32 outputs): a linked chain of kernels against the fused kernel
        const size_t       n = ggml_nelements(outs.back());
        std::vector<float> y(n), z(n);
        for (size_t i = 0; i < steps.size(); i++) {
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            if (i + 2 == steps.size()) {  // the two outputs share one region: read the first before the second is computed,
                ggml_backend_tensor_get(outs[i], y.data(), 0, n * 4);  // and clear it (an op the NPU refuses writes nothing)
                ggml_backend_tensor_set(outs.back(), z.data(), 0, n * 4);  // z is still all zeros
            }
        }
        ggml_backend_tensor_get(outs.back(), z.data(), 0, n * 4);
        double err = 0, ref = 0, mx = 0;
        for (size_t j = 0; j < n; j++) {
            const double d = (double) z[j] - y[j];
            err += d * d, ref += (double) y[j] * y[j], mx = fabs(d) > mx ? fabs(d) : mx;
        }
        const bool ok = ref > 0 && err / ref < 1e-5 && err == err;
        printf("CHECK %s vs %s: %zu values, error %.3g of the signal, largest difference %.3g (rms of the reference %.3g): %s\n", steps.back().name.c_str(),
               steps[steps.size() - 2].name.c_str(), n, err / ref, mx, sqrt(ref / n), ok ? "OK" : "FAIL");
        ggml_backend_free(be);
        return ok ? 0 : 7;
    }
    if (check == 4) {  // pairs: one f32-output linear step without and with the residual (layout bit 128, the last source)
        int bad = 0;
        for (size_t i = 0; i + 1 < steps.size(); i += 2) {
            const size_t       n = ggml_nelements(outs[i]);
            std::vector<float> y(n), z(n), r(n);
            ggml_tensor *      res = nullptr;
            for (int k = 0; k < GGML_MAX_SRC && outs[i + 1]->src[k]; k++) {
                res = outs[i + 1]->src[k];
            }
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i], y.data(), 0, n * 4);
            ggml_backend_graph_compute(be, steps[i + 1].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i + 1], z.data(), 0, n * 4);
            ggml_backend_tensor_get(res, r.data(), 0, n * 4);
            double err = 0, ref = 0, without = 0, mx = 0;
            for (size_t j = 0; j < n; j++) {
                const double t = (double) y[j] + r[j], d = z[j] - t;
                err += d * d, ref += t * t, without += ((double) z[j] - y[j]) * ((double) z[j] - y[j]);
                mx = fabs(d) > mx ? fabs(d) : mx;
            }
            const bool ok = ref > 0 && err / ref < 1e-10 && err < 1e-6 * without && err == err;  // far below the residual's own share
            bad += !ok;
            printf("CHECK %s vs %s + residual: %zu values, error %.3g of the signal, largest difference %.3g; the residual itself is %.3g of the signal: %s\n",
                   steps[i + 1].name.c_str(), steps[i].name.c_str(), n, err / ref, mx, without / ref, ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 10) {  // pairs: a linear step on the unfolded picture (tile order), then the convolution (layout bit 2048) of that picture, same weights
        int        bad = 0;
        const auto at  = [](int64_t r, int64_t c, int64_t n) { return (size_t) (((r / 32) * (n / 32) + c / 32) * 1024 + (r % 32) / 2 * 64 + (c % 32) * 2 + (r & 1)); };
        for (size_t i = 0; i + 1 < steps.size(); i += 2) {
            const int32_t *          par = outs[i + 1]->op_params;
            const int64_t            W = par[1], H = par[2], T = par[3], C = outs[i + 1]->src[1]->ne[0], K = 9 * T * C, N = outs[i]->ne[0];
            std::vector<ggml_fp16_t> x(ggml_nelements(outs[i + 1]->src[1])), u(ggml_nelements(outs[i]->src[1]), 0), y(ggml_nelements(outs[i])), z(y.size());
            std::vector<uint8_t>     w(ggml_nbytes(outs[i]->src[0]));
            ggml_backend_tensor_get(outs[i]->src[0], w.data(), 0, w.size());
            ggml_backend_tensor_set(outs[i + 1]->src[0], w.data(), 0, w.size());
            ggml_backend_tensor_get(outs[i + 1]->src[1], x.data(), 0, x.size() * 2);
            for (int64_t q = 0; q < W * H; q++) {
                for (int64_t k = 0; k < K; k++) {
                    const int64_t c = k % C, dx = k / C % 3 - 1, dy = k / C / 3 % 3 - 1, t = k / C / 9, px = q % W + dx, py = q / W + dy;
                    u[at(q, k, K)] = px < 0 || px >= W || py < 0 || py >= H ? 0 : x[at((t * H + py) * W + px, c, C)];
                }
            }
            ggml_backend_tensor_set(outs[i]->src[1], u.data(), 0, u.size() * 2);
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i], y.data(), 0, y.size() * 2);
            std::vector<ggml_fp16_t> none(z.size(), 0x7e00);  // a refused step leaves these
            ggml_backend_tensor_set(outs[i + 1], none.data(), 0, none.size() * 2);
            ggml_backend_graph_compute(be, steps[i + 1].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i + 1], z.data(), 0, z.size() * 2);
            double err = 0, ref = 0;
            size_t nd = 0;
            for (size_t j = 0; j < (size_t) (W * H * N); j++) {
                const double a = ggml_fp16_to_fp32(y[j]), b = ggml_fp16_to_fp32(z[j]);
                err += (a - b) * (a - b), ref += a * a, nd += y[j] != z[j];
            }
            const bool ok = ref > 0 && err == err && sqrt(err / ref) < 1e-3;
            bad += !ok;
            printf("CHECK %s vs %s: %lld values, error %.3g, %zu differ in their bits: %s\n", steps[i + 1].name.c_str(), steps[i].name.c_str(), (long long) (W * H * N), sqrt(err / ref), nd, ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 11) {  // pairs: the direct convolution, then a fast one (op param 4 = 1 or 2) with the transformed weights of the first; both against double
        int          bad     = 0;                // (param 4 = 2 makes two pictures: the direct step then runs twice, one input picture further)
        for (size_t i = 0; i + 1 < steps.size(); i += 2) {
            const int32_t *          par = outs[i + 1]->op_params;
            const bool               pair = par[4] == 2;
            const int64_t            W = par[1], H = par[2], T = par[3], C = outs[i + 1]->src[1]->ne[0], N = outs[i]->ne[0], K = 9 * T * C, F = outs[i + 1]->src[0]->ne[0], P = W * H;
            std::vector<ggml_fp16_t> x(ggml_nelements(outs[i + 1]->src[1])), w(K * N), r[2];
            ggml_backend_tensor_get(outs[i + 1]->src[1], x.data(), 0, x.size() * 2);
            for (int64_t j = 0; j < K * N; j++) {
                w[j] = ggml_fp32_to_fp16((float) ((rand() / (double) RAND_MAX * 2 - 1) / sqrt((double) K)));
            }
            const std::vector<ggml_fp16_t> g = conv_fast_weights(w, T, C, N, F, pair);
            ggml_backend_tensor_set(outs[i]->src[0], w.data(), 0, w.size() * 2);
            ggml_backend_tensor_set(outs[i + 1]->src[0], g.data(), 0, g.size() * 2);
            for (int f = 0; f < 2; f++) {
                r[f].assign(ggml_nelements(outs[i + 1]), 0x7e00);  // a refused step leaves these
                for (int64_t o = 0; o < (f == 0 && pair ? 2 : 1); o++) {
                    ggml_backend_tensor_set(outs[i + f], r[f].data(), 0, ggml_nbytes(outs[i + f]));
                    if (f == 0) {
                        ggml_backend_tensor_set(outs[i]->src[1], x.data() + o * P * C, 0, ggml_nbytes(outs[i]->src[1]));
                    } else {
                        ggml_backend_tensor_set(outs[i + 1]->src[1], x.data(), 0, x.size() * 2);
                    }
                    ggml_backend_graph_compute(be, steps[i + f].gf);
                    ggml_backend_synchronize(be);
                    ggml_backend_tensor_get(outs[i + f], r[f].data() + o * P * N, 0, ggml_nbytes(outs[i + f]));
                }
            }
            double err[2] = { 0, 0 }, ref = 0, far = 0;
            for (int64_t s = 0; s < 6000; s++) {  // sampled against double; half of them at the picture's border
                const int64_t n = rand() % N, o = pair ? rand() % 2 : 0, px = s % 4 == 0 ? (s % 8 ? 0 : W - 1) : rand() % W, py = s % 4 == 2 ? (s % 8 == 2 ? 0 : H - 1) : rand() % H;
                double        v = 0;
                for (int64_t k = 0; k < K; k++) {
                    const int64_t c = k % C, qx = px + k / C % 3 - 1, qy = py + k / C / 3 % 3 - 1, t = k / C / 9 + o;
                    if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
                        v += (double) ggml_fp16_to_fp32(x[tile_at((t * H + qy) * W + qx, c, C)]) * ggml_fp16_to_fp32(w[tile_at_w(n, k, K)]);
                    }
                }
                for (int f = 0; f < 2; f++) {
                    const double e = ggml_fp16_to_fp32(r[f][tile_at((o * H + py) * W + px, n, N)]) - v;
                    err[f] += e * e;
                }
                ref += v * v;
            }
            size_t unwritten = 0;
            for (size_t j = 0; j < r[1].size(); j++) {
                unwritten += r[0][j] == 0x7e00 || r[1][j] == 0x7e00;
                far = std::max(far, fabs((double) ggml_fp16_to_fp32(r[0][j]) - ggml_fp16_to_fp32(r[1][j])) / sqrt(ref / 6000));
            }
            const bool ok = sqrt(err[0] / ref) < 1e-3 && sqrt(err[1] / ref) < 4e-3 && far < 0.05 && !unwritten;
            bad += !ok;
            printf("CHECK %s: error against double: direct %.3g, fast %.3g; largest difference of any value %.3g rms: %s\n", steps[i + 1].name.c_str(), sqrt(err[0] / ref), sqrt(err[1] / ref), far, ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 12) {  // fast convolutions with fused norm, SiLU, bias, residual (op param 5) against double precision
        int        bad = 0;
        const auto rnd = [](double lim) { return (rand() / (double) RAND_MAX * 2 - 1) * lim; };
        for (size_t i = 0; i < steps.size(); i++) {
            ggml_tensor *            o = outs[i], * x = o->src[1], * raw = o->op_params[5] & 1 ? o->src[3] : nullptr;
            const int32_t *          par = o->op_params;
            const int                fuse = par[5];
            const int                split = par[4] == 5 ? 3 : par[4] == 6 ? 4 : 0, up = par[4] == 7 ? 2 : 1;  // up: x is half as large
            const bool               pair = par[4] == 2 || split == 4;
            const int64_t            W = par[1], H = par[2], T = par[3], C = x->ne[0], N = o->ne[0], K = 9 * T * C, F = pair ? 72 * C : 18 * T * C, P = W * H, Wx = (W / up + 31) / 32 * 32, Px = Wx * (H / up);
            const int64_t            pics = pair ? 4 : T, opics = pair ? 2 : 1, first = fuse & 2 ? 0 : fuse & 1 ? pics - opics : pics;  // first picture that comes raw
            std::vector<ggml_fp16_t> w(K * N), gb(C + N), xs(Px * pics * C), rs(raw ? P * opics * C : 0), h(fuse & 8 ? P * opics * N : 0), y(P * opics * N, 0x7e00), back(xs.size());
            std::vector<double>      act(xs.size());
            for (auto & v : w) {
                v = ggml_fp32_to_fp16((float) (rnd(1) / sqrt((double) K)));
            }
            for (int64_t k = 0; k < C + N; k++) {
                gb[k] = ggml_fp32_to_fp16((float) (k < C ? 0.9 + rnd(0.6) : rnd(1)));
            }
            for (auto & v : h) {
                v = ggml_fp32_to_fp16((float) rnd(1));
            }
            std::vector<double> px(C);
            for (int64_t r = 0; r < Px * pics; r++) {
                const bool   is_raw = r / P >= first;
                const double size = r % Wx >= W / up ? 0 : is_raw ? pow(10, rnd(1.5)) : 1;  // pixels of very different length
                double       ss = 0;
                for (int64_t c = 0; c < C; c++) {
                    const ggml_fp16_t v = ggml_fp32_to_fp16((float) rnd(size));
                    px[c]               = ggml_fp16_to_fp32(v);
                    ss += px[c] * px[c];
                    (is_raw && raw ? rs[tile_at(r - first * P, c, C)] : xs[tile_at(r, c, C)]) = v;
                    if (is_raw && raw) {
                        xs[tile_at(r, c, C)] = 0x7e00;  // NaN until the kernel writes it
                    }
                }
                for (int64_t c = 0; c < C; c++) {
                    const double v = is_raw ? px[c] / sqrt(ss / C) * ggml_fp16_to_fp32(gb[c]) : px[c];
                    act[r * C + c] = is_raw ? v / (1 + exp(-v)) : v;
                }
            }
            std::vector<ggml_fp16_t> g = conv_fast_weights(w, T, C, N, F, pair);
            if (split) {  // the same weights by passes: inputs (point, dy, channel), outputs (pass, channel)
                const int                      order[4] = { 1, 2, 0, 3 };
                const int64_t                  S = 18 * C;
                const std::vector<ggml_fp16_t> f = g;
                for (int64_t u = 0; u < split; u++) {
                    for (int64_t n = 0; n < N; n++) {
                        for (int64_t k = 0; k < S; k++) {
                            const int64_t c = k % C, dy = k / C % 3, p = k / C / 3;
                            g[tile_at_w(u * N + n, k, S)] = f[tile_at_w(n, pair ? ((p * 4 + order[u]) * 3 + dy) * C + c : ((p * 3 + dy) * 3 + u) * C + c, F)];
                        }
                    }
                }
            }
            if (up == 2) {  // inputs (row S - +, column S - +, channel)
                g.assign(9 * C * N, 0);
                for (int64_t n = 0; n < N; n++) {
                    for (int64_t k = 0; k < 9 * C; k++) {
                        double v = 0;
                        for (int q = 0; q < 9; q++) {
                            const int64_t r = k / C / 3, p = k / C % 3;
                            v += (!r || q / 3 == 2 * (r - 1)) && (!p || q % 3 == 2 * (p - 1)) ? ggml_fp16_to_fp32(w[tile_at_w(n, q * C + k % C, K)]) : 0;
                        }
                        g[tile_at_w(n, k, 9 * C)] = ggml_fp32_to_fp16((float) v);
                    }
                }
            }
            ggml_backend_tensor_set(o->src[0], g.data(), 0, g.size() * 2);
            ggml_backend_tensor_set(x, xs.data(), 0, xs.size() * 2);
            ggml_backend_tensor_set(o->src[2], gb.data(), 0, gb.size() * 2);
            if (raw) {
                ggml_backend_tensor_set(raw, rs.data(), 0, rs.size() * 2);
            }
            if (fuse & 8) {
                ggml_backend_tensor_set(o->src[raw ? 4 : 3], h.data(), 0, h.size() * 2);
            }
            ggml_backend_tensor_set(o, y.data(), 0, y.size() * 2);
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(o, y.data(), 0, y.size() * 2);
            ggml_backend_tensor_get(x, back.data(), 0, back.size() * 2);
            double err = 0, ref = 0, aerr = 0, aref = 0, amax = 0;
            size_t nan = 0, touched = 0;
            for (const ggml_fp16_t v : y) {
                nan += (v & 0x7c00) == 0x7c00;
            }
            for (int64_t r = 0; r < Px * pics; r++) {  // written back: the new pictures, all of them; everything else unchanged
                for (int64_t c = 0; c < C; c++) {
                    const ggml_fp16_t v = back[tile_at(r, c, C)];
                    if (raw && r / P >= first) {
                        const double e = ggml_fp16_to_fp32(v) - act[r * C + c];
                        nan += (v & 0x7c00) == 0x7c00;
                        aerr += e * e, aref += act[r * C + c] * act[r * C + c], amax = std::max(amax, fabs(e));
                    } else {
                        touched += v != xs[tile_at(r, c, C)];
                    }
                }
            }
            for (int64_t s = 0; s < 6000; s++) {
                const int64_t n = rand() % N, t0 = rand() % opics, qx = s % 4 == 0 ? (s % 8 ? 0 : W - 1) : rand() % W, qy = s % 4 == 2 ? (s % 8 == 2 ? 0 : H - 1) : rand() % H;
                double        v = 0;
                for (int64_t k = 0; k < K; k++) {
                    const int64_t c = k % C, ax = qx + k / C % 3 - 1, ay = qy + k / C / 3 % 3 - 1, t = k / C / 9 + t0;
                    if (ax >= 0 && ax < W && ay >= 0 && ay < H) {
                        v += act[((t * H + ay / up) * Wx + ax / up) * C + c] * ggml_fp16_to_fp32(w[tile_at_w(n, k, K)]);
                    }
                }
                ref += v * v;  // error in units of the convolution alone
                const size_t j = tile_at((t0 * H + qy) * W + qx, n, N);
                v += (fuse & 4 ? ggml_fp16_to_fp32(gb[C + n]) : 0) + (fuse & 8 ? ggml_fp16_to_fp32(h[j]) : 0);
                const double e = ggml_fp16_to_fp32(y[j]) - v;
                err += e * e;
            }
            const bool ok = sqrt(err / ref) < 4e-3 && (!raw || sqrt(aerr / aref) < 1.5e-3) && !nan && !touched;
            bad += !ok;
            printf("CHECK %s: error against double: result %.3g, activations written back %.3g (largest %.3g); not written %zu, wrongly written %zu: %s\n", steps[i].name.c_str(), sqrt(err / ref),
                   raw ? sqrt(aerr / aref) : 0.0, amax, nan, touched, ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 9) {  // pairs of steps: the same op with an f32 and with an fp16 tile-order residual (input or added), same data
        int bad = 0;
        const auto at = [](int64_t r, int64_t c, int64_t n) { return (size_t) (((r / 32) * (n / 32) + c / 32) * 1024 + (r % 32) / 2 * 64 + (c % 32) * 2 + (r & 1)); };
        for (size_t i = 0; i + 1 < steps.size(); i += 2) {
            for (int k = 0; k < GGML_MAX_SRC && outs[i]->src[k]; k++) {
                ggml_tensor *        a = outs[i]->src[k], * b = outs[i + 1]->src[k];
                std::vector<uint8_t> d(ggml_nbytes(a));
                ggml_backend_tensor_get(a, d.data(), 0, d.size());
                if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F16) {
                    float *                  x = (float *) d.data();
                    std::vector<ggml_fp16_t> t(ggml_nelements(b), 0);
                    for (int64_t r = 0; r < a->ne[1]; r++) {
                        for (int64_t c = 0; c < a->ne[0]; c++) {
                            const ggml_fp16_t h = ggml_fp32_to_fp16(x[r * a->ne[0] + c]);
                            t[at(r, c, a->ne[0])] = h, x[r * a->ne[0] + c] = ggml_fp16_to_fp32(h);
                        }
                    }
                    ggml_backend_tensor_set(a, d.data(), 0, d.size());
                    ggml_backend_tensor_set(b, t.data(), 0, t.size() * 2);
                } else {
                    ggml_backend_tensor_set(b, d.data(), 0, d.size());
                }
            }
            const int64_t            n = outs[i]->ne[0], m = std::min(outs[i]->ne[1], outs[i + 1]->ne[1]);
            const bool               tiles = outs[i]->type == GGML_TYPE_F16;
            std::vector<uint8_t>     y(ggml_nbytes(outs[i]));
            std::vector<ggml_fp16_t> z(ggml_nelements(outs[i + 1]));
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i], y.data(), 0, y.size());
            ggml_backend_graph_compute(be, steps[i + 1].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i + 1], z.data(), 0, z.size() * 2);
            double err = 0, ref = 0, least = 0;
            size_t nd = 0;
            for (int64_t r = 0; r < m; r++) {
                for (int64_t c = 0; c < n; c++) {
                    const ggml_fp16_t h = z[at(r, c, n)], g = tiles ? ((ggml_fp16_t *) y.data())[at(r, c, n)] : ggml_fp32_to_fp16(((float *) y.data())[r * n + c]);
                    const double      t = tiles ? ggml_fp16_to_fp32(g) : ((float *) y.data())[r * n + c], e = ggml_fp16_to_fp32(h) - t, l = ggml_fp16_to_fp32(g) - t;
                    err += e * e, ref += t * t, least += l * l, nd += h != g;
                }
            }
            if ((outs[i + 1]->op_params[8] & (2 | 128 | 256)) == (2 | 128)) {  // every 97th row of x W + residual in double: which form is closer
                ggml_tensor *            tw = outs[i + 1]->src[0], * tx = outs[i + 1]->src[1], * tr = outs[i + 1]->src[2];
                const int64_t            K = tw->ne[0];
                std::vector<ggml_fp16_t> w(ggml_nelements(tw)), x(ggml_nelements(tx)), q(ggml_nelements(tr));
                ggml_backend_tensor_get(tw, w.data(), 0, w.size() * 2);
                ggml_backend_tensor_get(tx, x.data(), 0, x.size() * 2);
                ggml_backend_tensor_get(tr, q.data(), 0, q.size() * 2);
                std::vector<float> wf(w.size()), xf(K);
                for (int64_t c = 0; c < n; c++) {
                    for (int64_t k = 0; k < K; k++) {
                        wf[c * K + k] = ggml_fp16_to_fp32(w[tile_at_w(c, k, K)]);
                    }
                }
                double e1 = 0, e2 = 0, e3 = 0, sq = 0, sr = 0;
                for (int64_t r = 0; r < m; r += 97) {
                    for (int64_t k = 0; k < K; k++) {
                        xf[k] = ggml_fp16_to_fp32(x[at(r, k, K)]);
                    }
                    for (int64_t c = 0; c < n; c++) {
                        double t = 0;
                        for (int64_t k = 0; k < K; k++) {
                            t += (double) xf[k] * wf[c * K + k];
                        }
                        const double res = ggml_fp16_to_fp32(q[at(r, c, n)]), v = t + res;
                        const double o1 = tiles ? ggml_fp16_to_fp32(((ggml_fp16_t *) y.data())[at(r, c, n)]) : ((float *) y.data())[r * n + c];
                        const double o2 = ggml_fp16_to_fp32(z[at(r, c, n)]), o3 = ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) v));
                        e1 += (o1 - v) * (o1 - v), e2 += (o2 - v) * (o2 - v), e3 += (o3 - v) * (o3 - v), sq += v * v, sr += res * res;
                    }
                }
                printf("EXACT %s: error f32 form %.3g, fp16 form %.3g, best possible in fp16 %.3g; residual %.3g of the rms\n", steps[i + 1].name.c_str(), sqrt(e1 / sq),
                       sqrt(e2 / sq), sqrt(e3 / sq), sqrt(sr / sq));
            }
            const bool ok = ref > 0 && err == err && sqrt(err / ref) < 1e-3;  // rms error, relative; one fp16 rounding is 2e-4
            bad += !ok;
            printf("CHECK %s vs %s: %lld values, error %.3g (one fp16 rounding: %.3g), %.2f %% of the values are not the nearest fp16 value: %s\n", steps[i + 1].name.c_str(),
                   steps[i].name.c_str(), (long long) (m * n), sqrt(err / ref), sqrt(least / ref), 100.0 * nd / (m * n), ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }
    if (check == 1) {
        int bad = 0;
        for (size_t i = 0; i + 1 < steps.size(); i += 2) {
            const size_t       n = ggml_nelements(outs[i]);
            std::vector<float> y(n), z(n);
            ggml_backend_graph_compute(be, steps[i].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i], y.data(), 0, n * 4);
            ggml_backend_graph_compute(be, steps[i + 1].gf);
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(outs[i + 1], z.data(), 0, n * 4);
            double err = 0, ref = 0, nz = 0;
            for (size_t j = 0; j < n; j++) {
                const double r = y[j] > 0 ? (double) y[j] * y[j] : 0.0;
                err += (z[j] - r) * (z[j] - r), ref += r * r, nz += z[j] != 0;
            }
            const bool ok = ref > 0 && err / ref < 1e-6;
            bad += !ok;
            printf("CHECK %s vs %s: %zu values, %.1f %% non-zero, error %.3g of the signal: %s\n", steps[i + 1].name.c_str(), steps[i].name.c_str(), n, 100.0 * nz / n, err / ref, ok ? "OK" : "FAIL");
        }
        ggml_backend_free(be);
        return bad ? 7 : 0;
    }

    if (const char * dump = getenv("WM_DUMP")) {  // one pass; the first WM_DUMP_N (default 4M) values of every step's output go to WM_DUMP_<step>.bin (raw, the output's type)
        const size_t cap = getenv("WM_DUMP_N") ? (size_t) atoll(getenv("WM_DUMP_N")) : ((size_t) 4 << 20);
        const bool   one = getenv("WM_ONE");  // all steps as one graph, twice: what an op leaves behind for the next one shows here only
        if (one) {
            ggml_cgraph * all = ggml_new_graph_custom(ctx, steps.size() * 8, false);
            for (ggml_tensor * o : outs) {
                ggml_build_forward_expand(all, o);
            }
            for (int rep = 0; rep < 2; rep++) {
                if (ggml_backend_graph_compute(be, all) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "the one-graph pass failed\n");
                    return 6;
                }
                ggml_backend_synchronize(be);
            }
        }
        for (size_t i = 0, o = 0; i < steps.size(); i++) {
            if (!steps[i].gf) {
                continue;
            }
            if (!one && ggml_backend_graph_compute(be, steps[i].gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "step %s failed\n", steps[i].name.c_str());
                return 6;
            }
            ggml_backend_synchronize(be);
            const size_t      all = (size_t) ggml_nelements(outs[o]), n = all < cap ? all : cap, b = n * ggml_type_size(outs[o]->type);
            std::vector<char> buf(b);
            ggml_backend_tensor_get(outs[o], buf.data(), 0, b);
            FILE * df = fopen((std::string(dump) + "_" + std::to_string(i) + ".bin").c_str(), "wb");
            if (!df || fwrite(buf.data(), 1, b, df) != b) {
                fprintf(stderr, "WM_DUMP: cannot write step %zu\n", i);
                return 9;
            }
            fclose(df);
            printf("DUMP %zu %s type %d values %zu\n", i, steps[i].name.c_str(), (int) outs[o]->type, n);
            o++;
        }
        ggml_backend_free(be);
        return 0;
    }

    std::vector<std::string> sensors;
    {
        std::istringstream is(argv[3]);
        for (std::string p; is >> p;) {
            sensors.push_back(p);
        }
    }
    const double t_end  = now_ms() + atof(argv[2]) * 1e3;
    const int    passes = getenv("WM_PASSES") ? atoi(getenv("WM_PASSES")) : 1 << 30;
    if (getenv("WM_ONE")) {  // the whole step list as ONE graph: one submission to the NPU per pass (with WM_LAYERS: N layers)
        if (outs.size() != steps.size()) {
            fprintf(stderr, "WM_ONE: no sleep steps\n");
            return 2;
        }
        ggml_cgraph * all = ggml_new_graph_custom(ctx, steps.size() * 8, false);
        for (ggml_tensor * o : outs) {
            ggml_build_forward_expand(all, o);
        }
        const int rest_ms = getenv("WM_REST_MS") ? atoi(getenv("WM_REST_MS")) : 0;
        const int burst   = getenv("WM_BURST") && atoi(getenv("WM_BURST")) > 0 ? atoi(getenv("WM_BURST")) : 1;
        for (int pass = 0; now_ms() < t_end && pass < passes; pass++) {
            const double t0 = now_ms();
            if (ggml_backend_graph_compute(be, all) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "the one-graph pass failed\n");
                return 6;
            }
            ggml_backend_synchronize(be);
            printf("STEP %d 0 all_%zu_steps %.3f %.3f 0.000\n", pass, steps.size(), t0, now_ms() - t0);
            if (rest_ms > 0 && (pass + 1) % burst == 0) {  // stays cold over minutes while the buffers are held
                usleep(1000 * rest_ms);
            }
        }
        ggml_backend_free(be);
        return 0;
    }
    for (int pass = 0; now_ms() < t_end && pass < passes; pass++) {
        for (size_t i = 0; i < steps.size(); i++) {
            const double t0 = now_ms();
            if (!steps[i].gf) {
                usleep(steps[i].us);
            } else if (ggml_backend_graph_compute(be, steps[i].gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "step %s failed\n", steps[i].name.c_str());
                return 6;
            }
            if (steps[i].gf) {
                ggml_backend_synchronize(be);
            }
            const double t1 = now_ms();
            std::string  vals;
            for (auto & p : sensors) {
                char      b[24] = "nan";
                const int fd    = open(p.c_str(), O_RDONLY);
                if (fd >= 0) {
                    const ssize_t n = read(fd, b, sizeof(b) - 1);
                    b[n > 0 ? n : 0] = 0;
                    close(fd);
                }
                vals += " " + std::string(b, strcspn(b, "\n"));
            }
            printf("STEP %d %zu %s %.3f %.3f %.3f%s\n", pass, i, steps[i].name.c_str(), t0, t1 - t0, now_ms() - t1, vals.c_str());
        }
    }
    ggml_backend_free(be);
    return 0;
}

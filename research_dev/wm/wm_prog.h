// wm_prog.h: loads an op list of vae_export.py / model_export.py (NAME.prog, NAME.bin) into tensors and graphs of the NPU backend.
// Used by wm_decoder.h and wm_model.cpp. The line format is described in vae_export.py; lines this loader does not know are kept
// with the graph they follow, for the caller.
#pragma once
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

static double now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void fail(const std::string & what) {
    fprintf(stderr, "FAIL %s\n", what.c_str());
    exit(4);
}

struct wm_graph {
    std::string                                     id;     // what follows "L"
    std::vector<ggml_cgraph *>                      gf;     // one, or one per op (split)
    std::vector<ggml_tensor *>                      ops;
    std::vector<std::pair<std::string, std::string>> host;  // other lines: kind, rest
};

struct wm_prog {
    ggml_backend_t                       be = nullptr;
    std::map<std::string, ggml_tensor *> t;
    std::map<std::string, std::string>   parent;
    std::map<std::string, size_t>        off;
    std::vector<std::string>             order;
    std::vector<wm_graph>                graphs;
    std::vector<std::string>             head;  // unknown lines in front of the first graph
    size_t                               n_ops = 0, n_buf = 0, total = 0, total_far = 0;

    // split: every op a graph of its own
    void load(const std::string & dir, const std::string & name, bool split = false) {
        ggml_backend_load_all();
        if (!be) { be = ggml_backend_dev_init(ggml_backend_dev_by_name("HTP0"), nullptr); }  // a second program uses the first one's
        if (!be) {
            fail("no HTP0 backend");
        }
        std::ifstream              f(dir + "/" + name + ".prog");
        ggml_context *             ctx = ggml_init({ 64u << 20, nullptr, true });
        std::vector<ggml_tensor *> ops;
        std::vector<std::string>   ops_dst;
        for (std::string line, k, n; std::getline(f, line);) {
            std::istringstream is(line);
            is >> k;
            if (k == "T") {
                int type; int64_t a, b; std::string par; size_t o;
                if (!(is >> n >> type >> a >> b >> par >> o)) { fail(line); }
                t[n] = ggml_new_tensor_2d(ctx, (ggml_type) type, a, b);
                ggml_set_name(t[n], n.c_str());
                parent[n] = par, off[n] = o;
                order.push_back(n);
            } else if (k == "L") {
                graphs.push_back({});
                graphs.back().id = line.substr(2);
                if (!split) { graphs.back().gf.push_back(ggml_new_graph_custom(ctx, 1024, false)); }
            } else if (k == "O") {
                int op, ns; std::string dst, s; int32_t par[16];
                is >> n >> op >> dst;
                for (int32_t & p : par) { is >> p; }
                is >> ns;
                if (!is || !t.count(dst) || graphs.empty()) { fail(line); }
                ggml_tensor * x = ggml_new_tensor_2d(ctx, t[dst]->type, t[dst]->ne[0], t[dst]->ne[1]);
                x->op = (ggml_op) op;
                x->flags |= GGML_TENSOR_FLAG_COMPUTE;
                memcpy(x->op_params, par, sizeof(par));
                ggml_set_name(x, n.c_str());
                for (int i = 0; i < ns; i++) {
                    if (!(is >> s) || (s != "-" && !t.count(s))) { fail(line); }
                    x->src[i] = s == "-" ? nullptr : t[s];  // "-": no tensor at this place
                }
                if (split) { graphs.back().gf.push_back(ggml_new_graph_custom(ctx, 8, false)); }
                ggml_graph_add_node(graphs.back().gf.back(), x);
                graphs.back().ops.push_back(x);
                ops.push_back(x);
                ops_dst.push_back(dst);
            } else if (graphs.empty()) {
                head.push_back(line);
            } else {
                graphs.back().host.push_back({ k, line.size() > k.size() ? line.substr(k.size() + 1) : "" });
            }
        }
        if (graphs.empty()) { fail("no graphs in " + dir + "/" + name + ".prog"); }
        n_ops = ops.size();
        // weights that every op reads as the weights of a tile-order linear layer or a convolution go beyond the NPU's 4 GB (WM_EXT=0: not)
        typedef ggml_backend_buffer_t (*alloc_ext_t)(ggml_backend_t, size_t);
        alloc_ext_t ext = (alloc_ext_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(be)), "ggml_backend_hexagon_alloc_extended");
        std::map<std::string, bool> far;
        if (ext && !(getenv("WM_EXT") && !atoi(getenv("WM_EXT")))) {
            for (const std::string & n : order) { far[n] = parent[n] == "W"; }
            for (const std::string & n : order) { if (!own(n)) { far[parent[n]] = false; } }  // views: not looked into
            for (ggml_tensor * x : ops) {
                const int lay = x->op == GGML_OP_MUL_MAT ? x->op_params[8] : 0;
                const int w   = lay == 16384 ? 3 : lay == 2048 ? (x->op_params[4] == 4 ? -1 : 0) : ((lay & 1) && !(lay & (8 | 32 | 512 | 1024 | 2048 | 16384))) ? 0 : -1;  // htp/main.c: extended_src
                for (int i = 0; i < GGML_MAX_SRC; i++) {
                    if (x->src[i] && i != w) { far[x->src[i]->name] = false; }
                }
            }
        }
        // memory: tensors side by side in buffers of up to WM_BUF_MB (512) MB (a larger tensor gets its own)
        const size_t big = (size_t) (getenv("WM_BUF_MB") ? atoi(getenv("WM_BUF_MB")) : 512) << 20;
        std::vector<std::vector<std::string>> groups;
        for (int e = 0; e < 2; e++) {
            size_t at = big;
            for (const std::string & n : order) {
                if (!own(n) || far[n] != (e == 1)) { continue; }
                const size_t b = GGML_PAD(ggml_nbytes(t[n]), 4096);
                if (at + b > big && at) { groups.push_back({}); at = 0; }
                groups.back().push_back(n);
                at += b, total += b;
            }
        }
        n_buf = groups.size();
        FILE * w = fopen((dir + "/" + name + ".bin").c_str(), "rb");
        std::vector<char> tmp;
        for (auto & g : groups) {
            size_t size = 0;
            for (auto & n : g) { size += GGML_PAD(ggml_nbytes(t[n]), 4096); }
            ggml_backend_buffer_t b = far[g[0]] ? ext(be, size) : nullptr;
            if (b) { total_far += size; } else { b = ggml_backend_alloc_buffer(be, size); }  // also when the NPU has no such mapping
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
                } else if (parent[n] == "D") {
                    t[n]->flags |= GGML_TENSOR_FLAG_INPUT;  // the NPU drops its cached copy before it reads
                }
            }
        }
        if (w) { fclose(w); }
        for (auto & n : order) {
            if (!own(n)) {
                ggml_tensor * p = t[parent[n]];
                if (!p || off[n] + ggml_nbytes(t[n]) > ggml_nbytes(p)) { fail("view " + n); }
                ggml_backend_tensor_alloc(p->buffer, t[n], (char *) p->data + off[n]);
            }
        }
        for (size_t i = 0; i < ops.size(); i++) {
            ggml_backend_tensor_alloc(t[ops_dst[i]]->buffer, ops[i], t[ops_dst[i]]->data);
        }
    }
    bool own(const std::string & n) { const std::string & p = parent[n]; return p == "W" || p == "-" || p == "D"; }
    void save(const std::string & n, const std::string & file) {
        if (!t.count(n)) { fail("no tensor " + n); }
        std::ofstream(file, std::ios::binary).write((const char *) t[n]->data, (std::streamsize) ggml_nbytes(t[n]));
    }
};

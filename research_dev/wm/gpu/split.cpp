// split.cpp: one FFN segment y = x + W2 . gelu(W1 . norm(x)) of Matrix-Game on the OnePlus 15, split BY ROWS (tokens)
// between the NPU and the GPU. x and y are one buffer each, shared by both engines without a copy: the NPU computes
// rows [0, Mn) with this branch's fused kernels (norm, up + GELU, down + residual: one graph, one call), the GPU rows
// [Mn, M) with an OpenCL chain queued at once (norm + convert, tiled fp16 matmul, GELU, tiled fp16 matmul, residual;
// the register tile of clmm.c: 12 rows x 8 outputs). Split once at the start, merged by address at the end, nothing in between.
// Trials, interleaved: A = NPU alone on all rows (the opponent), B = NPU alone on its Mn rows, C = GPU alone on its
// rows, D = both at once. One line "TRIAL i a b c d_npu d_all" (ms) per round; the NPU clock of every op is in the
// backend's profile lines of the same log (GGML_HEXAGON_PROFILE=2), read by split_med.py.
// Self-check: after a D trial, sampled rows of both parts against a CPU reference with the exact GELU.
// usage: split G [SECONDS]      G = GPU rows (multiple of 48, M - G a multiple of 32)
// env: SPLIT_SHAPE="K,H,M" (default 1536,8960,2640), SPLIT_ACC=1: GPU sums in f32 chunks (see the kernel),
//      SPLIT_PERF=high|low: performance hint of the GPU context, SPLIT_DBG=1: each GPU kernel alone, four times
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <map>
#include <string>
#include <vector>

#define DIE(...) do { printf("SPLIT FAIL: " __VA_ARGS__); printf("\n"); exit(1); } while (0)

static const char * SRC = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
#if MODE == 4
// GELU on the hidden image, as on the NPU (wm-linear.h): max(x, 0) + polynomial in t = min(|x|, 4) / 2 - 1. A kernel of
// its own: any arithmetic after the matmul loop in the same kernel (tanh, or this polynomial) made that loop 3.5x slower.
__kernel void gelu(__read_only image2d_t src, __write_only image2d_t dst) {
    const int2  at = (int2) (get_global_id(0), get_global_id(1));
    const half4 v = read_imageh(src, smp, at), t = min(fabs(v), (half4) (4.0h)) * 0.5h - 1.0h;
    half4 p = (half4) (GC8);
    p = p * t + GC7; p = p * t + GC6; p = p * t + GC5; p = p * t + GC4; p = p * t + GC3; p = p * t + GC2; p = p * t + GC1; p = p * t + GC0;
    write_imageh(dst, at, max(v, (half4) (0.0h)) + p);
}
#elif MODE == 3
// down's result (fp16 image) + residual x -> f32 rows of the shared output buffer
__kernel void fin(__read_only image2d_t src, __global const float * x, const int xoff, __global float * y, const int yoff, const int n) {
    const int o = get_global_id(1) * n + get_global_id(0) * 4;
    vstore4(convert_float4(read_imageh(src, smp, (int2) (get_global_id(0), get_global_id(1)))) + vload4(0, x + xoff + o), 0, y + yoff + o);
}
#elif MODE == 2
// rows of x (f32, shared buffer) -> RMS norm -> activation image (k / 4 texels per row)
__kernel void prep(__global const float * x, const int xoff, const int k, __write_only image2d_t act) {
    const int r = get_global_id(0);
    const __global float * p = x + xoff + r * k;
    float4 s = (float4) (0.0f);
    for (int i = 0; i < k / 4; i++) { const float4 v = vload4(i, p); s += v * v; }
    const float sc = 1.0f / sqrt((s.x + s.y + s.z + s.w) / k + 1e-6f);
    for (int i = 0; i < k / 4; i++) write_imageh(act, (int2) (i, r), convert_half4(vload4(i, p) * sc));
}
#else
// C[rows][n] = A[rows][k] . W[k][n], R rows x 4 * CB outputs per work item (clmm.c), fp16 image out.
// KC > 0: the fp16 sums are moved to f32 every KC texels.
__kernel void mm(__read_only image2d_t act, __read_only image2d_t wgt, const int kq_n, const int nx, const int ny
    , __write_only image2d_t dst) {
    if (get_global_id(0) >= nx || get_global_id(1) >= ny) return;   // global size rounded up to the work-group size
    const int xo = get_global_id(0) * CB, m0 = get_global_id(1) * R;
    half4 acc[R][CB];
    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) acc[r][j] = (half4) (0.0h);
#if KC > 0
    float4 tot[R][CB];
    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) tot[r][j] = (float4) (0.0f);
#endif
    for (int kq = 0; kq < kq_n; kq++) {
        half4 a[R];
#pragma unroll
        for (int r = 0; r < R; r++) a[r] = read_imageh(act, smp, (int2) (kq, m0 + r));
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            half4 w[CB];
#pragma unroll
            for (int j = 0; j < CB; j++) w[j] = read_imageh(wgt, smp, (int2) (xo + j, kq * 4 + kk));
#pragma unroll
            for (int r = 0; r < R; r++) {
                const half s = kk == 0 ? a[r].x : kk == 1 ? a[r].y : kk == 2 ? a[r].z : a[r].w;
#pragma unroll
                for (int j = 0; j < CB; j++) acc[r][j] += s * w[j];
            }
        }
#if KC > 0
        if ((kq + 1) % KC == 0) for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) { tot[r][j] += convert_float4(acc[r][j]); acc[r][j] = (half4) (0.0h); }
#endif
    }
    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) {
#if KC > 0
        half4 v = convert_half4(tot[r][j] + convert_float4(acc[r][j]));
#else
        half4 v = acc[r][j];
#endif
        write_imageh(dst, (int2) (xo + j, m0 + r), v);
    }
}
#endif
)CL";

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double med(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static ggml_backend_t be; static ggml_context * ctx;
static bool (*lookup)(const char *, int *, void **, size_t *, uint64_t *, size_t *);
static cl_context cx; static cl_device_id dev; static cl_command_queue q;

struct ion_ptr { cl_uint allocation_type; cl_uint host_cache_policy; int fd; void * host; };  // vendor's cl_mem_ion_host_ptr
static cl_mem import_of(ggml_tensor * t, int * off_floats) {  // as in shmem.cpp
    static std::map<int, cl_mem> m;
    int fd; void * base; size_t isz, sz; uint64_t off;
    if (!lookup(t->name, &fd, &base, &isz, &off, &sz)) DIE("the NPU backend did not publish %s", t->name);
    if (!m.count(fd)) {
        cl_int err = -1; cl_mem b = nullptr; cl_uint policy = 0x40A9;
        for (int attempt = 0; attempt < 2 && err != CL_SUCCESS; attempt++, policy = 0x40A4) {
            ion_ptr h = { 0x40A8, policy, fd, base };
            b = clCreateBuffer(cx, (1u << 29) | CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, isz, &h, &err);
        }
        if (err != CL_SUCCESS) DIE("GPU import of the NPU buffer of %s", t->name);
        m[fd] = b;
    }
    *off_floats = (int) (off / 4);
    return m[fd];
}
static cl_kernel build(const char * name, int mode, int r, int cb, int kc) {
    // GC0..GC8: the GELU polynomial of wm-linear.h (gelu_fit.py, degree 8, U = 4), fp16 values
    char opt[512]; snprintf(opt, sizeof(opt), "-DMODE=%d -DR=%d -DCB=%d -DKC=%d%s -DGC0=-0.045379639h -DGC1=0.17297363h -DGC2=-0.21765137h -DGC3=-0.017852783h -DGC4=0.30395508h -DGC5=-0.23681641h -DGC6=-0.022323608h -DGC7=0.081665039h -DGC8=-0.018615723h",
                            mode, r, cb, kc, ""); cl_int err;
    cl_program p = clCreateProgramWithSource(cx, 1, &SRC, nullptr, &err);
    if (clBuildProgram(p, 1, &dev, opt, nullptr, nullptr) != CL_SUCCESS) { char log[4096] = ""; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr); DIE("GPU kernel build (%s): %s", opt, log); }
    cl_kernel k = clCreateKernel(p, name, &err); if (err) DIE("kernel %s", name);
    return k;
}
static cl_mem img(size_t w, size_t h, void * host) {  // host given: weights (read only, as in clmm.c)
    cl_image_format fmt = { CL_RGBA, CL_HALF_FLOAT }; cl_image_desc d; memset(&d, 0, sizeof(d)); cl_int err;
    d.image_type = CL_MEM_OBJECT_IMAGE2D; d.image_width = w; d.image_height = h;
    cl_mem m = clCreateImage(cx, host ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_READ_WRITE, &fmt, &d, host, &err);
    if (err) DIE("image %zu x %zu: %d", w, h, err);
    return m;
}
// weights: row-major F16 [k per row, n rows] -> the matrix unit's tile order (wm_layer.cpp)
static void pack_w(const ggml_fp16_t * w, ggml_fp16_t * t, int64_t k, int64_t n) {
    const int64_t kt = k / 32;
    for (int64_t ct = 0; ct < n / 32; ct++) for (int64_t ki = 0; ki < kt; ki++) {
        ggml_fp16_t * tile = t + (ct * kt + ki) * 1024;
        for (int j = 0; j < 16; j++) for (int c = 0; c < 32; c++) {
            const ggml_fp16_t * row = w + (ct * 32 + c) * k + ki * 32;
            tile[j * 64 + 2 * c] = row[2 * j]; tile[j * 64 + 2 * c + 1] = row[2 * j + 1];
        }
    }
}
static ggml_tensor * at(ggml_type type, int64_t ne0, int64_t ne1, ggml_backend_buffer_t buf, size_t * off, const char * name) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, type, ne0, ne1); ggml_set_name(t, name);
    if (ggml_backend_tensor_alloc(buf, t, (char *) ggml_backend_buffer_get_base(buf) + *off) != GGML_STATUS_SUCCESS) DIE("alloc %s", name);
    *off += GGML_PAD(ggml_nbytes(t), 4096);
    return t;
}
// the NPU's three ops on the first m rows of x -> the first m rows of y (tensors placed on the shared rows)
struct npu_set { ggml_cgraph * gf; };
static npu_set npu_make(ggml_tensor * x, ggml_tensor * y, ggml_tensor * w1, ggml_tensor * w2, int64_t m, ggml_backend_buffer_t tmp, size_t * off, const char * tag) {
    const int64_t K = x->ne[0], H = w1->ne[1], pad = (m + 31) / 32 * 32;
    auto op = [&](ggml_tensor * t, std::initializer_list<ggml_tensor *> src, int act, int lay, int ks, int mc, int nc) {
        t->op = GGML_OP_MUL_MAT; t->flags |= GGML_TENSOR_FLAG_COMPUTE;
        int32_t par[16] = { 0 }; par[6] = act; par[8] = lay; par[9] = ks; par[10] = mc; par[11] = nc; memcpy(t->op_params, par, sizeof(par));
        int i = 0; for (ggml_tensor * s : src) t->src[i++] = s;
    };
    ggml_tensor * xs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, m); ggml_set_name(xs, (std::string("xs") + tag).c_str()); ggml_set_input(xs);
    ggml_backend_tensor_alloc(x->buffer, xs, x->data);  // rows [0, m) of x
    ggml_tensor * xn = ggml_rms_norm(ctx, xs, 1e-6f); xn->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_backend_tensor_alloc(tmp, xn, (char *) ggml_backend_buffer_get_base(tmp) + *off); *off += GGML_PAD(ggml_nbytes(xn), 4096);
    ggml_tensor * h = at(GGML_TYPE_F16, H, pad, tmp, off, (std::string("h") + tag).c_str());
    op(h, { w1, xn }, 2, 21, 0, 1344, 128);
    ggml_tensor * yo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, m); ggml_set_name(yo, (std::string("yo") + tag).c_str());
    ggml_backend_tensor_alloc(y->buffer, yo, y->data);                                                   // rows [0, m) of y
    op(yo, { w2, h, xs }, 0, 131, 8, 672, 512);
    npu_set s; s.gf = ggml_new_graph_custom(ctx, 8, false);
    ggml_graph_add_node(s.gf, xn); ggml_graph_add_node(s.gf, h); ggml_graph_add_node(s.gf, yo);
    return s;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int K = 1536, H = 8960, M = 2640;
    if (getenv("SPLIT_SHAPE")) sscanf(getenv("SPLIT_SHAPE"), "%d,%d,%d", &K, &H, &M);
    const int G = argc > 1 ? atoi(argv[1]) : 336, Mn = M - G, R = 12, CB = 2;  // 12 rows x 8 outputs: 96 fp16 sums per work item (more spill: 8 half4 columns = 1,000x slower)
    const double secs = argc > 2 ? atof(argv[2]) : 2.0;
    const int kc = getenv("SPLIT_ACC") ? 16 * atoi(getenv("SPLIT_ACC")) : 0;
    if (G < 0 || G % 48 || Mn % 32 || Mn <= 0 || K % 32 || H % 32) DIE("bad split: %d GPU rows of %d", G, M);
    setenv("GGML_PHONE_SHARE_PUBLISH", "1", 1);
    ggml_backend_load_all();
    be = ggml_backend_dev_init(ggml_backend_dev_by_name("HTP0"), nullptr);
    if (!be) DIE("no NPU backend");
    void * hx = dlopen("libggml-hexagon.so", RTLD_NOW);
    lookup = hx ? (decltype(lookup)) dlsym(hx, "ggml_hexagon_shared_tensor_lookup") : nullptr;
    if (!lookup) DIE("this NPU backend build has no buffer publishing");
    cl_platform_id pf; cl_int err;
    if (clGetPlatformIDs(1, &pf, nullptr) != CL_SUCCESS || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) DIE("no GPU device");
    // SPLIT_PERF=high: the vendor's performance hint on this context only (the GPU's governor is slow to raise the
    // clock for short bursts of work); nothing on the phone is changed
    const char *          ph   = getenv("SPLIT_PERF");
    cl_context_properties cp[] = { CL_CONTEXT_PLATFORM, (cl_context_properties) pf, 0x40C2 /* CL_CONTEXT_PERF_HINT_QCOM */, ph && !strcmp(ph, "low") ? 0x40C5 : 0x40C3, 0 };
    if (!ph) cp[2] = 0;
    cx = clCreateContext(cp, 1, &dev, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) DIE("GPU context (perf hint %s): %d", ph ? ph : "-", err);
    q = clCreateCommandQueue(cx, dev, 0, &err);

    // host weights (fp16 values), row-major [k per row, n rows] as ggml stores them
    std::vector<ggml_fp16_t> w1((size_t) K * H), w2((size_t) H * K), tmp((size_t) K * H);
    uint32_t seed = 12345; auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (float) (seed >> 8) / 8388608.0f - 1.0f; };  // uniform in [-1, 1)
    for (auto & v : w1) v = ggml_fp32_to_fp16(0.035f * rnd());
    for (auto & v : w2) v = ggml_fp32_to_fp16(0.035f * rnd());
    std::vector<float> xh((size_t) K * M);
    for (auto & v : xh) v = rnd() + rnd() + rnd();

    ctx = ggml_init({ (size_t) 16 << 20, nullptr, true });
    const size_t wb = (size_t) K * H * 2, xb = (size_t) K * M * 4, hb = (size_t) H * (M + 32) * 2;
    ggml_backend_buffer_t bufW = ggml_backend_alloc_buffer(be, 2 * wb + 16384), bufX = ggml_backend_alloc_buffer(be, xb + 8192), bufY = ggml_backend_alloc_buffer(be, xb + 8192),
                          bufT = ggml_backend_alloc_buffer(be, 2 * (xb + hb) + 65536);
    if (!bufW || !bufX || !bufY || !bufT) DIE("NPU buffer allocation");
    size_t ow = 0, ox = 0, oy = 0, ot = 0;
    ggml_tensor * W1 = at(GGML_TYPE_F16, K, H, bufW, &ow, "w1"), * W2 = at(GGML_TYPE_F16, H, K, bufW, &ow, "w2");
    ggml_tensor * x = at(GGML_TYPE_F32, K, M, bufX, &ox, "x.weight"), * y = at(GGML_TYPE_F32, K, M, bufY, &oy, "y.weight");
    pack_w(w1.data(), tmp.data(), K, H); ggml_backend_tensor_set(W1, tmp.data(), 0, wb);
    pack_w(w2.data(), tmp.data(), H, K); ggml_backend_tensor_set(W2, tmp.data(), 0, wb);
    ggml_backend_tensor_set(x, xh.data(), 0, xb);
    npu_set all = npu_make(x, y, W1, W2, M, bufT, &ot, "A"), part = npu_make(x, y, W1, W2, Mn, bufT, &ot, "B");

    // GPU side: weight images hold W[k][4 nq ..] at texel (nq, k) = the transposed row-major matrix
    cl_kernel kprep = nullptr, kup = nullptr, kact = nullptr, kdn = nullptr, kfin = nullptr;
    size_t    g_up[2] = { 0, 0 }, g_dn[2] = { 0, 0 }, g_act[2] = { (size_t) H / 4, (size_t) G }, g_fin[2] = { (size_t) K / 4, (size_t) G }, lws[2] = { 16, 8 }, g_prep = (size_t) G;
    if (G) {
        for (int64_t k = 0; k < K; k++) for (int64_t n = 0; n < H; n++) tmp[k * H + n] = w1[n * K + k];
        cl_mem iw1 = img(H / 4, K, tmp.data());
        for (int64_t k = 0; k < H; k++) for (int64_t n = 0; n < K; n++) tmp[k * K + n] = w2[n * H + k];
        cl_mem iw2 = img(K / 4, H, tmp.data());
        cl_mem iact = img(K / 4, G, nullptr), iraw = img(H / 4, G, nullptr), ihid = img(H / 4, G, nullptr), iout = img(K / 4, G, nullptr);
        if (getenv("SPLIT_RO")) {  // debug: a read-only activation image filled from the host (not normalized), as clmm.c has it
            std::vector<ggml_fp16_t> a16((size_t) K * G); for (size_t i = 0; i < a16.size(); i++) a16[i] = ggml_fp32_to_fp16(0.5f * xh[(size_t) Mn * K + i]);
            iact = img(K / 4, G, a16.data());
        }
        int xoff, yoff; cl_mem mx = import_of(x, &xoff), my = import_of(y, &yoff);
        xoff += Mn * K; yoff += Mn * K;  // the GPU's rows
        kprep = build("prep", 2, R, CB, 0); kup = build("mm", 0, R, CB, kc); kdn = build("mm", 0, R, CB, kc); kact = build("gelu", 4, R, CB, 0); kfin = build("fin", 3, R, CB, 0);
        clSetKernelArg(kprep, 0, sizeof(mx), &mx); clSetKernelArg(kprep, 1, sizeof(int), &xoff); clSetKernelArg(kprep, 2, sizeof(int), &K); clSetKernelArg(kprep, 3, sizeof(iact), &iact);
        int kq = K / 4, nx = H / 4 / CB, ny = G / R;
        clSetKernelArg(kup, 0, sizeof(iact), &iact); clSetKernelArg(kup, 1, sizeof(iw1), &iw1); clSetKernelArg(kup, 2, sizeof(int), &kq); clSetKernelArg(kup, 3, sizeof(int), &nx);
        clSetKernelArg(kup, 4, sizeof(int), &ny); clSetKernelArg(kup, 5, sizeof(iraw), &iraw);
        clSetKernelArg(kact, 0, sizeof(iraw), &iraw); clSetKernelArg(kact, 1, sizeof(ihid), &ihid);
        g_up[0] = ((size_t) nx + 15) / 16 * 16; g_up[1] = ((size_t) ny + 7) / 8 * 8;
        kq = H / 4; nx = K / 4 / CB;
        clSetKernelArg(kdn, 0, sizeof(ihid), &ihid); clSetKernelArg(kdn, 1, sizeof(iw2), &iw2); clSetKernelArg(kdn, 2, sizeof(int), &kq); clSetKernelArg(kdn, 3, sizeof(int), &nx);
        clSetKernelArg(kdn, 4, sizeof(int), &ny); clSetKernelArg(kdn, 5, sizeof(iout), &iout);
        clSetKernelArg(kfin, 0, sizeof(iout), &iout); clSetKernelArg(kfin, 1, sizeof(mx), &mx); clSetKernelArg(kfin, 2, sizeof(int), &xoff); clSetKernelArg(kfin, 3, sizeof(my), &my);
        clSetKernelArg(kfin, 4, sizeof(int), &yoff); clSetKernelArg(kfin, 5, sizeof(int), &K);
        g_dn[0] = ((size_t) nx + 15) / 16 * 16; g_dn[1] = ((size_t) ny + 7) / 8 * 8;
    }
    auto gpu_start = [&]() {
        if (clEnqueueNDRangeKernel(q, kprep, 1, nullptr, &g_prep, nullptr, 0, nullptr, nullptr) != CL_SUCCESS || clEnqueueNDRangeKernel(q, kup, 2, nullptr, g_up, lws, 0, nullptr, nullptr) != CL_SUCCESS ||
            clEnqueueNDRangeKernel(q, kact, 2, nullptr, g_act, nullptr, 0, nullptr, nullptr) != CL_SUCCESS ||
            clEnqueueNDRangeKernel(q, kdn, 2, nullptr, g_dn, lws, 0, nullptr, nullptr) != CL_SUCCESS ||
            clEnqueueNDRangeKernel(q, kfin, 2, nullptr, g_fin, nullptr, 0, nullptr, nullptr) != CL_SUCCESS) DIE("GPU enqueue");
        clFlush(q);
    };
    auto npu = [&](npu_set & s) { if (ggml_backend_graph_compute(be, s.gf) != GGML_STATUS_SUCCESS) DIE("NPU compute"); };
    printf("SPLIT shape K %d H %d M %d: NPU rows %d, GPU rows %d (%.1f %%), GPU sums %s\n", K, H, M, Mn, G, 100.0 * G / M, kc ? "fp16 chunks into f32" : "fp16");

    // GPU safety: a long single job makes the driver kill the process. The first use of each kernel carries one-time
    // work (weight image upload, kernel set-up), so each is run once alone; the chain after that must be under 200 ms.
    if (G) {
        double t0 = now_ms(); clEnqueueNDRangeKernel(q, kprep, 1, nullptr, &g_prep, nullptr, 0, nullptr, nullptr); clFinish(q); const double t1 = now_ms() - t0;
        t0 = now_ms(); clEnqueueNDRangeKernel(q, kup, 2, nullptr, g_up, lws, 0, nullptr, nullptr); clFinish(q); const double t2 = now_ms() - t0;
        clEnqueueNDRangeKernel(q, kact, 2, nullptr, g_act, nullptr, 0, nullptr, nullptr); clFinish(q);
        t0 = now_ms(); clEnqueueNDRangeKernel(q, kdn, 2, nullptr, g_dn, lws, 0, nullptr, nullptr); clFinish(q); const double t3 = now_ms() - t0;
        clEnqueueNDRangeKernel(q, kfin, 2, nullptr, g_fin, nullptr, 0, nullptr, nullptr); clFinish(q);
        for (int i = 0; i < 4 && getenv("SPLIT_DBG"); i++) {  // steady state of each kernel alone
            t0 = now_ms(); clEnqueueNDRangeKernel(q, kprep, 1, nullptr, &g_prep, nullptr, 0, nullptr, nullptr); clFinish(q); const double d1 = now_ms() - t0;
            t0 = now_ms(); clEnqueueNDRangeKernel(q, kup, 2, nullptr, g_up, lws, 0, nullptr, nullptr); clFinish(q); const double d2 = now_ms() - t0;
            t0 = now_ms(); clEnqueueNDRangeKernel(q, kact, 2, nullptr, g_act, nullptr, 0, nullptr, nullptr); clFinish(q); const double d5 = now_ms() - t0;
            t0 = now_ms(); clEnqueueNDRangeKernel(q, kdn, 2, nullptr, g_dn, lws, 0, nullptr, nullptr); clFinish(q); const double d3 = now_ms() - t0;
            t0 = now_ms(); clEnqueueNDRangeKernel(q, kfin, 2, nullptr, g_fin, nullptr, 0, nullptr, nullptr); clFinish(q); const double d4 = now_ms() - t0;
            printf("SPLIT dbg %d: norm %.2f, up %.2f, GELU %.2f, down %.2f, residual %.2f ms (global %zu x %zu / %zu x %zu)\n", i, d1, d2, d5, d3, d4, g_up[0], g_up[1], g_dn[0], g_dn[1]);
        }
        t0 = now_ms(); gpu_start(); clFinish(q); const double t = now_ms() - t0;
        printf("SPLIT first use of the GPU kernels: norm %.2f, up %.2f, down %.2f ms; second chain %.2f ms\n", t1, t2, t3, t);
        if (t > 200) DIE("GPU part too slow for a safe run");
    }
    npu(all); npu(part);  // warm-up
    std::vector<double> ta, tb, tc, tdn, tda; const double t_end = now_ms() + secs * 1e3;
    for (int i = 0; now_ms() < t_end; i++) {
        double t0 = now_ms(); npu(all); const double a = now_ms() - t0; double b = 0, c = 0, dn = 0, da = 0;
        if (G) {
            t0 = now_ms(); npu(part); b = now_ms() - t0;
            t0 = now_ms(); gpu_start(); clFinish(q); c = now_ms() - t0;
            t0 = now_ms(); gpu_start(); npu(part); dn = now_ms() - t0; clFinish(q); da = now_ms() - t0;
        }
        printf("TRIAL %d %.3f %.3f %.3f %.3f %.3f\n", i, a, b, c, dn, da);
        ta.push_back(a); tb.push_back(b); tc.push_back(c); tdn.push_back(dn); tda.push_back(da);
    }
    printf("SPLIT medians of %zu rounds (all rounds, clock not checked here): NPU all rows %.3f ms | NPU its rows alone %.3f | GPU its rows alone %.3f | both: NPU part %.3f, total %.3f ms\n",
           ta.size(), med(ta), med(tb), med(tc), med(tdn), med(tda));

    // self-check on the last D output (G = 0: on the A output): rows of both parts against the CPU, exact GELU
    std::vector<float> yh((size_t) K * M); ggml_backend_tensor_get(y, yh.data(), 0, xb);
    std::vector<float> f1(w1.size()), f2(w2.size());
    for (size_t i = 0; i < w1.size(); i++) { f1[i] = ggml_fp16_to_fp32(w1[i]); f2[i] = ggml_fp16_to_fp32(w2[i]); }
    bool ok = true;
    for (int part_i = 0; part_i < (G ? 2 : 1); part_i++) {
        const int rows[3] = { part_i ? Mn : 0, part_i ? Mn + G / 2 : Mn / 2, part_i ? M - 1 : Mn - 1 }; double err = 0, ref = 0, mx = 0;
        for (int r : rows) {
            const float * xr = &xh[(size_t) r * K]; double ss = 0; for (int k = 0; k < K; k++) ss += (double) xr[k] * xr[k];
            const double sc = 1.0 / sqrt(ss / K + 1e-6); std::vector<double> hd(H);
            for (int n = 0; n < H; n++) { double s = 0; const float * wr = &f1[(size_t) n * K]; for (int k = 0; k < K; k++) s += wr[k] * (xr[k] * sc);
                                          hd[n] = 0.5 * s * (1.0 + tanh(0.79788456080286535588 * s * (1.0 + 0.044715 * s * s))); }
            for (int n = 0; n < K; n++) { double s = 0; const float * wr = &f2[(size_t) n * H]; for (int k = 0; k < H; k++) s += wr[k] * hd[k];
                                          const double t = s + xr[n], d = yh[(size_t) r * K + n] - t; err += d * d; ref += t * t; mx = fabs(d) > mx ? fabs(d) : mx; }
        }
        const bool good = ref > 0 && err / ref < 1e-3 && err == err; ok = ok && good;
        printf("SPLIT check %s rows %d %d %d against the CPU: error %.3g of the signal, largest difference %.3g (rms %.3g): %s\n", part_i ? "GPU" : "NPU", rows[0], rows[1], rows[2],
               err / ref, mx, sqrt(ref / (3.0 * K)), good ? "OK" : "FAIL");
    }
    ggml_backend_free(be);
    return ok ? 0 : 7;
}

// shmem.cpp: does the OnePlus 15 gain anything when its NPU and its GPU read ONE shared buffer instead of two?
// One process holds both engines: the NPU through the fork's ggml Hexagon backend (a one-token matmul = one read of
// the whole weight tensor, in address order), the GPU through plain OpenCL on the SAME memory (the NPU buffer's
// dma-buf handle, imported with the vendor's ext-host-ptr path; no copy). Tests (lines "SHM ..."):
//  T0 same memory, no copy:  host-written data read by the GPU; GPU-written weights seen by the NPU with no host step
//                            in between (also catches stale NPU caches); NPU-written output read by the GPU.
//  T1/T2 both at once:       GB/s of each engine and the total; each alone, both on the same block, both on different
//                            blocks; block 1, 2, 4, 8, 16, 256 MB.
//  T3 one after the other:   time of the second reader when the other engine has just read the same block, against
//                            a different block, against its own re-read (16 blocks in rotation, so a block is cold).
//  T4 hand-off:              how much earlier a finished job is visible in the shared memory than the driver call
//                            returns (GPU: flag word written by the kernel; NPU: last output word), host polling.
// Self-check: T0 (and the checksum compare must fail for a wrong pattern). Nothing on the phone is changed.
// usage: shmem all | cal        env: GGML_PHONE_SHARE_PUBLISH=1 (set here), SHM_LX (GPU work-group size, 0 = driver's),
//                               SHM_POLICY (hex, default 0x40A9 io-coherent, falls back to 0x40A4 uncached)
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <map>
#include <string>
#include <thread>
#include <vector>

// every 32-bit word = two fp16 values in [1, 2): valid weights whatever the seed
#define PAT (0x3C00u | ((((g * 2654435761u) >> 12) ^ seed) & 0x3FFu)) | ((0x3C00u | ((((g * 2246822519u) >> 14) ^ (seed >> 3)) & 0x3FFu)) << 16)
#define STR2(e) #e
#define STR(e) STR2(e)
static const char * SRC =
    "__kernel void rd(__global const uint * b, const uint off, __global uint * o, __global uint * f, const uint foff, const uint seq, const uint last) {\n"
    "    const uint g = get_global_id(0);\n"
    "    const __global uint * p = b + off + g * (16u * NL);\n"   // NL loads of 64 bytes per work item
    "    uint16 s = vload16(0, p);\n"
    "    for (int i = 1; i < NL; i++) s += vload16(i, p);\n"
    "    const uint8 a = s.lo + s.hi; const uint4 c = a.lo + a.hi; const uint2 d = c.lo + c.hi;\n"
    "    o[g] = d.x + d.y;\n"
    "    if (g == last) f[foff] = seq;\n"
    "}\n"
    "__kernel void wx(__global uint * b, const uint off, const uint v) { b[off] = v; }\n"
    "__kernel void wr(__global uint * b, const uint off, const uint seed) { const uint g = get_global_id(0); b[off + g] = " STR(PAT) "; }\n";
static uint32_t pat(uint32_t g, uint32_t seed) { return PAT; }

static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double med(std::vector<double> v, double p = 0.5) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v[(size_t) (p * (v.size() - 1))]; }
#define DIE(...) do { printf("SHM failed: " __VA_ARGS__); printf("\n"); exit(1); } while (0)

static const int64_t K = 2048;  // inputs per weight row (4 KB per row in fp16)
struct T { ggml_tensor * w, * y; ggml_cgraph * gf; cl_mem mem; uint32_t off; size_t bytes; int64_t n; uint32_t seed; };

static ggml_backend_t be; static ggml_context * ctx; static ggml_tensor * x;
static ggml_backend_buffer_t bufX; static size_t offX = 0;
static bool (*lookup)(const char *, int *, void **, size_t *, uint64_t *, size_t *);
static cl_context cx; static cl_command_queue q, qp; static cl_kernel rd, wr, wx; static cl_mem obuf, fmem; static uint32_t foff; static size_t lx = 16;
static cl_uint policy = 0x40A9;
static size_t IB = 1024;  // bytes one GPU work item reads (64 x NL)

struct ion_ptr { cl_uint allocation_type; cl_uint host_cache_policy; int fd; void * host; };  // vendor's cl_mem_ion_host_ptr
static cl_mem import_of(ggml_tensor * t, uint32_t * off_words) {
    static std::map<int, cl_mem> m;
    int fd; void * base; size_t isz, sz; uint64_t off;
    if (!lookup(t->name, &fd, &base, &isz, &off, &sz)) DIE("the NPU backend did not publish %s", t->name);
    if (!m.count(fd)) {
        cl_int err = -1; cl_mem b = nullptr;
        for (int attempt = 0; attempt < 2 && err != CL_SUCCESS; attempt++) {
            ion_ptr h = { 0x40A8, policy, fd, base };
            b = clCreateBuffer(cx, (1u << 29) | CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, isz, &h, &err);
            if (err != CL_SUCCESS) { printf("SHM import with cache policy 0x%x: error %d\n", policy, err); policy = 0x40A4; }
        }
        if (err != CL_SUCCESS) DIE("GPU import of the NPU buffer");
        printf("SHM imported NPU buffer fd %d, %zu MB, into the GPU (cache policy 0x%x, no copy)\n", fd, isz >> 20, policy);
        m[fd] = b;
    }
    *off_words = (uint32_t) (off / 4);
    return m[fd];
}

static void fill(ggml_tensor * t, uint32_t seed) {
    const size_t words = ggml_nbytes(t) / 4; std::vector<uint32_t> tmp(1 << 20);
    for (size_t d = 0; d < words; d += tmp.size()) {
        const size_t c = std::min(tmp.size(), words - d);
        for (size_t i = 0; i < c; i++) tmp[i] = pat((uint32_t) (d + i), seed);
        ggml_backend_tensor_set(t, tmp.data(), d * 4, c * 4);
    }
}
static T mk(const char * name, size_t bytes, ggml_backend_buffer_t buf, size_t * off, uint32_t seed) {
    T t; t.bytes = bytes; t.n = (int64_t) (bytes / (2 * K)); t.seed = seed;
    t.w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, t.n); ggml_set_name(t.w, (std::string(name) + ".weight").c_str());
    ggml_backend_tensor_alloc(buf, t.w, (char *) ggml_backend_buffer_get_base(buf) + *off); *off += GGML_PAD(bytes, 4096);
    t.y = ggml_mul_mat(ctx, t.w, x); ggml_set_name(t.y, (std::string(name) + "y.weight").c_str());
    ggml_backend_tensor_alloc(bufX, t.y, (char *) ggml_backend_buffer_get_base(bufX) + offX); offX += GGML_PAD(t.n * 4, 4096);
    t.gf = ggml_new_graph_custom(ctx, 8, false); ggml_build_forward_expand(t.gf, t.y);
    t.mem = import_of(t.w, &t.off);
    fill(t.w, seed);
    return t;
}
static void set_x(float c) { ggml_backend_tensor_set(x, &c, 0, 4); }  // x = c * e0: y[n] = c * weight[n][0], exact
static float expect_y(int64_t n, uint32_t seed, float c) { return c * (1.0f + (float) ((((uint32_t) (n * 1024) * 2654435761u) >> 12 ^ seed) & 0x3FFu) / 1024.0f); }
static void npu(T * t) { if (ggml_backend_graph_compute(be, t->gf) != GGML_STATUS_SUCCESS) DIE("NPU compute of %s", t->w->name); }

static void set_rd(cl_mem mem, uint32_t off, uint32_t seq, uint32_t last) {
    clSetKernelArg(rd, 0, sizeof(mem), &mem); clSetKernelArg(rd, 1, 4, &off); clSetKernelArg(rd, 2, sizeof(obuf), &obuf);
    clSetKernelArg(rd, 3, sizeof(fmem), &fmem); clSetKernelArg(rd, 4, 4, &foff); clSetKernelArg(rd, 5, 4, &seq); clSetKernelArg(rd, 6, 4, &last);
}
static void enq_rd(cl_command_queue qq, size_t bytes, cl_event * ev) {
    const size_t g = bytes / IB;
    if (clEnqueueNDRangeKernel(qq, rd, 1, nullptr, &g, lx && g % lx == 0 ? &lx : nullptr, 0, nullptr, ev) != CL_SUCCESS) DIE("GPU enqueue");
}
static void gpu(T * t) { set_rd(t->mem, t->off, 0, ~0u); enq_rd(q, t->bytes, nullptr); clFinish(q); }

struct R { double gbs = 0, ms = 0; };
static void gpu_loop(T * t, double secs, R * r, std::atomic<int> * go) {
    while (!go->load()) { }
    const int batch = (int) std::max<size_t>(1, ((size_t) 16 << 20) / t->bytes);  // at least 16 MB between two clFinish
    set_rd(t->mem, t->off, 0, ~0u);
    const double t0 = now_ms(); long n = 0; double t1;
    do { for (int i = 0; i < batch; i++) enq_rd(q, t->bytes, nullptr); clFinish(q); n += batch; t1 = now_ms(); } while (t1 - t0 < secs * 1e3);
    r->ms = (t1 - t0) / n; r->gbs = n * (double) t->bytes / ((t1 - t0) * 1e6);
}
static void npu_loop(T * t, double secs, R * r) {
    const double t0 = now_ms(); long n = 0; double t1;
    do { npu(t); n++; t1 = now_ms(); } while (t1 - t0 < secs * 1e3);
    r->ms = (t1 - t0) / n; r->gbs = n * (double) t->bytes / ((t1 - t0) * 1e6);
}
static void pair(const char * what, size_t mb, T * tn, T * tg, double secs) {
    R rn, rg; std::atomic<int> go(0); std::thread th;
    if (tg) th = std::thread(gpu_loop, tg, secs, &rg, &go);
    go = 1; if (tn) npu_loop(tn, secs, &rn); if (tg) th.join();
    printf("SHM rate %3zu MB %-22s NPU %6.2f GB/s (%7.3f ms per read)  GPU %6.2f GB/s (%7.3f ms per read)  total %6.2f GB/s\n", mb, what, rn.gbs, rn.ms, rg.gbs, rg.ms, rn.gbs + rg.gbs);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string mode = argc > 1 ? argv[1] : "all";
    setenv("GGML_PHONE_SHARE_PUBLISH", "1", 1);
    if (getenv("SHM_LX")) lx = (size_t) atoi(getenv("SHM_LX"));
    if (getenv("SHM_POLICY")) policy = (cl_uint) strtoul(getenv("SHM_POLICY"), nullptr, 0);
    ggml_backend_load_all();
    be = ggml_backend_dev_init(ggml_backend_dev_by_name("HTP0"), nullptr);
    if (!be) DIE("no NPU backend");
    void * hx = dlopen("libggml-hexagon.so", RTLD_NOW);
    lookup = hx ? (decltype(lookup)) dlsym(hx, "ggml_hexagon_shared_tensor_lookup") : nullptr;
    if (!lookup) DIE("this NPU backend build has no buffer publishing");

    cl_platform_id pf; cl_device_id dev; cl_int err;
    if (clGetPlatformIDs(1, &pf, nullptr) != CL_SUCCESS || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) DIE("no GPU device");
    cx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    q = clCreateCommandQueue(cx, dev, 0, &err); qp = clCreateCommandQueue(cx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    auto build = [&](int nl) {
        char opt[32]; snprintf(opt, sizeof(opt), "-DNL=%d", nl); IB = (size_t) 64 * nl;
        cl_program p = clCreateProgramWithSource(cx, 1, &SRC, nullptr, &err);
        if (clBuildProgram(p, 1, &dev, opt, nullptr, nullptr) != CL_SUCCESS) { char log[2048] = ""; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr); DIE("GPU kernel build: %s", log); }
        rd = clCreateKernel(p, "rd", &err); wr = clCreateKernel(p, "wr", &err); wx = clCreateKernel(p, "wx", &err);
    };
    build(getenv("SHM_NL") ? atoi(getenv("SHM_NL")) : 2);  // 128 bytes per work item, work-group 16: 38-39 GB/s alone (calibration runs cal2, cal4)
    obuf = clCreateBuffer(cx, CL_MEM_READ_WRITE, (size_t) 16 << 20, nullptr, &err);  // one word per work item, up to 256 MB in 64-byte items

    ctx = ggml_init({ (size_t) 64 << 20, nullptr, true });
    static const size_t MB[7] = { 1, 2, 4, 8, 16, 64, 256 }, CB[3] = { 1, 2, 4 }; const int NC = 16;
    const bool cal = mode == "cal";
    size_t szA = 0, szB = 0, offA = 0, offB = 0;
    for (size_t s : MB) { if (cal && s != 16) continue; szA += s << 20; szB += s << 20; }
    if (!cal) for (size_t s : CB) szA += (s << 20) * NC;
    ggml_backend_buffer_t bufA = ggml_backend_alloc_buffer(be, szA + 4096), bufB = ggml_backend_alloc_buffer(be, szB + 4096);
    bufX = ggml_backend_alloc_buffer(be, (size_t) 4 << 20);
    if (!bufA || !bufB || !bufX) DIE("NPU buffer allocation (%zu + %zu MB)", szA >> 20, szB >> 20);
    x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1); ggml_set_name(x, "x.weight");
    if (!getenv("SHM_NOINPUT")) ggml_set_input(x);  // input flag: the NPU side drops its cached copy of x before every operator
    ggml_backend_tensor_alloc(bufX, x, (char *) ggml_backend_buffer_get_base(bufX) + offX); offX += 2 * 4096;
    { std::vector<float> z(K, 0.0f); ggml_backend_tensor_set(x, z.data(), 0, K * 4); set_x(1.0f); }
    ggml_tensor * flag = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024); ggml_set_name(flag, "f.weight");
    ggml_backend_tensor_alloc(bufX, flag, (char *) ggml_backend_buffer_get_base(bufX) + offX); offX += 4096;
    fmem = import_of(flag, &foff);
    volatile uint32_t * hflag = (volatile uint32_t *) flag->data;

    std::vector<T> A, B; std::vector<std::vector<T>> C(3);
    uint32_t seed = 1; char nm[32];
    for (size_t s : MB) {
        if (cal && s != 16) continue;
        snprintf(nm, sizeof(nm), "a%zu", s); A.push_back(mk(nm, s << 20, bufA, &offA, seed++));
        snprintf(nm, sizeof(nm), "b%zu", s); B.push_back(mk(nm, s << 20, bufB, &offB, seed++));
    }
    if (!cal) for (int c = 0; c < 3; c++) for (int i = 0; i < NC; i++) { snprintf(nm, sizeof(nm), "c%zu_%d", CB[c], i); C[c].push_back(mk(nm, CB[c] << 20, bufA, &offA, seed++)); }
    printf("SHM setup done: NPU buffers %zu + %zu MB, every block also mapped into the GPU\n", szA >> 20, szB >> 20);

    if (cal) {  // GPU work-group size for the linear read (16 MB block, alone)
        T plain = A[0]; plain.off = 0; plain.mem = clCreateBuffer(cx, CL_MEM_READ_WRITE, (size_t) 16 << 20, nullptr, &err);  // an ordinary GPU buffer for comparison
        { const uint32_t s2 = 5; const size_t g = plain.bytes / 4; clSetKernelArg(wr, 0, sizeof(plain.mem), &plain.mem); clSetKernelArg(wr, 1, 4, &plain.off); clSetKernelArg(wr, 2, 4, &s2); clEnqueueNDRangeKernel(q, wr, 1, nullptr, &g, nullptr, 0, nullptr, nullptr); clFinish(q); }
        for (int nl : { 1, 2, 4, 8 }) for (size_t l : { (size_t) 8, (size_t) 16, (size_t) 32 }) {
            build(nl); lx = l; printf("SHM %d bytes per work item, work-group %zu:\n", nl * 64, l);
            pair("GPU alone, shared buf", 16, nullptr, &A[0], 0.4); pair("GPU alone, own buffer", 16, nullptr, &plain, 0.4);
        }
        return 0;
    }

    // ---- T0: one memory, no copy ----
    {
        T * a = &A[0]; std::vector<uint32_t> o(a->bytes / IB); const uint32_t wi = (uint32_t) (IB / 4); long bad = 0, bad_wrong_seed = 0;
        gpu(a); clEnqueueReadBuffer(q, obuf, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr);
        for (size_t c = 0; c < o.size(); c++) {
            uint32_t e = 0, e2 = 0;
            for (uint32_t i = 0; i < wi; i++) { e += pat((uint32_t) c * wi + i, a->seed); e2 += pat((uint32_t) c * wi + i, a->seed + 1); }
            bad += o[c] != e; bad_wrong_seed += o[c] != e2;
        }
        printf("SHM T0 host-written block read by the GPU: %ld of %zu pieces differ (against a wrong pattern: %ld) %s\n", bad, o.size(), bad_wrong_seed, bad == 0 && bad_wrong_seed > 0 ? "PASS" : "FAIL");
        long wrong = 0, stale = 0; std::vector<float> y(a->n);
        npu(a);
        for (int r = 0; r < 20; r++) {  // the NPU has just read the old content; the GPU overwrites it; the NPU reads again
            const uint32_t s2 = 1000 + r; const size_t g = a->bytes / 4;
            clSetKernelArg(wr, 0, sizeof(a->mem), &a->mem); clSetKernelArg(wr, 1, 4, &a->off); clSetKernelArg(wr, 2, 4, &s2);
            clEnqueueNDRangeKernel(q, wr, 1, nullptr, &g, nullptr, 0, nullptr, nullptr); clFinish(q);
            npu(a); ggml_backend_tensor_get(a->y, y.data(), 0, a->n * 4);
            for (int64_t n = 0; n < a->n; n++) { wrong += y[n] != expect_y(n, s2, 1.0f); stale += y[n] == expect_y(n, a->seed, 1.0f) && y[n] != expect_y(n, s2, 1.0f); }
            a->seed = s2;
        }
        printf("SHM T0 GPU-written weights used by the NPU, no host step between (20 rounds x %lld rows): %ld rows wrong, %ld of them the old content %s\n", (long long) a->n, wrong, stale, wrong == 0 ? "PASS" : "FAIL");
        T * b = &A[4]; uint32_t yoff; cl_mem ymem = import_of(b->y, &yoff); long gbad = 0, hbad = 0; std::vector<float> yb(b->n); const int np = (int) (16 * 1024 / IB), fl = (int) (IB / 4); std::vector<uint32_t> og(np);
        for (int r = 0; r < 20; r++) {  // the NPU writes its output; the GPU reads that memory
            const float c = (float) (1 << (r % 4)); set_x(c); npu(b);
            set_rd(ymem, yoff, 0, ~0u); enq_rd(q, 16 * 1024, nullptr); clFinish(q);
            clEnqueueReadBuffer(q, obuf, CL_TRUE, 0, np * 4, og.data(), 0, nullptr, nullptr);
            ggml_backend_tensor_get(b->y, yb.data(), 0, b->n * 4);
            for (int c2 = 0; c2 < np; c2++) {
                uint32_t e = 0, h = 0;
                for (int i = 0; i < fl; i++) { const float v = expect_y(c2 * fl + i, b->seed, c); uint32_t u; memcpy(&u, &v, 4); e += u; memcpy(&u, &yb[c2 * fl + i], 4); h += u; }
                gbad += og[c2] != e; hbad += h != e;
            }
        }
        set_x(1.0f);
        {   // small hot data handed from the GPU to the NPU: the GPU writes the first input value, the NPU multiplies with it
            uint32_t xoff; cl_mem xmem = import_of(x, &xoff); long xw = 0; const size_t one = 1;
            for (int r = 0; r < 20; r++) {
                const float c = (float) (1 << (r % 4)); uint32_t bits; memcpy(&bits, &c, 4);
                clSetKernelArg(wx, 0, sizeof(xmem), &xmem); clSetKernelArg(wx, 1, 4, &xoff); clSetKernelArg(wx, 2, 4, &bits);
                clEnqueueNDRangeKernel(q, wx, 1, nullptr, &one, nullptr, 0, nullptr, nullptr); clFinish(q);
                npu(a); ggml_backend_tensor_get(a->y, y.data(), 0, a->n * 4);
                for (int64_t n = 0; n < a->n; n++) xw += y[n] != expect_y(n, a->seed, c);
            }
            set_x(1.0f);
            printf("SHM T0 GPU-written input value used by the NPU, no host step between (20 rounds x %lld rows): %ld rows wrong %s\n", (long long) a->n, xw, xw == 0 ? "PASS" : "FAIL");
        }
        printf("SHM T0 NPU-written output read by the GPU (20 rounds x 16 KB): GPU view wrong %ld, host view wrong %ld %s\n", gbad, hbad, gbad == 0 ? "PASS" : "FAIL");
    }

    const bool fix = mode == "fix";
    if (fix) for (int i : { 4, 5 }) for (int r = 0; r < 2; r++) {  // control: is "same block" faster because it is shared, or because buffer A is faster than buffer B
        pair("both on A", MB[i], &A[i], &A[i], 1.0); pair("both on B", MB[i], &B[i], &B[i], 1.0);
        pair("NPU on A, GPU on B", MB[i], &A[i], &B[i], 1.0); pair("NPU on B, GPU on A", MB[i], &B[i], &A[i], 1.0);
    }
    // ---- T1 / T2: both at once ----
    if (!fix) {
        gpu(&A[4]); const double t0 = now_ms(); gpu(&A[4]); const double one16 = now_ms() - t0;
        const bool big_ok = one16 * 16 < 150;  // GPU safety rule: no job over 200 ms
        printf("SHM one 16 MB GPU read: %.2f ms%s\n", one16, big_ok ? "" : " -> the 256 MB cases are skipped");
        for (size_t i = 0; i < A.size(); i++) {
            if (MB[i] == 256 && !big_ok) continue;
            pair("NPU alone", MB[i], &A[i], nullptr, 0.7);
            pair("GPU alone", MB[i], nullptr, &A[i], 0.7);
            for (int r = 0; r < (MB[i] >= 8 ? 3 : 1); r++) { pair("both, SAME block", MB[i], &A[i], &A[i], 1.0); pair("both, different blocks", MB[i], &A[i], &B[i], 1.0); }
        }
    }

    // ---- T3: one after the other ----
    auto t_npu = [&](T * t) { const double a = now_ms(); npu(t); return (now_ms() - a) * 1e3; };
    auto t_gpu = [&](T * t, double * wall) {
        cl_event ev; cl_ulong s = 0, e = 0; set_rd(t->mem, t->off, 0, ~0u); const double a = now_ms();
        enq_rd(qp, t->bytes, &ev); clFinish(qp); *wall = (now_ms() - a) * 1e3;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &s, nullptr); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &e, nullptr); clReleaseEvent(ev);
        return (double) (e - s) / 1e3;
    };
    for (int c = 0; c < 3 && !fix; c++) {
        static const char * CASE[3] = { "the other engine just read the SAME block", "the other engine just read a different block", "its own re-read" };
        for (int second = 0; second < 2; second++) {  // 0: the NPU is timed, 1: the GPU is timed
            std::vector<double> v[3], w[3];
            for (int tr = 0; tr < NC * 3 * 5; tr++) {  // the block advances every trial (cold for the timed engine), the case rotates
                const int i = tr % NC, k = tr % 3; T * me = &C[c][i], * first = &C[c][k == 1 ? (i + NC / 2) % NC : i]; double wall = 0, t;
                if (second == 0) { if (k == 2) npu(first); else gpu(first); t = t_npu(me); }
                else             { if (k == 2) gpu(first); else npu(first); t = t_gpu(me, &wall); }
                if (tr >= NC) { v[k].push_back(t); w[k].push_back(wall); }
            }
            for (int k = 0; k < 3; k++) {
                if (second == 0) printf("SHM seq %zu MB, NPU reads after %-45s: %7.1f us per call (quartiles %.1f - %.1f)\n", CB[c], CASE[k], med(v[k]), med(v[k], 0.25), med(v[k], 0.75));
                else printf("SHM seq %zu MB, GPU reads after %-45s: %7.1f us on the GPU (quartiles %.1f - %.1f), %.1f us with the driver call\n", CB[c], CASE[k], med(v[k]), med(v[k], 0.25), med(v[k], 0.75), med(w[k]));
            }
        }
    }

    // ---- T4: hand-off: when is the result in the shared memory, when does the driver call return ----
    {
        T * t = &C[2][0]; const uint32_t last = (uint32_t) (t->bytes / IB - 1); std::vector<double> tf, te, te0; int unseen = 0;
        for (int r = 0; r < 60; r++) {
            const uint32_t seq = 0x5000 + r; set_rd(t->mem, t->off, seq, last);
            const double t0 = now_ms(); enq_rd(q, t->bytes, nullptr); clFlush(q);
            double f = -1; while (now_ms() - t0 < 20) { if (hflag[0] == seq) { f = now_ms() - t0; break; } }
            clFinish(q); const double e = now_ms() - t0;
            if (f < 0) unseen++; else if (r >= 10) { tf.push_back(f * 1e3); te.push_back(e * 1e3); }
        }
        for (int r = 0; r < 60; r++) { set_rd(t->mem, t->off, 0, ~0u); const double t0 = now_ms(); enq_rd(q, t->bytes, nullptr); clFinish(q); if (r >= 10) te0.push_back((now_ms() - t0) * 1e3); }
        printf("SHM hand-off GPU (4 MB read job): flag word seen by the host after %.0f us, driver call returns after %.0f us (host polling); %.0f us when the host only waits in the driver; flag never seen in %d of 60\n",
               med(tf), med(te), med(te0), unseen);
        volatile uint32_t * ylast = (volatile uint32_t *) t->y->data + (t->n - 1); std::vector<double> nf, ne, ne0; unseen = 0; int changed = 0;
        for (int r = 0; r < 60; r++) {
            set_x((float) (1 + (r & 1))); const uint32_t old = *ylast;
            std::atomic<int> ready(0); std::atomic<double> seen(-1.0), t0a(0.0);
            std::thread th([&] { ready = 1; while (t0a.load() == 0.0) { } const double t0 = t0a.load(); while (now_ms() - t0 < 20) { if (*ylast != old) { seen = now_ms() - t0; break; } } });
            while (!ready.load()) { }
            const double t0 = now_ms(); t0a = t0; npu(t); const double e = now_ms() - t0; th.join(); changed += *ylast != old;
            if (seen.load() < 0) unseen++; else if (r >= 10) { nf.push_back(seen.load() * 1e3); ne.push_back(e * 1e3); }
        }
        for (int r = 0; r < 60; r++) { set_x((float) (1 + (r & 1))); const double t0 = now_ms(); npu(t); if (r >= 10) ne0.push_back((now_ms() - t0) * 1e3); }
        set_x(1.0f);
        printf("SHM hand-off NPU (4 MB one-token matmul): last output word seen by the host after %.0f us, driver call returns after %.0f us (host polling); %.0f us when the host only waits in the driver; never seen in %d of 60 (after the call the host sees a new value in %d of 60)\n",
               med(nf), med(ne), med(ne0), unseen, changed);
        std::vector<double> ga, na; gpu(t);  // strict alternation on one block: every job follows a job of the other engine
        for (int r = 0; r < 60; r++) { const double a0 = now_ms(); npu(t); const double b0 = now_ms(); gpu(t); if (r >= 10) { na.push_back((b0 - a0) * 1e3); ga.push_back((now_ms() - b0) * 1e3); } }
        printf("SHM alternating on one 4 MB block: NPU call after a GPU job %.0f us, GPU job after an NPU call %.0f us (back to back on one engine: NPU %.0f us, GPU %.0f us)\n", med(na), med(ga), med(ne0), med(te0));
    }
    return 0;
}

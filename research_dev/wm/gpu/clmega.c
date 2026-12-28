// clmega.c: smallest test of "the GPU takes a slice of the Waypoint feed-forward next to the NPU" (README: megakernel split).
// One burst on the GPU, queued without a gap:
//   A  cpin : the slice's weights (W1s [2048][HG] and W2s [HG][2048], fp16: 10.5 MB for HG = 1280) are copied from ordinary
//             memory into the GPU's on-chip memory. In the split this would run while the NPU does the attention.
//   F  spin : arithmetic only, for GAP_US: the on-chip memory is lost as soon as the GPU goes idle, and the feed-forward
//             input exists only after the NPU's output projection.
//   B  up, silu, down: h = x W1s (M x 2048 -> HG), silu, y = h W2s (-> 2048); the weights are read from the on-chip memory.
//   C  cpout: the on-chip memory copied back out (test only: is the content still what A wrote?).
// Modes: chip (as above) | plain (weights read from the ordinary buffer: no A, F, C) | image (weights as half4 images).
// usage: clmega one MODE GAP_US [REPS]                       per-kernel times, content check, error against the CPU in double
//        clmega loop SECONDS PERIOD_US MODE GAP_US STOPFILE  one burst per period next to an NPU run; summary at the end
// Self-check (one): a chip burst WITHOUT the copy after an idle pause must fail both checks.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define M  128
#define MP 132   // rows of the images: room for M rounded up to the tile (R = 1, 2, 3, 4, 6, 8, 12)
static int R = 12, CB = 2, S = 1;  // tile: R tokens x 4*CB outputs per work item; S input segments (env MEGA_R, MEGA_CB, MEGA_S)
#define NY ((M + R - 1) / R)
#define K  2048
#ifndef HG
#define HG 1280   // hidden units of the slice (a multiple of 8)
#endif

static const char * SRC =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;\n"
    "__kernel void cp(__global const uint * s, __global uint * d) { const uint g = get_global_id(0); vstore16(vload16(g, s), g, d); }\n"
    "__kernel void spin(__global uint * o, const int n) { uint v = get_global_id(0); for (int i = 0; i < n; i++) v = v * 1664525u + 1013904223u; o[get_global_id(0)] = v; }\n"
    // the matmul leaves S partial sums (one per input segment) stacked every mp rows: silu and sum add them up
    "__kernel void silu(__read_only image2d_t s, __write_only image2d_t d, const int S, const int mp) { const int2 p = (int2) (get_global_id(0), get_global_id(1));\n"
    "    float4 v = (float4) (0.0f); for (int i = 0; i < S; i++) v += read_imagef(s, smp, (int2) (p.x, p.y + i * mp)); write_imagef(d, p, v / (1.0f + exp(-v))); }\n"
    "__kernel void sum(__read_only image2d_t s, __write_only image2d_t d, const int S, const int mp) { const int2 p = (int2) (get_global_id(0), get_global_id(1));\n"
    "    float4 v = (float4) (0.0f); for (int i = 0; i < S; i++) v += read_imagef(s, smp, (int2) (p.x, p.y + i * mp)); write_imagef(d, p, v); }\n"
    ;
// the tile kernel of clmm.c (the unroll lines matter: without them the sums leave the registers and it is 400x slower);
// %s: name, weight argument, weight load: an image (texel (nq, k) = W[k][4nq..]) or a buffer of halfs
static const char * MM =
    "__kernel void %s(__read_only image2d_t act, %s, __write_only image2d_t dst, const int kq_n, const int nx, const int ny, const int woff4, const int n4, const int kseg, const int mp) {\n"
    "    if (get_global_id(0) >= nx || get_global_id(1) >= ny) return;\n"
    "    const int xo = get_global_id(0) * CB, m0 = get_global_id(1) * R, sg = get_global_id(2), k1 = min(kq_n, (sg + 1) * kseg);\n"
    "    half4 acc[R][CB];\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) acc[r][j] = (half4) (0.0h);\n"
    "    for (int kq = sg * kseg; kq < k1; kq++) {\n"
    "        half4 a[R];\n"
    "#pragma unroll\n"
    "        for (int r = 0; r < R; r++) a[r] = read_imageh(act, smp, (int2) (kq, m0 + r));\n"
    "#pragma unroll\n"
    "        for (int kk = 0; kk < 4; kk++) {\n"
    "            half4 w[CB];\n"
    "#pragma unroll\n"
    "            for (int j = 0; j < CB; j++) w[j] = %s;\n"
    "#pragma unroll\n"
    "            for (int r = 0; r < R; r++) {\n"
    "                const half s = kk == 0 ? a[r].x : kk == 1 ? a[r].y : kk == 2 ? a[r].z : a[r].w;\n"
    "#pragma unroll\n"
    "                for (int j = 0; j < CB; j++) acc[r][j] += s * w[j];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) write_imageh(dst, (int2) (xo + j, sg * mp + m0 + r), acc[r][j]);\n"
    "}\n";

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static cl_half f2hr(float f) {  // round to nearest, normal range
    if (fabsf(f) < 6.2e-5f) return 0;
    int e; const float m = frexpf(fabsf(f), &e); int q = (int) lrintf(m * 2048);
    if (q == 2048) { q = 1024; e++; }
    return (cl_half) ((f < 0 ? 0x8000 : 0) | ((e - 1 + 15) << 10) | (q & 0x3ff));
}
static float h2f(cl_half h) {
    const int e = (h >> 10) & 31, m = h & 0x3ff; const float s = (h & 0x8000) ? -1.0f : 1.0f;
    return e == 0 ? s * ldexpf((float) m, -24) : s * ldexpf((float) (m | 0x400), e - 25);
}
static int cmpd(const void * a, const void * b) { const double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }
static double med(double * v, int n) { if (n < 1) return 0; qsort(v, n, sizeof(double), cmpd); return v[n / 2]; }

#define WHALFS ((size_t) 2 * K * HG)   // W1s then W2s
static cl_context ctx; static cl_command_queue q; static cl_device_id dev;
static cl_kernel k_cp, k_cpo, k_spin, k_silu, k_sum, k_up, k_dn, k_upi, k_dni;
static cl_mem b_w, b_chip, b_out, b_spin, i_x, i_h, i_h2, i_yp, i_y, i_w1, i_w2;
static cl_half * hW, * hX, * hOut; static double * ref;

static cl_mem img(size_t w, size_t h, void * host, cl_int * err) {
    cl_image_format fmt = { CL_RGBA, CL_HALF_FLOAT }; cl_image_desc d; memset(&d, 0, sizeof(d));
    d.image_type = CL_MEM_OBJECT_IMAGE2D; d.image_width = w; d.image_height = h;
    return clCreateImage(ctx, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0), &fmt, &d, host, err);
}
static void mm_args(cl_kernel k, cl_mem act, cl_mem w, cl_mem dst, int kq_n, int n, int woff4) {
    const int nx = n / 4 / CB, ny = NY, n4 = n / 4;
    clSetKernelArg(k, 0, sizeof(act), &act); clSetKernelArg(k, 1, sizeof(w), &w); clSetKernelArg(k, 2, sizeof(dst), &dst);
    clSetKernelArg(k, 3, sizeof(kq_n), &kq_n); clSetKernelArg(k, 4, sizeof(nx), &nx); clSetKernelArg(k, 5, sizeof(ny), &ny);
    const int kseg = (kq_n + S - 1) / S, mp = MP;
    clSetKernelArg(k, 6, sizeof(woff4), &woff4); clSetKernelArg(k, 7, sizeof(n4), &n4); clSetKernelArg(k, 8, sizeof(kseg), &kseg); clSetKernelArg(k, 9, sizeof(mp), &mp);
}
static int enq3(cl_kernel k, size_t nx, size_t ny, size_t nz, cl_event * ev) {
    size_t lws[3] = { 16, 8, 1 }, gws[3] = { (nx + 15) / 16 * 16, (ny + 7) / 8 * 8, nz };
    return clEnqueueNDRangeKernel(q, k, 3, NULL, gws, lws, 0, NULL, ev) == CL_SUCCESS ? 0 : -1;
}
static int enq1(cl_kernel k, size_t n, cl_event * ev) { return clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 0, NULL, ev) == CL_SUCCESS ? 0 : -1; }

// mode: 0 chip, 1 plain, 2 image. ev[] = cpin, spin, up, silu, down, sum, cpout (NULL where not queued). copy = 0: chip without A.
enum { E_CP, E_SPIN, E_UP, E_SILU, E_DN, E_SUM, E_CPO, E_N };
static int burst(int mode, int spin_n, int copy, int check, cl_event * ev) {
    int bad = 0;
    memset(ev, 0, sizeof(cl_event) * E_N);
    if (mode == 0 && copy) bad |= enq1(k_cp, WHALFS * 2 / 64, &ev[E_CP]);
    if (mode == 0 && spin_n > 0) { clSetKernelArg(k_spin, 1, sizeof(spin_n), &spin_n); bad |= enq1(k_spin, 16384, &ev[E_SPIN]); }
    bad |= enq3(mode == 2 ? k_upi : k_up, HG / 4 / CB, NY, S, &ev[E_UP]);
    bad |= enq3(k_silu, HG / 4, MP, 1, &ev[E_SILU]);
    bad |= enq3(mode == 2 ? k_dni : k_dn, K / 4 / CB, NY, S, &ev[E_DN]);
    bad |= enq3(k_sum, K / 4, MP, 1, &ev[E_SUM]);
    if (mode == 0 && check) bad |= enq1(k_cpo, WHALFS * 2 / 64, &ev[E_CPO]);
    clFlush(q);
    return bad;
}
static double ev_ms(cl_event e, cl_profiling_info a, cl_event f, cl_profiling_info b) {  // time a of e minus time b of f
    cl_ulong x = 0, y = 0;
    if (!e || !f) return 0;
    clGetEventProfilingInfo(e, a, sizeof(x), &x, NULL); clGetEventProfilingInfo(f, b, sizeof(y), &y, NULL);
    return ((double) x - (double) y) / 1e6;
}
static void release(cl_event * ev) { for (int i = 0; i < E_N; i++) if (ev[i]) clReleaseEvent(ev[i]); }
static long content_wrong(void) {  // words of the on-chip copy-out that are not the weights
    clEnqueueReadBuffer(q, b_out, CL_TRUE, 0, WHALFS * 2, hOut, 0, NULL, NULL);
    long w = 0; const cl_uint * a = (const cl_uint *) hOut, * b = (const cl_uint *) hW;
    for (size_t i = 0; i < WHALFS / 2; i++) w += a[i] != b[i];
    return w;
}
static double y_error(void) {  // relative L2 error of y against the CPU reference
    static cl_half y[MP * K];
    const size_t org[3] = { 0, 0, 0 }, reg[3] = { K / 4, MP, 1 };
    if (clEnqueueReadImage(q, i_y, CL_TRUE, org, reg, 0, 0, y, 0, NULL, NULL) != CL_SUCCESS) return -1;
    double num = 0, den = 0;
    for (int i = 0; i < M * K; i++) { const double d = h2f(y[i]) - ref[i]; num += d * d; den += ref[i] * ref[i]; }
    return sqrt(num / den);
}
static int setup(int mode, int need_ref) {
    cl_platform_id pf; cl_int err;
    if (clGetPlatformIDs(1, &pf, NULL) != CL_SUCCESS || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != CL_SUCCESS) { printf("no GPU device\n"); return 1; }
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    if (err != CL_SUCCESS) { printf("queue failed %d\n", err); return 1; }
    char opt[64]; snprintf(opt, sizeof(opt), "-DR=%d -DCB=%d", R, CB);
    static char src[16384]; int o = snprintf(src, sizeof(src), "%s", SRC);
    o += snprintf(src + o, sizeof(src) - o, MM, "mmb", "__global const half * wb", "vload4((size_t) woff4 + (size_t) (kq * 4 + kk) * n4 + xo + j, wb)");
    snprintf(src + o, sizeof(src) - o, MM, "mmi", "__read_only image2d_t wi", "read_imageh(wi, smp, (int2) (xo + j, kq * 4 + kk))");
    const char * sp = src;
    cl_program p = clCreateProgramWithSource(ctx, 1, &sp, NULL, &err);
    if (clBuildProgram(p, 1, &dev, opt, NULL, NULL) != CL_SUCCESS) {
        static char log[4096]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        printf("build failed: %.1500s\n", log); return 2;
    }
    k_cp = clCreateKernel(p, "cp", &err); k_cpo = clCreateKernel(p, "cp", &err); k_spin = clCreateKernel(p, "spin", &err); k_silu = clCreateKernel(p, "silu", &err); k_sum = clCreateKernel(p, "sum", &err);
    k_up = clCreateKernel(p, "mmb", &err); k_dn = clCreateKernel(p, "mmb", &err); k_upi = clCreateKernel(p, "mmi", &err); k_dni = clCreateKernel(p, "mmi", &err);
    if (err != CL_SUCCESS) { printf("kernel failed %d\n", err); return 2; }
    hW = malloc(WHALFS * 2); hX = calloc((size_t) MP * K, 2); hOut = malloc(WHALFS * 2);
    srand(7);
    for (size_t i = 0; i < (size_t) K * HG; i++) hW[i] = f2hr(((float) (rand() / (double) RAND_MAX) * 2 - 1) / sqrtf((float) K));              // W1s[k][j]
    for (size_t i = 0; i < (size_t) K * HG; i++) hW[(size_t) K * HG + i] = f2hr(((float) (rand() / (double) RAND_MAX) * 2 - 1) / sqrtf((float) HG));  // W2s[j][n]
    for (size_t i = 0; i < (size_t) M * K; i++) hX[i] = f2hr((float) (rand() / (double) RAND_MAX) * 2 - 1);
    if (need_ref) {
        ref = malloc(sizeof(double) * M * K);
        double * h = malloc(sizeof(double) * HG), * wf = malloc(sizeof(double) * WHALFS);
        for (size_t i = 0; i < WHALFS; i++) wf[i] = h2f(hW[i]);
        for (int m = 0; m < M; m++) {
            for (int j = 0; j < HG; j++) h[j] = 0;
            for (int k = 0; k < K; k++) { const double x = h2f(hX[(size_t) m * K + k]); const double * w = wf + (size_t) k * HG; for (int j = 0; j < HG; j++) h[j] += x * w[j]; }
            double * y = ref + (size_t) m * K; for (int n = 0; n < K; n++) y[n] = 0;
            for (int j = 0; j < HG; j++) { const double a = h[j] / (1.0 + exp(-h[j])); const double * w = wf + (size_t) K * HG + (size_t) j * K; for (int n = 0; n < K; n++) y[n] += a * w[n]; }
        }
        free(h); free(wf);
    }
    cl_mem_properties props[] = { 0x41A2, 1, 0x41A3, 0, 0 };  // cl_qcom_onchip_global_memory, as clchip2.c
    b_chip = clCreateBufferWithProperties(ctx, props, CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS, WHALFS * 2, NULL, &err);
    if (err != CL_SUCCESS) { printf("on-chip buffer failed %d\n", err); return 1; }
    b_w = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, WHALFS * 2, hW, &err);
    b_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, WHALFS * 2, NULL, &err);
    b_spin = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 16384 * 4, NULL, &err);
    i_x = img(K / 4, MP, hX, &err); i_h = img(HG / 4, (size_t) MP * S, NULL, &err); i_h2 = img(HG / 4, MP, NULL, &err); i_yp = img(K / 4, (size_t) MP * S, NULL, &err); i_y = img(K / 4, MP, NULL, &err);
    i_w1 = img(HG / 4, K, hW, &err); i_w2 = img(K / 4, HG, hW + (size_t) K * HG, &err);
    if (err != CL_SUCCESS) { printf("buffer or image failed %d\n", err); return 1; }
    cl_mem wsrc = mode == 0 ? b_chip : b_w;
    clSetKernelArg(k_cp, 0, sizeof(b_w), &b_w); clSetKernelArg(k_cp, 1, sizeof(b_chip), &b_chip);
    clSetKernelArg(k_cpo, 0, sizeof(b_chip), &b_chip); clSetKernelArg(k_cpo, 1, sizeof(b_out), &b_out);
    clSetKernelArg(k_spin, 0, sizeof(b_spin), &b_spin);
    const int mp = MP;
    clSetKernelArg(k_silu, 0, sizeof(i_h), &i_h); clSetKernelArg(k_silu, 1, sizeof(i_h2), &i_h2); clSetKernelArg(k_silu, 2, sizeof(S), &S); clSetKernelArg(k_silu, 3, sizeof(mp), &mp);
    clSetKernelArg(k_sum, 0, sizeof(i_yp), &i_yp); clSetKernelArg(k_sum, 1, sizeof(i_y), &i_y); clSetKernelArg(k_sum, 2, sizeof(S), &S); clSetKernelArg(k_sum, 3, sizeof(mp), &mp);
    mm_args(k_up, i_x, wsrc, i_h, K / 4, HG, 0); mm_args(k_dn, i_h2, wsrc, i_yp, HG / 4, K, (int) ((size_t) K * HG / 4));
    mm_args(k_upi, i_x, i_w1, i_h, K / 4, HG, 0); mm_args(k_dni, i_h2, i_w2, i_yp, HG / 4, K, 0);
    return 0;
}
// loop count of the spin kernel for GAP_US (two timed sizes, straight line; the largest timed job is a few ms)
static int spin_for(int gap_us) {
    if (gap_us <= 0) return 0;
    double t[2]; const int n[2] = { 500, 4000 };
    for (int i = 0; i < 2; i++) {
        double best = 1e9;
        for (int r = 0; r < 5; r++) {  // the kernel's own time: a host round trip alone is 0.2 ms
            cl_event e = 0; clSetKernelArg(k_spin, 1, sizeof(int), &n[i]); enq1(k_spin, 16384, &e); clFinish(q);
            const double d = ev_ms(e, CL_PROFILING_COMMAND_END, e, CL_PROFILING_COMMAND_START); clReleaseEvent(e); if (d < best) best = d;
        }
        t[i] = best;
    }
    const double per = (t[1] - t[0]) / (n[1] - n[0]);
    const int v = per > 0 ? (int) ((gap_us / 1e3 - t[0]) / per) + n[0] : 0;
    printf("MEGA spin: %d iterations = %.3f ms, %d = %.3f ms; %d us -> %d iterations\n", n[0], t[0], n[1], t[1], gap_us, v);
    return v < 1 ? 1 : v > 400000 ? 400000 : v;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 4) { printf("usage: clmega one MODE GAP_US [REPS] | clmega loop SECONDS PERIOD_US MODE GAP_US STOPFILE\n"); return 1; }
    const int loop = !strcmp(argv[1], "loop");
    const char * ms = argv[loop ? 4 : 2];
    const int mode = !strcmp(ms, "chip") ? 0 : !strcmp(ms, "plain") ? 1 : 2, gap = atoi(argv[loop ? 5 : 3]);
    if (getenv("MEGA_R")) R = atoi(getenv("MEGA_R"));
    if (getenv("MEGA_CB")) CB = atoi(getenv("MEGA_CB"));
    if (getenv("MEGA_S")) S = atoi(getenv("MEGA_S"));
    if (S < 1 || S > 16 || R < 1 || NY * R > MP || (CB != 1 && CB != 2 && CB != 4) || HG % (4 * CB)) { printf("bad tile %d x %d\n", R, 4 * CB); return 1; }
    if (setup(mode, 1)) return 1;
    cl_event ev[E_N];
    burst(mode, 0, 1, 0, ev); clFinish(q); release(ev);  // warm-up (kernel programs, first-touch)
    const int spin_n = mode == 0 ? spin_for(gap) : 0;
    static const char * en[E_N] = { "copy-in", "spin", "up", "silu", "down", "sum", "copy-out" };
    if (!loop) {
        const int reps = argc > 4 ? atoi(argv[4]) : 10;
        double wall[64], dur[E_N][64], lat[64]; int intact = 0, nr = 0; double err_max = 0, err_min = 1e9;
        for (int r = 0; r < reps && r < 64; r++) {
            usleep(20000);  // the GPU idles (and powers down) between bursts, as it would between layers of a slow model
            const double t0 = now();
            if (burst(mode, spin_n, 1, 1, ev)) { printf("enqueue failed\n"); return 2; }
            clFinish(q); wall[nr] = now() - t0;
            for (int i = 0; i < E_N; i++) dur[i][nr] = ev_ms(ev[i], CL_PROFILING_COMMAND_END, ev[i], CL_PROFILING_COMMAND_START);
            cl_event first = ev[E_CP] ? ev[E_CP] : ev[E_SPIN] ? ev[E_SPIN] : ev[E_UP];
            lat[nr] = ev_ms(ev[E_SUM], CL_PROFILING_COMMAND_END, first, CL_PROFILING_COMMAND_QUEUED);
            const long wrong = mode == 0 ? content_wrong() : 0; const double e = y_error();
            intact += wrong == 0; if (e > err_max) err_max = e; if (e < err_min) err_min = e;
            if (wrong) printf("MEGA rep %d: %ld of %zu on-chip words wrong, error of y %.2e\n", r, wrong, WHALFS / 2, e);
            release(ev); nr++;
        }
        printf("MEGA %s tile %dx%d seg %d gap %d us, %d bursts: queued -> sum finished %.3f ms (median), whole burst with copy-out %.3f ms wall\n", ms, R, 4 * CB, S, gap, nr, med(lat, nr), med(wall, nr));
        for (int i = 0; i < E_N; i++) { const double d = med(dur[i], nr); if (d > 0) printf("MEGA   %-8s %.3f ms\n", en[i], d); }
        printf("MEGA   up + down = %.2f TFLOP/s; weights %.1f MB, %d hidden units\n", 2.0 * 2 * NY * R * K * HG / ((med(dur[E_UP], nr) + med(dur[E_DN], nr)) * 1e9), WHALFS * 2 / 1e6, HG);
        if (mode == 0) printf("MEGA   on-chip content intact after the burst: %d of %d\n", intact, nr);
        printf("MEGA   error of y against the CPU in double: %.2e .. %.2e\n", err_min, err_max);
        if (mode == 0) {  // self-check: no copy after an idle pause -> the checks must fail
            usleep(20000); burst(0, 0, 0, 1, ev); clFinish(q);
            const long wrong = content_wrong(); const double e = y_error(); release(ev);
            printf("MEGA self-check (no copy-in after an idle pause): %ld words wrong, error of y %.2e: %s\n", wrong, e, wrong > 0 && e > 0.1 ? "detected, PASS" : "NOT detected, FAIL");
        }
        return 0;
    }
    const double secs = atof(argv[2]), period = atof(argv[3]) / 1e3; const char * stop = argc > 6 ? argv[6] : "";
    enum { CAP = 65536 }; static double lat[CAP], dur[E_N][CAP], span[CAP]; int n = 0, late = 0, checks = 0, intact = 0;
    printf("READY clmega loop %s gap %d us period %.3f ms\n", ms, gap, period);
    const double t_start = now(); double next = t_start;
    while (now() - t_start < secs * 1e3 && (n & 63 || access(stop, F_OK) != 0)) {
        while (now() < next) { }  // spin: a sleep would add wake-up time to the burst
        const int check = mode == 0 && (n % 64) == 63;
        const double t0 = now();
        if (burst(mode, spin_n, 1, check, ev)) { printf("enqueue failed\n"); return 2; }
        clWaitForEvents(1, &ev[E_SUM]);
        const double t1 = now();
        if (check) { clFinish(q); checks++; intact += content_wrong() == 0; }
        if (n < CAP) span[n] = ev_ms(ev[E_SUM], CL_PROFILING_COMMAND_END, ev[E_UP], CL_PROFILING_COMMAND_START);
        if (n < CAP) { lat[n] = t1 - t0; for (int i = 0; i < E_N; i++) dur[i][n] = ev_ms(ev[i], CL_PROFILING_COMMAND_END, ev[i], CL_PROFILING_COMMAND_START); }
        release(ev); n++;
        next += period; if (now() > next) { late++; next = now(); }
    }
    clFinish(q);
    const int m = n < CAP ? n : CAP; const double e = y_error(); const double total = now() - t_start;
    double l2[CAP]; memcpy(l2, lat, sizeof(double) * m); qsort(l2, m, sizeof(double), cmpd);
    printf("LOOP tile %dx%d seg %d, %d hidden units\n", R, 4 * CB, S, HG);
    printf("LOOP %s gap %d us period %.3f ms: %d bursts in %.1f s (%.3f ms each), %d started late\n", ms, gap, period, n, total / 1e3, total / n, late);
    printf("LOOP   enqueue -> sum finished (host clock): median %.3f ms, 90 %% %.3f ms, max %.3f ms\n", l2[m / 2], l2[m * 9 / 10], l2[m - 1]);
    for (int i = 0; i < E_CPO; i++) { const double d = med(dur[i], m); if (d > 0) printf("LOOP   %-8s %.3f ms\n", en[i], d); }
    qsort(span, m, sizeof(double), cmpd);  // what the NPU would wait for once its input is ready
    printf("LOOP   up starts -> sum finished (GPU clock): median %.3f ms, 90 %% %.3f, 99 %% %.3f, max %.3f\n", span[m / 2], span[m * 9 / 10], span[m * 99 / 100], span[m - 1]);
    if (mode == 0) printf("LOOP   on-chip content intact: %d of %d checked bursts\n", intact, checks);
    printf("LOOP   error of the last y against the CPU in double: %.2e\n", e);
    return 0;
}

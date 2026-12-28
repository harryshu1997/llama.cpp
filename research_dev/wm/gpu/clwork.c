// clwork.c: the GPU's share of a split by KIND OF WORK (README: work-type split). The NPU would only multiply and
// hand over fp16 products T [rows][d]; the GPU does what is not a matrix product for one row block:
//   Rout = Rin + T            (residual stream, f32, read and written)
//   A    = Rout / sqrt(mean(Rout^2) + eps)   as fp16: the input of the next product (RMS norm + conversion)
// One work item per row segment: pass 1 adds and writes Rout and sums the squares, pass 2 scales and writes A.
// Timing only for the layout: A is written row by row, not in the NPU's tile order (same bytes moved).
// usage: clwork one ROWS D [REPS]                  kernel time, host enqueue -> finish, bytes moved, check against the CPU
//        clwork loop SECONDS PERIOD_US ROWS STOPFILE   one row block per period next to an NPU run (D = 1536)
// Self-check: the result of the first rows must match the CPU (f32 sums in another order: 1e-5; A to fp16 rounding).
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char * SRC =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    // pass 1: a work item adds a run of CH float4 and leaves its sum of squares
    "__kernel void add(__global const half * t, __global const float * rin, __global float * rout, __global float * ss, const int d4, const int ch) {\n"
    "    const int row = get_global_id(1), c0 = get_global_id(0) * ch; const size_t o = (size_t) row * d4 + c0;\n"
    "    float4 s = (float4) (0.0f);\n"
    "    for (int i = 0; i < ch; i++) { const float4 y = vload4(o + i, rin) + vload_half4(o + i, t); vstore4(y, o + i, rout); s += y * y; }\n"
    "    ss[(size_t) row * (d4 / ch) + get_global_id(0)] = s.x + s.y + s.z + s.w;\n"
    "}\n"
    // pass 2: the row's scale from its segments' sums, then the scaled values as fp16
    "__kernel void norm(__global const float * rout, __global const float * ss, __global half * a, const int d4, const int ch, const float eps) {\n"
    "    const int row = get_global_id(1), c0 = get_global_id(0) * ch, ns = d4 / ch; const size_t o = (size_t) row * d4 + c0;\n"
    "    float s = 0.0f; for (int i = 0; i < ns; i++) s += ss[(size_t) row * ns + i];\n"
    "    const float sc = rsqrt(s / (float) (d4 * 4) + eps);\n"
    "    for (int i = 0; i < ch; i++) vstore_half4(vload4(o + i, rout) * sc, o + i, a);\n"
    "}\n";

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static cl_half f2hr(float f) {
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
static double ev_ms(cl_event e, cl_profiling_info a, cl_event f, cl_profiling_info b) {
    cl_ulong x = 0, y = 0; clGetEventProfilingInfo(e, a, sizeof(x), &x, NULL); clGetEventProfilingInfo(f, b, sizeof(y), &y, NULL); return ((double) x - (double) y) / 1e6;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 4) { printf("usage: clwork one ROWS D [REPS] | clwork loop SECONDS PERIOD_US ROWS STOPFILE\n"); return 1; }
    const int loop = !strcmp(argv[1], "loop");
    const int rows = atoi(argv[loop ? 4 : 2]), D = loop ? 1536 : atoi(argv[3]), d4 = D / 4;
    const int ch = getenv("WORK_CH") ? atoi(getenv("WORK_CH")) : 16;  // float4 per work item
    if (rows < 1 || D % 4 || d4 % ch) { printf("bad arguments\n"); return 1; }
    cl_platform_id pf; cl_device_id dev; cl_int err;
    if (clGetPlatformIDs(1, &pf, NULL) != CL_SUCCESS || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != CL_SUCCESS) { printf("no GPU device\n"); return 1; }
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    cl_program p = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err);
    if (clBuildProgram(p, 1, &dev, "", NULL, NULL) != CL_SUCCESS) {
        static char log[4096]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL); printf("build failed: %.1500s\n", log); return 2;
    }
    cl_kernel k_add = clCreateKernel(p, "add", &err), k_norm = clCreateKernel(p, "norm", &err);
    const size_t n = (size_t) rows * D;
    cl_half * hT = malloc(n * 2), * hA = malloc(n * 2); float * fR = malloc(n * 4), * fO = malloc(n * 4);
    srand(11);
    for (size_t i = 0; i < n; i++) { hT[i] = f2hr((float) (rand() / (double) RAND_MAX * 2 - 1)); fR[i] = (float) (rand() / (double) RAND_MAX * 4 - 2); }
    cl_mem b_t = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * 2, hT, &err), b_r = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * 4, fR, &err);
    cl_mem b_o = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n * 4, NULL, &err), b_a = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n * 2, NULL, &err);
    cl_mem b_s = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t) rows * (d4 / ch) * 4, NULL, &err);
    if (err != CL_SUCCESS) { printf("buffer failed %d\n", err); return 2; }
    const float eps = 1e-6f;
    clSetKernelArg(k_add, 0, sizeof(b_t), &b_t); clSetKernelArg(k_add, 1, sizeof(b_r), &b_r); clSetKernelArg(k_add, 2, sizeof(b_o), &b_o); clSetKernelArg(k_add, 3, sizeof(b_s), &b_s);
    clSetKernelArg(k_add, 4, sizeof(d4), &d4); clSetKernelArg(k_add, 5, sizeof(ch), &ch);
    clSetKernelArg(k_norm, 0, sizeof(b_o), &b_o); clSetKernelArg(k_norm, 1, sizeof(b_s), &b_s); clSetKernelArg(k_norm, 2, sizeof(b_a), &b_a);
    clSetKernelArg(k_norm, 3, sizeof(d4), &d4); clSetKernelArg(k_norm, 4, sizeof(ch), &ch); clSetKernelArg(k_norm, 5, sizeof(eps), &eps);
    const size_t gws[2] = { (size_t) d4 / ch, (size_t) rows };
#define BURST(e) (clEnqueueNDRangeKernel(q, k_add, 2, NULL, gws, NULL, 0, NULL, &(e)[0]) != CL_SUCCESS || clEnqueueNDRangeKernel(q, k_norm, 2, NULL, gws, NULL, 0, NULL, &(e)[1]) != CL_SUCCESS)
    cl_event e[2];
    if (BURST(e)) { printf("enqueue failed\n"); return 2; }
    clFinish(q); clReleaseEvent(e[0]); clReleaseEvent(e[1]);
    // check the first rows against the CPU
    const int cr = rows < 8 ? rows : 8; double worst_o = 0, worst_a = 0;
    clEnqueueReadBuffer(q, b_o, CL_TRUE, 0, (size_t) cr * D * 4, fO, 0, NULL, NULL); clEnqueueReadBuffer(q, b_a, CL_TRUE, 0, (size_t) cr * D * 2, hA, 0, NULL, NULL);
    for (int r = 0; r < cr; r++) {
        double ss = 0;
        for (int c = 0; c < D; c++) { const double y = (double) fR[(size_t) r * D + c] + h2f(hT[(size_t) r * D + c]); ss += y * y; const double d = fabs(fO[(size_t) r * D + c] - y); if (d > worst_o) worst_o = d; }
        const double sc = 1.0 / sqrt(ss / D + 1e-6);
        for (int c = 0; c < D; c++) { const double y = ((double) fR[(size_t) r * D + c] + h2f(hT[(size_t) r * D + c])) * sc; const double d = fabs(h2f(hA[(size_t) r * D + c]) - y) / (fabs(y) + 1e-3); if (d > worst_a) worst_a = d; }
    }
    const int ok = worst_o < 1e-5 && worst_a < 2e-3;
    const double mb = n * (2.0 + 4 + 4 + 4 + 2) / 1e6;  // T, Rin read; Rout written and read again; A written
    if (!loop) {
        const int reps = argc > 4 ? atoi(argv[4]) : 10; double tk[64], th[64], ta[64]; int nr = 0;
        for (int r = 0; r < reps && r < 64; r++) {
            usleep(5000); const double t0 = now();
            if (BURST(e)) return 2;
            clFinish(q); th[nr] = now() - t0;
            tk[nr] = ev_ms(e[1], CL_PROFILING_COMMAND_END, e[0], CL_PROFILING_COMMAND_START); ta[nr] = ev_ms(e[0], CL_PROFILING_COMMAND_END, e[0], CL_PROFILING_COMMAND_START);
            clReleaseEvent(e[0]); clReleaseEvent(e[1]); nr++;
        }
        qsort(tk, nr, sizeof(double), cmpd); qsort(th, nr, sizeof(double), cmpd); qsort(ta, nr, sizeof(double), cmpd);
        printf("WORK rows %d d %d, %d float4 per item: both kernels best %.3f ms median %.3f (add alone %.3f) = %.1f GB/s; host enqueue -> finish best %.3f median %.3f; %.1f MB moved\n", rows, D, ch,
               tk[0], tk[nr / 2], ta[nr / 2], mb / tk[nr / 2], th[0], th[nr / 2], mb);
        printf("WORK check against the CPU (first %d rows): residual max abs %.1e, normalized max rel %.1e: %s\n", cr, worst_o, worst_a, ok ? "PASS" : "FAIL");
        return !ok;
    }
    const double secs = atof(argv[2]), period = atof(argv[3]) / 1e3; const char * stop = argc > 5 ? argv[5] : "";
    enum { CAP = 65536 }; static double span[CAP], host[CAP]; int cnt = 0, late = 0;
    printf("READY clwork loop rows %d period %.3f ms check %s\n", rows, period, ok ? "PASS" : "FAIL");
    const double t_start = now(); double next = t_start;
    while (now() - t_start < secs * 1e3 && (cnt & 63 || access(stop, F_OK) != 0)) {
        while (now() < next) { }
        const double t0 = now();
        if (BURST(e)) return 2;
        clWaitForEvents(1, &e[1]);
        if (cnt < CAP) { host[cnt] = now() - t0; span[cnt] = ev_ms(e[1], CL_PROFILING_COMMAND_END, e[0], CL_PROFILING_COMMAND_START); }
        clReleaseEvent(e[0]); clReleaseEvent(e[1]); cnt++;
        next += period; if (now() > next) { late++; next = now(); }
    }
    const int m = cnt < CAP ? cnt : CAP; qsort(span, m, sizeof(double), cmpd); qsort(host, m, sizeof(double), cmpd);
    printf("LOOP work rows %d period %.3f ms: %d bursts in %.1f s, %d started late; %.1f MB per burst\n", rows, period, cnt, (now() - t_start) / 1e3, late, mb);
    printf("LOOP   both kernels (GPU clock): median %.3f ms, 90 %% %.3f, 99 %% %.3f; host enqueue -> finish: median %.3f, 90 %% %.3f, 99 %% %.3f\n", span[m / 2], span[m * 9 / 10], span[m * 99 / 100],
           host[m / 2], host[m * 9 / 10], host[m * 99 / 100]);
    return 0;
}

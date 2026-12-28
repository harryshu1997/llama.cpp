// clshape.c: the stand-alone fp16 tile matmul of clmm.c (C[M][N] = A[M][K] W[K][N], operands as half4 image texels,
// R tokens x 4*CB outputs of running sums per work item) as a function of the ROW COUNT, with parts taken out.
// Questions: where does the kernel lose against the arithmetic peak, and what are the 2 ms a few rows cost.
// usage: clshape K N "M1,M2,..." [R CB S LX LY]
//   S      = the input direction in S segments, one work item each (third NDRange dimension), added up by a second
//            kernel: a work item is a serial loop over K, so few rows leave the GPU unfilled and wait for that loop
//   env GAP_US: idle microseconds before every timed run (default 0: back to back)
//   env ABL: bits, the result is WRONG on purpose (timing only): 1 no weight loads (a constant), 2 no activation
//            loads, 4 no output writes (one texel per work item), 8 sums in fp32
// Per row count: best and median of 7 of the kernels' own time (events) and of the host's enqueue -> finish.
// Self-check (ABL 0): exact integers match the CPU bit for bit; then the error of random data against double.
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
    "__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;\n"
    "#ifdef F32\n#define ACC float4\n#define CV(x) convert_float4(x)\n#define WR write_imagef\n#else\n#define ACC half4\n#define CV(x) (x)\n#define WR write_imageh\n#endif\n"
    "__kernel void sum(__read_only image2d_t s, __write_only image2d_t d, const int S, const int mp) { const int2 p = (int2) (get_global_id(0), get_global_id(1));\n"
    "    float4 v = (float4) (0.0f); for (int i = 0; i < S; i++) v += read_imagef(s, smp, (int2) (p.x, p.y + i * mp)); write_imagef(d, p, v); }\n"
    "__kernel void mm(__read_only image2d_t act, __read_only image2d_t wgt, __write_only image2d_t dst, const int kq_n, const int nx, const int ny,\n"
    "                 const int kseg, const int mp, const float cv) {\n"
    "    if (get_global_id(0) >= nx || get_global_id(1) >= ny) return;\n"
    "    const int xo = get_global_id(0) * CB, m0 = get_global_id(1) * R, sg = get_global_id(2), k1 = min(kq_n, (sg + 1) * kseg);\n"
    "    ACC acc[R][CB];\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) acc[r][j] = (ACC) (0);\n"
    "    for (int kq = sg * kseg; kq < k1; kq++) {\n"
    "        half4 a[R];\n"
    "#pragma unroll\n"
    "#ifdef NOA\n"
    "        for (int r = 0; r < R; r++) a[r] = (half4) ((half) (cv * (float) (r + 1 + (kq & 1))));\n"
    "#else\n"
    "        for (int r = 0; r < R; r++) a[r] = read_imageh(act, smp, (int2) (kq, m0 + r));\n"
    "#endif\n"
    "#pragma unroll\n"
    "        for (int kk = 0; kk < 4; kk++) {\n"
    "            half4 w[CB];\n"
    "#pragma unroll\n"
    "#ifdef NOW\n"
    "            for (int j = 0; j < CB; j++) w[j] = (half4) ((half) (cv * (float) (j + kk + 1 + (kq & 1))));\n"
    "#else\n"
    "            for (int j = 0; j < CB; j++) w[j] = read_imageh(wgt, smp, (int2) (xo + j, kq * 4 + kk));\n"
    "#endif\n"
    "#pragma unroll\n"
    "            for (int r = 0; r < R; r++) {\n"
    "                const half s = kk == 0 ? a[r].x : kk == 1 ? a[r].y : kk == 2 ? a[r].z : a[r].w;\n"
    "#pragma unroll\n"
    "                for (int j = 0; j < CB; j++) acc[r][j] += CV(s * w[j]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#ifdef NOWR\n"
    "    ACC t = (ACC) (0); for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) t += acc[r][j];\n"
    "    WR(dst, (int2) (xo, sg * mp + m0), t);\n"
    "#else\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) WR(dst, (int2) (xo + j, sg * mp + m0 + r), acc[r][j]);\n"
    "#endif\n"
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
static double ev_ms(cl_event e) { cl_ulong a = 0, b = 0; clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof(a), &a, NULL); clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof(b), &b, NULL); return ((double) b - (double) a) / 1e6; }

static cl_context ctx; static cl_command_queue q;
static cl_mem img(size_t w, size_t h, void * host, cl_int * err) {
    cl_image_format fmt = { CL_RGBA, CL_HALF_FLOAT }; cl_image_desc d; memset(&d, 0, sizeof(d));
    d.image_type = CL_MEM_OBJECT_IMAGE2D; d.image_width = w; d.image_height = h;
    return clCreateImage(ctx, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0), &fmt, &d, host, err);
}
int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 4) { printf("usage: clshape K N \"M1,M2,...\" [R CB S LX LY]\n"); return 1; }
    const int K = atoi(argv[1]), N = atoi(argv[2]), R = argc > 4 ? atoi(argv[4]) : 12, CB = argc > 5 ? atoi(argv[5]) : 2, S = argc > 6 ? atoi(argv[6]) : 1;
    size_t lws[3] = { argc > 7 ? (size_t) atoi(argv[7]) : 16, argc > 8 ? (size_t) atoi(argv[8]) : 8, 1 };
    const int abl = getenv("ABL") ? atoi(getenv("ABL")) : 0;
    const int gap_us = getenv("GAP_US") ? atoi(getenv("GAP_US")) : 0;  // idle time before every run: the GPU clock drops when it idles
    int ml[128], nm = 0, mmax = 0;
    { char * c = strdup(argv[3]); for (char * t = strtok(c, ","); t && nm < 128; t = strtok(NULL, ",")) { ml[nm] = atoi(t); if (ml[nm] > mmax) mmax = ml[nm]; nm++; } }
    const int MP = (mmax + R - 1) / R * R;
    if (K % 4 || N % (4 * CB) || R < 1 || S < 1 || S > 32 || mmax < 1 || (long) MP * S > 16384) { printf("bad arguments (rows x segments must stay under 16384)\n"); return 1; }
    cl_platform_id pf; cl_device_id dev; cl_int err;
    if (clGetPlatformIDs(1, &pf, NULL) != CL_SUCCESS || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != CL_SUCCESS) { printf("no GPU device\n"); return 1; }
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    char opt[128]; snprintf(opt, sizeof(opt), "-DR=%d -DCB=%d%s%s%s%s", R, CB, abl & 1 ? " -DNOW" : "", abl & 2 ? " -DNOA" : "", abl & 4 ? " -DNOWR" : "", abl & 8 ? " -DF32" : "");
    cl_program p = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err);
    if (clBuildProgram(p, 1, &dev, opt, NULL, NULL) != CL_SUCCESS) {
        static char log[4096]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL); printf("build failed: %.1500s\n", log); return 2;
    }
    cl_kernel k_mm = clCreateKernel(p, "mm", &err), k_sum = clCreateKernel(p, "sum", &err);
    cl_half * hA = calloc((size_t) MP * K, 2), * hW = malloc((size_t) K * N * 2), * hC = malloc((size_t) MP * N * 2);
    const int kq_n = K / 4, kseg = (kq_n + S - 1) / S, nx = N / 4 / CB; const float cv = 0.001f;
#define FILL(INTS) do { for (size_t i = 0; i < (size_t) mmax * K; i++) hA[i] = f2hr((INTS) ? (float) (rand() % 3 - 1) : (float) (rand() / (double) RAND_MAX * 2 - 1)); \
        for (size_t i = 0; i < (size_t) K * N; i++) hW[i] = f2hr((INTS) ? (float) (rand() % 3 - 1) : (float) ((rand() / (double) RAND_MAX * 2 - 1) / sqrt((double) K))); } while (0)
    srand(5);
    double t_best[128], t_med[128], h_best[128], h_med[128]; double rel = -1; long bad = -1;
    for (int pass = (abl ? 1 : 0); pass < 2; pass++) {  // pass 0: exact integers (self-check, smallest row count only); pass 1: random data, timed
        FILL(pass == 0);
        cl_mem i_a = img((size_t) K / 4, (size_t) MP, hA, &err), i_w = img((size_t) N / 4, (size_t) K, hW, &err);
        cl_mem i_p = img((size_t) N / 4, (size_t) MP * S, NULL, &err), i_c = S > 1 ? img((size_t) N / 4, (size_t) MP, NULL, &err) : i_p;
        if (err != CL_SUCCESS) { printf("image failed %d\n", err); return 2; }
        const int mp = MP;
        clSetKernelArg(k_mm, 0, sizeof(i_a), &i_a); clSetKernelArg(k_mm, 1, sizeof(i_w), &i_w); clSetKernelArg(k_mm, 2, sizeof(i_p), &i_p);
        clSetKernelArg(k_mm, 3, sizeof(kq_n), &kq_n); clSetKernelArg(k_mm, 4, sizeof(nx), &nx); clSetKernelArg(k_mm, 6, sizeof(kseg), &kseg);
        clSetKernelArg(k_mm, 7, sizeof(mp), &mp); clSetKernelArg(k_mm, 8, sizeof(cv), &cv);
        clSetKernelArg(k_sum, 0, sizeof(i_p), &i_p); clSetKernelArg(k_sum, 1, sizeof(i_c), &i_c); clSetKernelArg(k_sum, 2, sizeof(S), &S); clSetKernelArg(k_sum, 3, sizeof(mp), &mp);
        for (int mi = 0; mi < (pass ? nm : 1); mi++) {
            const int M = pass ? ml[mi] : (mmax < 4 * R ? mmax : 4 * R), ny = (M + R - 1) / R;
            clSetKernelArg(k_mm, 5, sizeof(ny), &ny);
            size_t gws[3] = { ((size_t) nx + lws[0] - 1) / lws[0] * lws[0], ((size_t) ny + lws[1] - 1) / lws[1] * lws[1], (size_t) S };
            size_t g2[2] = { (size_t) N / 4, (size_t) ny * R };
            double tk[7], th[7];
            for (int r = 0; r < (pass ? 8 : 1); r++) {  // the first is a warm-up
                cl_event e1 = 0, e2 = 0; if (gap_us) usleep((useconds_t) gap_us);
                const double t0 = now();
                if (clEnqueueNDRangeKernel(q, k_mm, 3, NULL, gws, lws, 0, NULL, &e1) != CL_SUCCESS) { printf("enqueue failed\n"); return 2; }
                if (S > 1) clEnqueueNDRangeKernel(q, k_sum, 2, NULL, g2, NULL, 0, NULL, &e2);
                clFinish(q);
                if (r > 0 || !pass) { th[r ? r - 1 : 0] = now() - t0; tk[r ? r - 1 : 0] = ev_ms(e1) + (e2 ? ev_ms(e2) : 0); }
                clReleaseEvent(e1); if (e2) clReleaseEvent(e2);
            }
            if (pass) { qsort(tk, 7, sizeof(double), cmpd); qsort(th, 7, sizeof(double), cmpd); t_best[mi] = tk[0]; t_med[mi] = tk[3]; h_best[mi] = th[0]; h_med[mi] = th[3]; }
            if (!abl && (pass == 0 || mi == 0)) {  // check 2 * R rows against the CPU
                const int rows = M < 2 * R ? M : 2 * R; const size_t org[3] = { 0, 0, 0 }, reg[3] = { (size_t) N / 4, (size_t) rows, 1 };
                clEnqueueReadImage(q, i_c, CL_TRUE, org, reg, 0, 0, hC, 0, NULL, NULL);
                double num = 0, den = 0; long b = 0;
                for (int m = 0; m < rows; m++) for (int nn = 0; nn < N; nn += 7) {
                    double v = 0; for (int k = 0; k < K; k++) v += (double) h2f(hA[(size_t) m * K + k]) * h2f(hW[(size_t) k * N + nn]);
                    const double d = h2f(hC[(size_t) m * N + nn]) - v; num += d * d; den += v * v; b += d != 0 && fabs(v) <= 2048;
                }
                if (pass == 0) bad = b; else rel = sqrt(num / (den > 0 ? den : 1));
            }
        }
        clReleaseMemObject(i_a); clReleaseMemObject(i_w); clReleaseMemObject(i_p); if (S > 1) clReleaseMemObject(i_c);
    }
    printf("SHAPE K %d N %d tile %dx%d segments %d work-group %zux%zu ablation %d gap %d us", K, N, R, 4 * CB, S, lws[0], lws[1], abl, gap_us);
    if (!abl) printf("; self-check (exact integers) %ld wrong: %s; error against double %.2e", bad, bad == 0 ? "PASS" : "FAIL", rel);
    printf("\nSHAPE   rows | kernel best ms | median | TFLOP/s (best) | host enqueue->finish best | median\n");
    for (int mi = 0; mi < nm; mi++) {
        const double fl = 2.0 * ((ml[mi] + R - 1) / R * R) * K * N;
        printf("SHAPE %6d | %8.3f | %8.3f | %5.2f | %8.3f | %8.3f\n", ml[mi], t_best[mi], t_med[mi], fl / t_best[mi] / 1e9, h_best[mi], h_med[mi]);
    }
    return bad > 0;
}

// clmm.c: stand-alone fp16 matmul C[M][N] = A[M][K] * W[K][N] on the phone GPU with a register tile of R tokens x 4*CB
// outputs per work item, operands read as image texels (half4). Per 4 inputs: R activation loads + 4*CB weight loads
// for 4*R*CB multiply-add vectors. Question: does more multiply-adds per load beat the current kernels (2.06-2.46
// TFLOPS; clload.c says the load rate is the limit)?
// Layout: act image (K/4 x M): texel (kq, m) = A[m][4kq..4kq+3]; weight image (N/4 x K): texel (nq, k) = W[k][4nq..];
// output image (N/4 x M). Sums are fp16 (same as the current fast kernel).
// Self-check: a small product with exactly representable values must match the CPU bit for bit.
// Jobs start at 64 tokens and double (a long single job makes the driver time out and kill the process).
// usage: clmm K N R CB [MMAX [MSTART LX LY]]   (LX x LY = work-group size; without it the driver chooses)
// env CLMM_SLAB=rows: the activations come from the GPU's on-chip constant memory instead of an image: one buffer of
// `rows` tokens per dispatch, declared __constant with max_constant_size (the vendor's attribute; the compiler moves
// the buffer on chip only if it fits). All work items of a row read the same activation value, the case the vendor's
// guide calls fastest. One dispatch per slab, all queued before the wait.
// env CLMM_UNI=1 (with CLMM_SLAB): timing only, results wrong: every row block reads the first R tokens, so all work
// items of a dispatch read the same constant (uniform access) and the constant buffer is only R tokens.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char * SRC =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;\n"
    "__kernel void mm(__read_only image2d_t act, __read_only image2d_t wgt, __write_only image2d_t dst, const int kq_n, const int nx, const int ny) {\n"
    "    if (get_global_id(0) >= nx || get_global_id(1) >= ny) return;   // global size rounded up to the work-group size\n"
    "    const int xo = get_global_id(0) * CB, m0 = get_global_id(1) * R;\n"
    "    half4 acc[R][CB];\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) acc[r][j] = (half4) (0.0h);\n"
    "    for (int kq = 0; kq < kq_n; kq++) {\n"
    "        half4 a[R];\n"
    "#pragma unroll\n"
    "        for (int r = 0; r < R; r++) a[r] = read_imageh(act, smp, (int2) (kq, m0 + r));\n"
    "#pragma unroll\n"
    "        for (int kk = 0; kk < 4; kk++) {\n"
    "            half4 w[CB];\n"
    "#pragma unroll\n"
    "            for (int j = 0; j < CB; j++) w[j] = read_imageh(wgt, smp, (int2) (xo + j, kq * 4 + kk));\n"
    "#pragma unroll\n"
    "            for (int r = 0; r < R; r++) {\n"
    "                const half s = kk == 0 ? a[r].x : kk == 1 ? a[r].y : kk == 2 ? a[r].z : a[r].w;\n"
    "#pragma unroll\n"
    "                for (int j = 0; j < CB; j++) acc[r][j] += s * w[j];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) write_imageh(dst, (int2) (xo + j, m0 + r), acc[r][j]);\n"
    "}\n"
    "#ifdef ACB\n"
    "__kernel void mmc(__constant half * a __attribute__((max_constant_size(ACB))), __read_only image2d_t wgt, __write_only image2d_t dst, const int kq_n, const int nx,\n"
    "                  const int ny, const int row0) {\n"
    "    if (get_global_id(0) >= nx || get_global_id(1) >= ny) return;\n"
    "    const int xo = get_global_id(0) * CB, m0 = get_global_id(1) * R;\n"
    "    half4 acc[R][CB];\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) acc[r][j] = (half4) (0.0h);\n"
    "    for (int kq = 0; kq < kq_n; kq++) {\n"
    "#pragma unroll\n"
    "        for (int kk = 0; kk < 4; kk++) {\n"
    "            half4 w[CB];\n"
    "#pragma unroll\n"
    "            for (int j = 0; j < CB; j++) w[j] = read_imageh(wgt, smp, (int2) (xo + j, kq * 4 + kk));\n"
    "#pragma unroll\n"
    "            for (int r = 0; r < R; r++) {\n"
    "                const half s = a[((MI + r) * kq_n + kq) * 4 + kk];\n"
    "#pragma unroll\n"
    "                for (int j = 0; j < CB; j++) acc[r][j] += s * w[j];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (int r = 0; r < R; r++) for (int j = 0; j < CB; j++) write_imageh(dst, (int2) (xo + j, row0 + m0 + r), acc[r][j]);\n"
    "}\n"
    "#endif\n";

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

// float -> half for values that are exact in fp16 (small multiples of 1/64): no rounding needed
static cl_half f2h(float f) {
    if (f == 0) return 0;
    int e; const float m = frexpf(fabsf(f), &e);   // |f| = m * 2^e, 0.5 <= m < 1
    return (cl_half) ((f < 0 ? 0x8000 : 0) | ((e - 1 + 15) << 10) | ((int) (m * 2048) & 0x3ff));
}
// float -> half, round to nearest (normal range only: enough for the error check)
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

static cl_mem img(cl_context ctx, cl_mem_flags fl, size_t w, size_t h, void * host, cl_int * err) {
    cl_image_format fmt = { CL_RGBA, CL_HALF_FLOAT }; cl_image_desc d; memset(&d, 0, sizeof(d));
    d.image_type = CL_MEM_OBJECT_IMAGE2D; d.image_width = w; d.image_height = h;
    return clCreateImage(ctx, fl | (host ? CL_MEM_COPY_HOST_PTR : 0), &fmt, &d, host, err);
}

// one product of M tokens; returns the best time in ms (0 on failure); out (if given) receives the M x N result
static size_t LWS[2] = { 0, 0 };   // 0: the driver chooses the work-group size
static int    SLAB = 0, UNI = 0;   // SLAB > 0: constant-memory kernel, this many tokens per dispatch; UNI: see the top
static double run_const(cl_context ctx, cl_command_queue q, cl_kernel k, int M, int K, int N, int R, int CB, const cl_half * A, const cl_half * W, cl_half * out, int reps) {
    cl_int err; const int slab = SLAB < M ? SLAB : M, ns = M / slab;
    cl_mem * b = malloc(sizeof(cl_mem) * ns);
    for (int i = 0; i < ns; i++) {
        b[i] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(cl_half) * (UNI ? R : slab) * K, (void *) (A + (size_t) i * slab * K), &err);
        if (err) { printf("slab buffer failed %d\n", err); return 0; }
    }
    cl_mem iw = img(ctx, CL_MEM_READ_ONLY, N / 4, K, (void *) W, &err); if (err) { printf("weight image failed %d\n", err); return 0; }
    cl_mem io = img(ctx, CL_MEM_WRITE_ONLY, N / 4, M, NULL, &err);      if (err) { printf("dst image failed %d\n", err); return 0; }
    const int kq = K / 4, nx = N / 4 / CB, ny = slab / R; size_t gws[2] = { (size_t) nx, (size_t) ny };
    if (LWS[0]) for (int i = 0; i < 2; i++) gws[i] = (gws[i] + LWS[i] - 1) / LWS[i] * LWS[i];
    clSetKernelArg(k, 1, sizeof(iw), &iw); clSetKernelArg(k, 2, sizeof(io), &io); clSetKernelArg(k, 3, sizeof(kq), &kq); clSetKernelArg(k, 4, sizeof(nx), &nx); clSetKernelArg(k, 5, sizeof(ny), &ny);
    double best = 1e30;
    for (int r = 0; r < reps && best > 0; r++) {
        const double t0 = now();
        for (int i = 0; i < ns; i++) {
            const int row0 = i * slab;
            clSetKernelArg(k, 0, sizeof(cl_mem), &b[i]); clSetKernelArg(k, 6, sizeof(row0), &row0);
            if (clEnqueueNDRangeKernel(q, k, 2, NULL, gws, LWS[0] ? LWS : NULL, 0, NULL, NULL) != CL_SUCCESS) { printf("enqueue failed\n"); best = 0; break; }
        }
        clFinish(q);
        const double dt = now() - t0; if (dt < best) best = dt;
        if (dt > 200) break;   // never repeat a long job
    }
    if (out && best > 0) {
        const size_t org[3] = { 0, 0, 0 }, reg[3] = { (size_t) (N / 4), (size_t) M, 1 };
        if (clEnqueueReadImage(q, io, CL_TRUE, org, reg, 0, 0, out, 0, NULL, NULL) != CL_SUCCESS) { printf("read failed\n"); best = 0; }
    }
    for (int i = 0; i < ns; i++) clReleaseMemObject(b[i]);
    free(b); clReleaseMemObject(iw); clReleaseMemObject(io);
    return best;
}
static double run(cl_context ctx, cl_command_queue q, cl_kernel k, int M, int K, int N, int R, int CB, const cl_half * A, const cl_half * W, cl_half * out, int reps) {
    cl_int err;
    if (SLAB) return run_const(ctx, q, k, M, K, N, R, CB, A, W, out, reps);
    cl_mem ia = img(ctx, CL_MEM_READ_ONLY, K / 4, M, (void *) A, &err); if (err) { printf("act image failed %d\n", err); return 0; }
    cl_mem iw = img(ctx, CL_MEM_READ_ONLY, N / 4, K, (void *) W, &err); if (err) { printf("weight image failed %d\n", err); return 0; }
    cl_mem io = img(ctx, CL_MEM_WRITE_ONLY, N / 4, M, NULL, &err);      if (err) { printf("dst image failed %d\n", err); return 0; }
    const int kq = K / 4, nx = N / 4 / CB, ny = M / R; size_t gws[2] = { (size_t) nx, (size_t) ny };
    if (LWS[0]) for (int i = 0; i < 2; i++) gws[i] = (gws[i] + LWS[i] - 1) / LWS[i] * LWS[i];
    clSetKernelArg(k, 4, sizeof(nx), &nx); clSetKernelArg(k, 5, sizeof(ny), &ny);
    clSetKernelArg(k, 0, sizeof(ia), &ia); clSetKernelArg(k, 1, sizeof(iw), &iw); clSetKernelArg(k, 2, sizeof(io), &io); clSetKernelArg(k, 3, sizeof(kq), &kq);
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        const double t0 = now();
        if (clEnqueueNDRangeKernel(q, k, 2, NULL, gws, LWS[0] ? LWS : NULL, 0, NULL, NULL) != CL_SUCCESS) { printf("enqueue failed\n"); best = 0; break; }
        clFinish(q);
        const double dt = now() - t0; if (dt < best) best = dt;
        if (dt > 200) break;   // never repeat a long job
    }
    if (out && best > 0) {
        const size_t org[3] = { 0, 0, 0 }, reg[3] = { (size_t) (N / 4), (size_t) M, 1 };
        if (clEnqueueReadImage(q, io, CL_TRUE, org, reg, 0, 0, out, 0, NULL, NULL) != CL_SUCCESS) { printf("read failed\n"); best = 0; }
    }
    clReleaseMemObject(ia); clReleaseMemObject(iw); clReleaseMemObject(io);
    return best;
}

// Load mode for the co-run harness (replay_ms.sh starts the GPU side as "<binary> gpu.txt SECONDS 'sensor files'"):
// repeats one or two products for SECONDS and prints the harness's STEP lines (pass index name wall_ms run_ms read_ms sensors).
// env CLMM = "K,N,R,CB,M,LX,LY" (first product; commas or spaces), CLMM2 = the same for a second one, CLMM_PERF = low | normal | high
// (cl_qcom_perf_hint on my own context only; nothing on the phone is changed).
static double wall_ms(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int side_loop(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const double secs = argc > 2 ? atof(argv[2]) : 10;
    char sens[4][256]; int ns = 0;
    if (argc > 3) { char * c = strdup(argv[3]); for (char * t = strtok(c, " "); t && ns < 4; t = strtok(NULL, " ")) snprintf(sens[ns++], 256, "%s", t); }
    cl_platform_id pf; cl_device_id dev; cl_int err;
    if (clGetPlatformIDs(1, &pf, NULL) != CL_SUCCESS || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != CL_SUCCESS) { printf("no GPU device\n"); return 1; }
    const char * ph = getenv("CLMM_PERF");
    cl_context_properties cp[] = { CL_CONTEXT_PLATFORM, (cl_context_properties) pf, 0x40C2 /* CL_CONTEXT_PERF_HINT_QCOM */,
                                   ph && !strcmp(ph, "low") ? 0x40C5 : ph && !strcmp(ph, "normal") ? 0x40C4 : 0x40C3, 0 };
    if (!ph) cp[2] = 0;
    cl_context ctx = clCreateContext(cp, 1, &dev, NULL, NULL, &err);
    if (err != CL_SUCCESS) { printf("context failed %d (perf hint %s)\n", err, ph ? ph : "-"); return 1; }
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
    struct { cl_kernel k; size_t gws[2], lws[2]; char name[64]; double flops; } op[2]; int nop = 0;
    const char * envs[2] = { getenv("CLMM"), getenv("CLMM2") };
    for (int e = 0; e < 2; e++) {
        int K, N, R, CB, M, LX, LY;
        if (!envs[e]) continue;
        char spec[128]; snprintf(spec, sizeof(spec), "%s", envs[e]); for (char * c = spec; *c; c++) if (*c == ',') *c = ' ';   // commas: the harness passes env words unquoted
        if (sscanf(spec, "%d %d %d %d %d %d %d", &K, &N, &R, &CB, &M, &LX, &LY) != 7 || K % 4 || N % (4 * CB) || M % R) { printf("bad CLMM spec failed: %s\n", envs[e]); return 1; }
        char opt[64]; snprintf(opt, sizeof(opt), "-DR=%d -DCB=%d", R, CB);
        cl_program p = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err);
        if (clBuildProgram(p, 1, &dev, opt, NULL, NULL) != CL_SUCCESS) { printf("build failed\n"); return 2; }
        cl_kernel k = clCreateKernel(p, "mm", &err);
        cl_half * W = malloc(sizeof(cl_half) * (size_t) K * N), * A = malloc(sizeof(cl_half) * (size_t) M * K);
        for (size_t i = 0; i < (size_t) K * N; i++) W[i] = f2h((float) ((int) ((unsigned) i * 2654435761u >> 28) - 8) / 64.0f);
        for (size_t i = 0; i < (size_t) M * K; i++) A[i] = f2h((float) ((int) ((unsigned) i * 40503u >> 12 & 15) - 8) / 64.0f);
        cl_mem ia = img(ctx, CL_MEM_READ_ONLY, K / 4, M, A, &err); if (err) { printf("act image failed %d\n", err); return 2; }
        cl_mem iw = img(ctx, CL_MEM_READ_ONLY, N / 4, K, W, &err); if (err) { printf("weight image failed %d\n", err); return 2; }
        cl_mem io = img(ctx, CL_MEM_WRITE_ONLY, N / 4, M, NULL, &err); if (err) { printf("dst image failed %d\n", err); return 2; }
        free(W); free(A);
        const int kq = K / 4, nx = N / 4 / CB, ny = M / R;
        clSetKernelArg(k, 0, sizeof(ia), &ia); clSetKernelArg(k, 1, sizeof(iw), &iw); clSetKernelArg(k, 2, sizeof(io), &io);
        clSetKernelArg(k, 3, sizeof(kq), &kq); clSetKernelArg(k, 4, sizeof(nx), &nx); clSetKernelArg(k, 5, sizeof(ny), &ny);
        op[nop].k = k; op[nop].lws[0] = LX; op[nop].lws[1] = LY;
        op[nop].gws[0] = ((size_t) nx + LX - 1) / LX * LX; op[nop].gws[1] = ((size_t) ny + LY - 1) / LY * LY;
        op[nop].flops = 2.0 * M * K * N; snprintf(op[nop].name, 64, "mm_k%d_n%d_m%d_r%dx%d", K, N, M, R, 4 * CB); nop++;
    }
    if (!nop) { printf("CLMM not set: failed\n"); return 1; }
    printf("READY clmm load: %d products, perf hint %s\n", nop, ph ? ph : "-");
    const double t_end = now() + secs * 1e3;
    for (int pass = 0; now() < t_end; pass++) for (int i = 0; i < nop; i++) {
        const double t0 = wall_ms();
        if (clEnqueueNDRangeKernel(q, op[i].k, 2, NULL, op[i].gws, op[i].lws, 0, NULL, NULL) != CL_SUCCESS) { printf("enqueue failed\n"); return 2; }
        clFinish(q);
        const double t1 = wall_ms();
        char vals[128] = ""; int o = 0;
        for (int j = 0; j < ns; j++) { char b[32] = "nan"; FILE * f = fopen(sens[j], "r"); if (f) { if (!fgets(b, sizeof(b), f)) strcpy(b, "nan"); fclose(f); } b[strcspn(b, "\n")] = 0; o += snprintf(vals + o, sizeof(vals) - o, " %s", b); }
        printf("STEP %d %d %s %.3f %.3f %.3f%s\n", pass, i, op[i].name, t0, t1 - t0, wall_ms() - t1, vals);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strstr(argv[1], ".txt")) return side_loop(argc, argv);
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 5) { printf("usage: clmm K N R CB [MMAX]\n"); return 1; }
    const int K = atoi(argv[1]), N = atoi(argv[2]), R = atoi(argv[3]), CB = atoi(argv[4]), MMAX = argc > 5 ? atoi(argv[5]) : 2640;
    if (K % 4 || N % (4 * CB) || R < 1 || CB < 1) { printf("K must be a multiple of 4 and N of 4*CB\n"); return 1; }
    cl_platform_id pf; cl_device_id dev; cl_int err;
    if (clGetPlatformIDs(1, &pf, NULL) != CL_SUCCESS || clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, NULL) != CL_SUCCESS) { printf("no GPU device\n"); return 1; }
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);
    SLAB = getenv("CLMM_SLAB") ? atoi(getenv("CLMM_SLAB")) : 0;
    if (SLAB % R) { printf("CLMM_SLAB must be a multiple of R\n"); return 1; }
    char opt[96]; int no = snprintf(opt, sizeof(opt), "-DR=%d -DCB=%d", R, CB);
    UNI = SLAB && getenv("CLMM_UNI");
    if (SLAB) snprintf(opt + no, sizeof(opt) - no, " -DACB=%d -DMI=%s", (UNI ? R : SLAB) * K * 2, UNI ? "0" : "m0");
    cl_program p = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err);
    if (clBuildProgram(p, 1, &dev, opt, NULL, NULL) != CL_SUCCESS) {
        static char log[4096]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        printf("MM R%d CB%d build failed: %.400s\n", R, CB, log); return 2;
    }
    cl_kernel k = clCreateKernel(p, SLAB ? "mmc" : "mm", &err);
    if (err) { printf("kernel failed %d\n", err); return 2; }
    if (SLAB) printf("MM constant memory: %d tokens per dispatch, constant buffer %d bytes%s\n", SLAB, (UNI ? R : SLAB) * K * 2, UNI ? ", uniform access (timing only)" : "");

    if (!UNI) {   // self-check: 2*R tokens, 64 inputs, 8*CB outputs, values n/64 with small n: every sum is exact in fp16
        const int m = 2 * R, kk = 64, n = 8 * CB;
        cl_half * A = malloc(sizeof(cl_half) * m * kk), * W = malloc(sizeof(cl_half) * kk * n), * O = malloc(sizeof(cl_half) * m * n);
        float * Af = malloc(sizeof(float) * m * kk), * Wf = malloc(sizeof(float) * kk * n);
        srand(1);
        for (int i = 0; i < m * kk; i++) { Af[i] = (float) (rand() % 9 - 4) / 8.0f; A[i] = f2h(Af[i]); }
        for (int i = 0; i < kk * n; i++) { Wf[i] = (float) (rand() % 9 - 4) / 8.0f; W[i] = f2h(Wf[i]); }
        if (run(ctx, q, k, m, kk, n, R, CB, A, W, O, 1) <= 0) return 2;
        int bad = 0;
        for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) {
            float s = 0; for (int x = 0; x < kk; x++) s += Af[i * kk + x] * Wf[x * n + j];
            if (h2f(O[i * n + j]) != s) bad++;
        }
        printf("MM R%d CB%d self-check: %d of %d outputs differ from the CPU\n", R, CB, bad, m * n);
        if (bad) return 4;
        free(A); free(W); free(O); free(Af); free(Wf);
    }

    if (!UNI) {   // error of the fp16 sums on random data: R tokens, K inputs, 8*CB outputs; against double sums of the same fp16 inputs
        const int m = R, n = 8 * CB;
        cl_half * A = malloc(sizeof(cl_half) * m * K), * W = malloc(sizeof(cl_half) * K * n), * O = malloc(sizeof(cl_half) * m * n);
        srand(2);
        for (int i = 0; i < m * K; i++) A[i] = f2hr(((float) rand() / RAND_MAX * 2 - 1));                      // activations in [-1, 1]
        for (int i = 0; i < K * n; i++) W[i] = f2hr(((float) rand() / RAND_MAX * 2 - 1) / sqrtf((float) K));   // weights ~ 1/sqrt(K)
        if (run(ctx, q, k, m, K, n, R, CB, A, W, O, 1) <= 0) return 2;
        double num = 0, den = 0;
        for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) {
            double sum = 0; for (int x = 0; x < K; x++) sum += (double) h2f(A[i * K + x]) * h2f(W[x * n + j]);
            const double d = h2f(O[i * n + j]) - sum; num += d * d; den += sum * sum;
        }
        printf("MM R%d CB%d K%d error of the fp16 sums on random data (relative L2): %.2e\n", R, CB, K, sqrt(num / den));
        free(A); free(W); free(O);
    }
    cl_half * W = malloc(sizeof(cl_half) * (size_t) K * N), * A = malloc(sizeof(cl_half) * (size_t) MMAX * K);
    for (size_t i = 0; i < (size_t) K * N; i++) W[i] = f2h((float) ((int) ((unsigned) i * 2654435761u >> 28) - 8) / 64.0f);
    for (size_t i = 0; i < (size_t) MMAX * K; i++) A[i] = f2h((float) ((int) ((unsigned) i * 40503u >> 12 & 15) - 8) / 64.0f);
    const int MSTART = argc > 6 ? atoi(argv[6]) : 64;
    if (argc > 8) { LWS[0] = (size_t) atoi(argv[7]); LWS[1] = (size_t) atoi(argv[8]); }
    double last = 0; int lastM = 0;
    const int step = SLAB ? SLAB : R;   // a product is a whole number of slabs
    for (int M = MSTART / step * step; ; M *= 2) {
        if (M > MMAX) M = MMAX / step * step;
        if (last > 0 && last * M / lastM > 150) { printf("MM R%d CB%d: stopping before M=%d (predicted %.0f ms)\n", R, CB, M, last * M / lastM); break; }
        const double t = run(ctx, q, k, M, K, N, R, CB, A, W, NULL, 6);
        if (t <= 0) return 2;
        printf("MM K%d N%d R%d CB%d lws %zux%zu M=%d: %.2f ms = %.2f TFLOP/s (%.2f multiply-add vectors per load)\n", K, N, R, CB, LWS[0], LWS[1], M, t,
               2.0 * M * K * N / t / 1e9, 4.0 * R * CB / (R + 4.0 * CB));
        last = t; lastM = M;
        if (M >= MMAX / step * step) break;
    }
    return 0;
}

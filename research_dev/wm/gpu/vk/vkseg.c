// vkseg.c: the row segment of vkseg.h on the GPU alone, or in a loop next to an NPU run.
// usage: vkseg SEGMM.spv SEGEL.spv ROWS [REPS]                       ROWS a multiple of 64
//        vkseg loop SECONDS PERIOD_US SEGMM.spv SEGEL.spv ROWS STOPFILE
// env KSEG: inputs per fp16 partial sum (default 512). Input and outputs are in the NPU's tile order.
// Check: q, k, v and the last residual of 2 rows against the CPU in double.
#include "vkseg.h"
// y[n] = x[K] W[K][n] in double
static void cmul(double * y, const double * x, const uint16_t * w, int K, int n) {
    for (int j = 0; j < n; j++) y[j] = 0;
    for (int k = 0; k < K; k++) for (int j = 0; j < n; j++) y[j] += x[k] * h2f(w[(size_t) k * n + j]);
}
static void cnorm(double * y, const double * x) { double s = 0; for (int i = 0; i < D; i++) s += x[i] * x[i]; s = 1 / sqrt(s / D + 1e-5); for (int i = 0; i < D; i++) y[i] = x[i] * s; }

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const int loop = argc > 1 && !strcmp(argv[1], "loop"), ao = loop ? 3 : 0;
    if (argc < 4 + ao) { printf("usage: vkseg SEGMM.spv SEGEL.spv ROWS [REPS] | vkseg loop SECONDS PERIOD_US SEGMM.spv SEGEL.spv ROWS STOPFILE\n"); return 1; }
    argv += ao; argc -= ao;
    const uint32_t R = (uint32_t) atoi(argv[3]); if (!R || R % 64) { printf("VKSEG rows must be a multiple of 64\n"); return 1; }
    uint32_t qi; VkQueue q = vk_open(&qi);
    const seg_at at = { .in = 0, .res = 0, .qkv = R * D, .s = 4 * R * D, .f = R * D };
    const size_t sn = (size_t) R * (4 * D + SEG_S);
    void * m; uint16_t * W, * S; float * F, * F0 = malloc((size_t) R * D * 4);
    VkBuffer bs = mkbuf((VkDeviceSize) sn * 2, &m); S = m; VkBuffer bw = mkbuf((VkDeviceSize) wn * 2, &m); W = m; VkBuffer bf = mkbuf((VkDeviceSize) (D + SEG_F) * R * 4, &m); F = m;
    seg_setup(argv[1], getenv("TILED"), argv[2], bs, bw, bf); uint16_t * WG = W; W = calloc(wn, 2);   // TILED=SPV: that shader on weights in the NPU's order
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qi };
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer c0; CK(vkAllocateCommandBuffers(dev, &cai, &c0));
    seg_record(c0, R, at);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c0 };
#define RUN() do { CK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CK(vkQueueWaitIdle(q)); } while (0)

    srand(3);
    const size_t off[9] = { wo, wxq, wxo, wup, wdn, wqkv, ck, cv, wn }; const int kk[8] = { D, D, D, D, H, D, 1, 1 };
    for (int t = 0; t < 8; t++) { const float sc = (float) (1 / sqrt((double) kk[t])); for (size_t i = off[t]; i < off[t + 1]; i++) W[i] = f2hr(rnd() * sc); }
    seg_weights(WG, W, tiled);
    for (uint32_t i = 0; i < R * D; i++) { S[at.in + i] = f2hr(rnd()); F[i] = F0[i] = rnd(); }
    memset(S + R * D, 0, (sn - R * D) * 2);
    RUN();
    double num[2] = { 0, 0 }, den[2] = { 0, 0 };
    for (int s = 0; s < 2; s++) {
        static double x[D], y[D], z[D], c[D], h[H], v[3 * D]; const uint32_t r = s ? R - 1 : 37;
        for (int i = 0; i < D; i++) x[i] = h2f(S[at.in + tix(r, (size_t) i, D)]);
        cmul(y, x, W + wo, D, D); for (int i = 0; i < D; i++) z[i] = F0[r * D + i] + y[i];
        cnorm(x, z); cmul(y, x, W + wxq, D, D);
        for (int hh = 0; hh < NH; hh++) {
            double p[KEYS], mx = -1e30, t = 0;
            for (int k = 0; k < KEYS; k++) { p[k] = 0; for (int i = 0; i < DH; i++) p[k] += y[hh * DH + i] * h2f(W[ck + ((size_t) hh * DH + i) * KP + k]); p[k] /= sqrt((double) DH); if (p[k] > mx) mx = p[k]; }
            for (int k = 0; k < KEYS; k++) { p[k] = exp(p[k] - mx); t += p[k]; }
            for (int i = 0; i < DH; i++) { c[hh * DH + i] = 0; for (int k = 0; k < KEYS; k++) c[hh * DH + i] += p[k] / t * h2f(W[cv + ((size_t) hh * KA + k) * DH + i]); }
        }
        cmul(y, c, W + wxo, D, D); for (int i = 0; i < D; i++) z[i] += y[i];
        cnorm(x, z); cmul(h, x, W + wup, D, H);
        for (int i = 0; i < H; i++) h[i] = 0.5 * h[i] * (1 + tanh(0.7978845608 * (h[i] + 0.044715 * h[i] * h[i] * h[i])));
        cmul(y, h, W + wdn, H, D); for (int i = 0; i < D; i++) z[i] += y[i];
        cnorm(x, z); cmul(v, x, W + wqkv, D, 3 * D);
        for (int i = 0; i < D; i++) { const double d = F[r * D + i] - z[i]; num[0] += d * d; den[0] += z[i] * z[i]; }
        for (int i = 0; i < 3 * D; i++) { const double d = h2f(S[at.qkv + (i / D == 1 ? tixt(r, (size_t) i, 3 * D) : tix(r, (size_t) i, 3 * D))]) - v[i]; num[1] += d * d; den[1] += v[i] * v[i]; }
    }
    const double e0 = sqrt(num[0] / den[0]), e1 = sqrt(num[1] / den[1]); const int bad = !(e0 < 2e-2 && e1 < 2e-2);
    printf("VKSEG rows %u against the CPU (2 rows): error of the residual %.2e, of q k v %.2e: %s; weights %.0f MB\n", R, e0, e1, bad ? "FAIL" : "PASS", wn * 2 / 1e6);
    if (loop) {
        const double secs = atof(argv[-1]), period = atof(argv[0]) / 1e3; const char * stop = argc > 4 ? argv[4] : "";
        enum { CAP = 65536 }; static double hh[CAP]; int cnt = 0, late = 0;
        printf("READY vkseg loop rows %u check %s\n", R, bad ? "FAIL" : "PASS");
        const double t_start = now(); double next = t_start;
        while (now() - t_start < secs * 1e3 && (cnt & 7 || access(stop, F_OK) != 0)) {
            while (now() < next) { }
            const double t0 = now(); RUN(); if (cnt < CAP) hh[cnt] = now() - t0;
            cnt++; next += period; if (now() > next) { late++; next = now(); }
        }
        const int n = cnt < CAP ? cnt : CAP; qsort(hh, (size_t) n, sizeof(double), cmpd);
        printf("LOOP segment rows %u period %.3f ms: %d runs in %.1f s, %d started late; submit -> done median %.3f ms, 90 %% %.3f, 99 %% %.3f\n", R, period, cnt, (now() - t_start) / 1e3, late, hh[n / 2], hh[n * 9 / 10], hh[n * 99 / 100]);
        return bad;
    }
    const int reps = argc > 4 ? atoi(argv[4]) : 12; double t[64]; int nr = 0;
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp); static double sg[40][64];
    for (int r = 0; r < reps && r < 64; r++) {
        const double t0 = now(); RUN(); t[nr] = now() - t0; uint64_t ts[40];
        CK(vkGetQueryPoolResults(dev, qp, 0, nq, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        for (uint32_t i = 1; i < nq; i++) sg[i][nr] = (double) (ts[i] - ts[i - 1]) * pp.limits.timestampPeriod / 1e6;
        nr++;
    }
    qsort(t, (size_t) nr, sizeof(double), cmpd);
    printf("VKSEG rows %u: submit -> done best %.3f ms, median %.3f ms\n  stages (median ms):", R, t[0], t[nr / 2]);
    for (uint32_t i = 1; i < nq; i++) { qsort(sg[i], (size_t) nr, sizeof(double), cmpd); printf(" %s %.3f |", qn[i], sg[i][nr / 2]); }
    printf("\n");
    return bad;
}

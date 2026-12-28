// vklayer.c: Matrix-Game layers end to end on the NPU alone (A) and shared with the GPU (B). In B every layer is cut by
// rows after the self-attention: the NPU computes the attention of the GPU's rows first and signals; the GPU then runs
// its rows from the attention's output to the next layer's q, k, v (vkseg.h) while the NPU does the other rows. One
// block of memory holds what both sides touch (no copies); the NPU's whole graph is queued once and waits inside the
// queue (wm-linear.h, wm_handoff), a host thread relays between its counters and the GPU.
// usage: vklayer SEGMM.spv SEGEL.spv GPU_ROWS LAYERS ROUNDS    GPU_ROWS: multiple of 64, 16 of them are padding
// env: PAUSE_MS between passes (default 400, keeps the clock up), VKL_CHECK=0 skips the comparison, ONLY=a|b, IMPTYPE=n,
//      TILED=SPV: the GPU reads the NPU's weight tiles with that shader (segmm.comp -DTILED) instead of a copy of its own
// Output: TRIAL lines (ms per layer), medians; check: B against A from the same start, B twice bit for bit.
#include "vkseg.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <dlfcn.h>
#include <pthread.h>
#define DIE(...) do { printf("VKLAYER FAIL: " __VA_ARGS__); printf("\n"); exit(1); } while (0)
enum { M = 2640, MP = 2656, KEYS2 = MP + M, TW = 3 * D };   // one cached frame (padded) + this one
static ggml_backend_t be; static struct ggml_context * ctx;
static struct ggml_tensor * at(enum ggml_type t, int64_t n0, int64_t n1, size_t nb1, ggml_backend_buffer_t b, void * p) {
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, t, n0, n1);
    if (nb1) { x->nb[1] = nb1; x->nb[2] = x->nb[3] = nb1 * n1; }
    if (ggml_backend_tensor_alloc(b, x, p) != GGML_STATUS_SUCCESS) DIE("tensor placement");
    return x;
}
typedef struct { ggml_backend_buffer_t b; char * base; size_t off, size; } arena;
static arena mk(size_t size) { arena a = { ggml_backend_alloc_buffer(be, size), NULL, 0, size }; if (!a.b) DIE("NPU buffer of %zu bytes", size); a.base = ggml_backend_buffer_get_base(a.b); return a; }
static void * take(arena * a, size_t n) { void * p = a->base + a->off; a->off += (n + 4095) / 4096 * 4096; if (a->off > a->size) DIE("arena too small"); return p; }
static struct ggml_cgraph * gf;
static void node(struct ggml_tensor * t, enum ggml_op op, const int32_t * par, struct ggml_tensor * a, struct ggml_tensor * b, struct ggml_tensor * c) {
    t->op = op; t->flags |= GGML_TENSOR_FLAG_COMPUTE; memcpy(t->op_params, par, 16 * 4); t->src[0] = a; t->src[1] = b; t->src[2] = c; ggml_graph_add_node(gf, t);
}
static void lin(struct ggml_tensor * dst, struct ggml_tensor * w, struct ggml_tensor * x, struct ggml_tensor * res, int lay, int mc, int nc, int ks, int act, int tr) {
    int32_t p[16] = { 0 }; const float eps = 1e-5f; if (lay & 256) memcpy(p, &eps, 4);
    if (tr) p[1] = D, p[2] = 2 * D;
    p[6] = act; p[8] = lay; p[9] = ks; p[10] = mc; p[11] = nc; node(dst, GGML_OP_MUL_MAT, p, w, x, res);
}
static void attn(struct ggml_tensor * dst, struct ggml_tensor * q, struct ggml_tensor * k, struct ggml_tensor * v, int rows, int keys, int br, int bc) {
    int32_t p[16] = { 0 }; const float sc = 0.08838834765f; memcpy(p, &sc, 4);
    p[3] = 10; p[4] = p[5] = NH; p[6] = rows; p[7] = keys; p[8] = 37; p[12] = br; p[13] = bc; node(dst, GGML_OP_FLASH_ATTN_EXT, p, q, k, v);
}
// everything the layers touch
static struct { float * xa, * xb, * xc; uint16_t * a, * t[2], * q2, * c, * h; uint32_t * f; } z;
static arena S, N; static struct ggml_tensor * W[6], * ckn, * cvn, * flags;
static void hand(int what) { int32_t p[16] = { 0 }; p[8] = 1024; p[9] = what; node(at(GGML_TYPE_F32, 32, 32, 0, S.b, z.f), GGML_OP_MUL_MAT, p, flags, flags, NULL); }
static int up32(int x) { return (x + 31) / 32 * 32; }
static int blk(int m, int cap) { return up32((m + (m + cap - 1) / cap - 1) / ((m + cap - 1) / cap)); }   // equal row blocks, as few as fit under cap rows
static struct ggml_cgraph * graph(int layers, int g) {   // g GPU rows (0 = NPU alone)
    const int m = g ? MP - g : M, mp = up32(m), b2 = blk(mp, 1344), b3 = blk(mp, 896), bf = blk(mp, 736); const size_t tr = (size_t) TW * 2;
    gf = ggml_new_graph_custom(ctx, 16 * layers + 8, false);
    for (int l = 0; l < layers; l++) {
        uint16_t * t = z.t[l & 1], * cur = t + (size_t) MP * TW, * nxt = z.t[!(l & 1)] + (size_t) MP * TW;
        struct ggml_tensor * k = at(GGML_TYPE_F16, D, 2 * MP, tr, S.b, t + 48 * 1024), * v = at(GGML_TYPE_F16, D, 2 * MP, tr, S.b, t + 96 * 1024);
        if (g) {
            if (l) hand(2);
            attn(at(GGML_TYPE_F16, D, g, 0, S.b, z.a + (size_t) mp * D), at(GGML_TYPE_F16, D, g, tr, S.b, cur + (size_t) mp * TW), k, v, g - 16, KEYS2, g, 1344);
            hand(1);
        }
        struct ggml_tensor * A = at(GGML_TYPE_F16, D, mp, 0, S.b, z.a), * xa = at(GGML_TYPE_F32, D, m, 0, S.b, z.xa), * xb = at(GGML_TYPE_F32, D, m, 0, N.b, z.xb), * xc = at(GGML_TYPE_F32, D, m, 0, N.b, z.xc);
        struct ggml_tensor * q2 = at(GGML_TYPE_F16, D, mp, 0, N.b, z.q2), * c = at(GGML_TYPE_F16, D, mp, 0, N.b, z.c), * h = at(GGML_TYPE_F16, H, mp, 0, N.b, z.h), * xo = at(GGML_TYPE_F32, D, m, 0, S.b, z.xa);
        attn(A, at(GGML_TYPE_F16, D, mp, tr, S.b, cur), k, v, m, KEYS2, g ? b3 : 896, 1344);
        lin(xb, W[0], A, xa, 131, g ? b2 : 1344, 256, 0, 0, 0);
        lin(q2, W[1], xb, NULL, 277, g ? b3 : 896, g ? 256 : 192, 0, 0, 0);
        attn(c, q2, ckn, cvn, m, KEYS, mp, 256);
        lin(xc, W[2], c, xb, 131, g ? b2 : 1344, 256, 0, 0, 0);
        lin(h, W[3], xc, NULL, 277, g ? bf : 672, 256, 0, 2, 0);
        lin(xo, W[4], h, xc, 131, g ? bf : 672, 512, 8, 0, 0);
        lin(at(GGML_TYPE_F16, TW, mp, 0, S.b, nxt), W[5], xo, NULL, 341, g ? b3 : 896, g ? 256 : 192, 0, 0, 1);
    }
    return gf;
}
static VkQueue queue; static VkCommandBuffer cmd[2]; static VkFence fence;
static void gpu(int l) {
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd[l & 1] };
    CK(vkResetFences(dev, 1, &fence)); CK(vkQueueSubmit(queue, 1, &si, fence));
    const double t0 = now(); while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) if (now() - t0 > 2000) DIE("GPU not done after 2 s");
}
// time of every step of the last segment (GPU timestamps); print the medians of n of them
static double sg[40][512]; static int n_sg;
static void stamps(void) {
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp); uint64_t ts[40]; if (n_sg == 512) return;
    CK(vkGetQueryPoolResults(dev, qp, 0, nq, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    for (uint32_t k = 1; k < nq; k++) sg[k][n_sg] = (double) (ts[k] - ts[k - 1]) * pp.limits.timestampPeriod / 1e6;
    sg[0][n_sg++] = (double) (ts[nq - 1] - ts[0]) * pp.limits.timestampPeriod / 1e6;
}
static void stages(const char * what) {
    printf("VKLAYER GPU steps %s, median of %d: all %.2f ms:", what, n_sg, (qsort(sg[0], (size_t) n_sg, 8, cmpd), sg[0][n_sg / 2]));
    for (uint32_t k = 1; k < nq; k++) { qsort(sg[k], (size_t) n_sg, 8, cmpd); printf(" %s %.3f |", qn[k], sg[k][n_sg / 2]); }
    printf("\n"); n_sg = 0;
}
static uint32_t rd(volatile uint32_t * p) { __asm__ volatile("dc civac, %0\n dsb ish" :: "r"(p) : "memory"); return *p; }
static void wr(volatile uint32_t * p, uint32_t v) { *p = v; __asm__ volatile("dsb ish\n dc civac, %0\n dsb ish" :: "r"(p) : "memory"); }
static double t_sig[64], t_done[64];
static void * relay(void * arg) {   // for every layer: the attention of the GPU's rows is there -> run the GPU -> tell the NPU
    const int layers = *(int *) arg;
    for (int l = 0; l < layers; l++) {
        const double t0 = now(); while ((int32_t) (rd(z.f) - (uint32_t) (l + 1)) < 0) if (now() - t0 > 2000) DIE("no signal from the NPU, layer %d", l);
        t_sig[l] = now(); gpu(l); t_done[l] = now(); wr(z.f + 32, (uint32_t) l + 1); stamps();
    }
    return NULL;
}
static double pass(struct ggml_cgraph * g, int layers, int split) {
    pthread_t th; int n = layers;
    if (split) { wr(z.f, 0); wr(z.f + 32, 0); wr(z.f + 64, 0); }
    const double t0 = now();
    if (split && pthread_create(&th, NULL, relay, &n)) DIE("thread");
    if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) DIE("NPU");
    if (split) pthread_join(th, NULL);
    return (now() - t0) / layers;
}
static double dist(const double s[2]) { return sqrt(s[0] / s[1]); }
static bool (*lookup)(const char *, int *, void **, size_t *, uint64_t *, size_t *);
static struct ggml_tensor * named(const char * name, enum ggml_type t, int64_t n0, int64_t n1, arena * a, void * p) {   // a tensor the backend publishes: import() finds its block
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, t, n0, n1); ggml_set_name(x, name); if (ggml_backend_tensor_alloc(a->b, x, p) != GGML_STATUS_SUCCESS) DIE("%s", name); return x;
}
static VkBuffer import(const char * name, const arena * a, char ** base) {   // the NPU's memory block as a GPU buffer (dma-buf, no copy)
    int fd; void * fb; size_t isz, sz; uint64_t foff; if (!lookup(name, &fd, &fb, &isz, &foff, &sz)) DIE("the NPU backend did not publish %s", name);
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp); *base = fb;
    const VkDeviceSize ssz = (VkDeviceSize) (a->base - (char *) fb) + a->size; if (ssz > pp.limits.maxStorageBufferRange) DIE("%s: block too large for one binding", name);
    const VkExternalMemoryHandleTypeFlagBits ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkExternalMemoryBufferCreateInfo xi = { .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = ht };
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &xi, .size = ssz, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkBuffer b; CK(vkCreateBuffer(dev, &bi, NULL, &b)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
    PFN_vkGetMemoryFdPropertiesKHR gp = (PFN_vkGetMemoryFdPropertiesKHR) vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR"); if (!gp) DIE("vkGetMemoryFdPropertiesKHR");
    VkMemoryFdPropertiesKHR mfp = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR }; CK(gp(dev, ht, fd, &mfp));
    const uint32_t bits = mfp.memoryTypeBits & mr.memoryTypeBits; if (!bits) DIE("no memory type for %s (%x, %x)", name, mfp.memoryTypeBits, mr.memoryTypeBits);
    VkImportMemoryFdInfoKHR im = { .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .handleType = ht, .fd = dup(fd) };
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &im, .allocationSize = mr.size, .memoryTypeIndex = (uint32_t) __builtin_ctz(bits) };
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    printf("VKLAYER %s: %.0f MB shared, memory types", name, ssz / 1e6); for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if (bits >> i & 1) printf(" %u (flags %x)", i, mp.memoryTypes[i].propertyFlags);
    if (getenv("IMPTYPE") && bits >> atoi(getenv("IMPTYPE")) & 1) mai.memoryTypeIndex = (uint32_t) atoi(getenv("IMPTYPE"));
    printf(", used %u\n", mai.memoryTypeIndex);
    VkDeviceMemory mem; CK(vkAllocateMemory(dev, &mai, NULL, &mem)); CK(vkBindBufferMemory(dev, b, mem, 0)); return b;
}
int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 6) { printf("usage: vklayer SEGMM.spv SEGEL.spv GPU_ROWS LAYERS ROUNDS\n"); return 1; }
    const int R = atoi(argv[3]), L = atoi(argv[4]), rounds = atoi(argv[5]); const double pause = getenv("PAUSE_MS") ? atof(getenv("PAUSE_MS")) : 400;
    if (R < 64 || R % 64 || R > 1024 || L < 1 || L > 64) DIE("bad arguments");
    setenv("GGML_PHONE_SHARE_PUBLISH", "1", 1); setenv("GGML_HEXAGON_OPFUSION", "0", 1);
    ggml_backend_load_all(); be = ggml_backend_dev_init(ggml_backend_dev_by_name("HTP0"), NULL); if (!be) DIE("no NPU backend");
    void * hx = dlopen("libggml-hexagon.so", RTLD_NOW);
    lookup = hx ? (bool (*)(const char *, int *, void **, size_t *, uint64_t *, size_t *)) dlsym(hx, "ggml_hexagon_shared_tensor_lookup") : NULL;
    if (!lookup) DIE("this NPU backend build has no buffer publishing");
    struct ggml_init_params ip = { (size_t) 64 << 20, NULL, true }; ctx = ggml_init(ip);
    const size_t xb = (size_t) MP * D * 4, tb = (size_t) 2 * MP * TW * 2 + (1 << 18), sb = (size_t) R * SEG_S * 2, fb = (size_t) R * SEG_F * 4;
    S = mk(xb + 2 * tb + (size_t) MP * D * 2 + sb + fb + 65536); N = mk(2 * xb + (size_t) MP * (2 * D + H) * 2 + wn * 2 + (wn - ck) * 2 + 262144);
    z.f = take(&S, 4096); z.xa = take(&S, xb); z.a = take(&S, xb / 2); z.t[0] = take(&S, tb); z.t[1] = take(&S, tb); uint16_t * scr = take(&S, sb); float * fscr = take(&S, fb);
    z.xb = take(&N, xb); z.xc = take(&N, xb); z.q2 = take(&N, xb / 2); z.c = take(&N, xb / 2); z.h = take(&N, (size_t) MP * H * 2);
    flags = named("hand.weight", GGML_TYPE_F32, 32, 32, &S, z.f);
    vk_exts[vk_n_exts++] = "VK_KHR_external_memory_fd"; vk_exts[vk_n_exts++] = "VK_EXT_external_memory_dma_buf";
    uint32_t qi; queue = vk_open(&qi);
    char * fbase; VkBuffer bs = import("hand.weight", &S, &fbase);
    const char * tl = getenv("TILED");   // that shader reads the NPU's own weights: one copy for both

    // the same weights twice: in rows for the GPU, in tiles for the NPU
    srand(3);
    uint16_t * gw = malloc(wn * 2), * tw = malloc((size_t) D * H * 2);
    const size_t off[7] = { wo, wxq, wxo, wup, wdn, wqkv, ck }; const int kk[6] = { D, D, D, D, H, D }, nn[6] = { D, D, D, H, D, TW };
    for (int i = 0; i < 6; i++) {
        const int K = kk[i], n = nn[i]; const float sc = (float) (1 / sqrt((double) K)); uint16_t * w = gw + off[i];
        for (size_t j = 0; j < (size_t) K * n; j++) w[j] = f2hr(rnd() * sc);
        for (int c = 0; c < n; c++) for (int k = 0; k < K; k++) tw[((size_t) (c / 32) * (K / 32) + k / 32) * 1024 + k % 32 / 2 * 64 + c % 32 * 2 + k % 2] = w[(size_t) k * n + c];
        void * wp = take(&N, (size_t) K * n * 2); W[i] = i ? at(GGML_TYPE_F16, K, n, 0, N.b, wp) : named("w0.weight", GGML_TYPE_F16, K, n, &N, wp); ggml_backend_tensor_set(W[i], tw, 0, (size_t) K * n * 2);
    }
    ckn = at(GGML_TYPE_F16, D, 288, 0, N.b, take(&N, (size_t) D * 288 * 2)); cvn = at(GGML_TYPE_F16, D, 288, 0, N.b, take(&N, (size_t) D * 288 * 2));
    memset(gw + ck, 0, (wn - ck) * 2);
    for (int kv = 0; kv < 2; kv++) {
        memset(tw, 0, (size_t) D * 288 * 2);
        for (int r = 0; r < KEYS; r++) for (int c = 0; c < D; c++) {
            const uint16_t x = f2hr(rnd()); const size_t hh = (size_t) c / DH, i = (size_t) c % DH;
            if (kv) { gw[cv + (hh * KA + (size_t) r) * DH + i] = x; tw[tix((size_t) r, (size_t) c, D)] = x; } else { gw[ck + (hh * DH + i) * KP + (size_t) r] = x; tw[tixt((size_t) r, (size_t) c, D)] = x; }
        }
        ggml_backend_tensor_set(kv ? cvn : ckn, tw, 0, (size_t) D * 288 * 2);
    }
    VkBuffer bw; char * wbase;
    const int own = getenv("OWN") != NULL;   // with TILED: the same order, but in a buffer of the GPU's own
    if (tl && !own) {   // the GPU's offsets point into the NPU's weights; only the cross keys and values have a copy in the GPU's order
        bw = import("w0.weight", &N, &wbase); uint16_t * x = take(&N, (wn - ck) * 2); struct ggml_tensor * xt = at(GGML_TYPE_F16, (int64_t) (wn - ck), 1, 0, N.b, x);
        size_t * o[6] = { &wo, &wxq, &wxo, &wup, &wdn, &wqkv }; uint16_t * g = malloc(wn * 2); seg_weights(g, gw, 1); ggml_backend_tensor_set(xt, g + ck, 0, (wn - ck) * 2); free(g);
        for (int i = 0; i < 6; i++) *o[i] = (size_t) ((char *) W[i]->data - wbase) / 2;
        const size_t nk = cv - ck; ck = (size_t) ((char *) x - wbase) / 2; cv = ck + nk;
    } else { void * p; bw = mkbuf((VkDeviceSize) wn * 2, &p); seg_weights(p, gw, tl != NULL); }
    printf("VKLAYER weights: %s\n", tl && !own ? "one copy, the NPU's" : "a second copy for the GPU, 85 MB per layer");
    // start state: residual, both q, k, v blocks (cached frame + this one)
    float * x0 = malloc(xb); uint16_t * t0 = malloc(tb);
    for (size_t i = 0; i < (size_t) MP * D; i++) x0[i] = i < (size_t) M * D ? 2 * rnd() : 0;
    for (size_t i = 0; i < tb / 2; i++) t0[i] = f2hr(rnd());
    struct ggml_tensor * tx = at(GGML_TYPE_F32, D, MP, 0, S.b, z.xa), * tt[2]; for (int i = 0; i < 2; i++) tt[i] = at(GGML_TYPE_F16, TW, 2 * MP, 0, S.b, z.t[i]);
#define RESET() do { ggml_backend_tensor_set(tx, x0, 0, xb); for (int i_ = 0; i_ < 2; i_++) ggml_backend_tensor_set(tt[i_], t0, 0, (size_t) 2 * MP * TW * 2); } while (0)

    seg_setup(argv[1], tl, argv[2], bs, bw, bs);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qi }; VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2 }; CK(vkAllocateCommandBuffers(dev, &cai, cmd));
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; CK(vkCreateFence(dev, &fi, NULL, &fence));
    const size_t mn = (size_t) (MP - R);
#define OFF(p, w) ((uint32_t) (((char *) (p) - fbase) / (w)))
    for (int i = 0; i < 2; i++) {
        const seg_at a = { OFF(z.a + mn * D, 2), OFF(z.xa + mn * D, 4), OFF(z.t[!i] + ((size_t) MP + mn) * TW, 2), OFF(scr, 2), OFF(fscr, 4) };
        seg_record(cmd[i], (uint32_t) R, a);
    }
    struct ggml_cgraph * ga = graph(L, 0), * gb = graph(L, R);
    RESET(); pass(ga, L, 0); RESET(); for (int i = 0; i < 4; i++) gpu(i); RESET(); pass(gb, L, 1);   // first uses
    int bad = 0;
    if (!getenv("VKL_CHECK") || atoi(getenv("VKL_CHECK"))) {
        float * xr[3]; uint16_t * tr[3]; const size_t tn = (size_t) MP * TW;
        for (int i = 0; i < 3; i++) {   // A, B, B
            xr[i] = malloc(xb); tr[i] = malloc(tn * 2); RESET(); pass(i ? gb : ga, L, i > 0);
            ggml_backend_tensor_get(tx, xr[i], 0, xb); ggml_backend_tensor_get(tt[L & 1], tr[i], tn * 2, tn * 2);
        }
        for (int part = 0; part < 2; part++) {
            double e[2][2] = { { 0 } }; const size_t r0 = part ? mn : 0, r1 = part ? M : mn;
            for (size_t r = r0; r < r1; r++) {
                for (size_t c = 0; c < D; c++) { const double p = xr[0][r * D + c], d = xr[1][r * D + c] - p; e[0][0] += d * d; e[0][1] += p * p; }
                for (size_t c = 0; c < TW; c++) { const size_t i = c / D == 1 ? tixt(r, c, TW) : tix(r, c, TW); const double p = h2f(tr[0][i]), d = h2f(tr[1][i]) - p; e[1][0] += d * d; e[1][1] += p * p; }
            }
            const double ex = dist(e[0]), et = dist(e[1]); if (!(ex < 1e-2 && et < 2e-2)) bad = 1;
            printf("VKLAYER check after %d layers, %s rows: shared against NPU alone: residual %.2e, q k v %.2e\n", L, part ? "the GPU's" : "the NPU's", ex, et);
        }
        int same = !memcmp(xr[1], xr[2], (size_t) M * D * 4);
        for (size_t r = 0; same && r < M; r++) for (size_t c = 0; c < TW; c++) { const size_t i = c / D == 1 ? tixt(r, c, TW) : tix(r, c, TW); if (tr[1][i] != tr[2][i]) { same = 0; break; } }
        printf("VKLAYER check shared run twice: %s -> %s\n", same ? "same bits" : "DIFFERENT", bad || !same ? "FAIL" : "PASS"); bad |= !same;
    }
    const char * only = getenv("ONLY");   // a or b: just that side (back-to-back runs)
    static double ta[1024], tb_[1024], tg[4096]; int ng = 0, nr = 0;
    for (int i = 0; i < 12; i++) { gpu(0); stamps(); } stages("alone");
    for (int r = 0; r < rounds && r < 1024; r++, nr++) {
        if (!only || *only == 'a') {
            usleep((useconds_t) (pause * 1000)); ta[r] = pass(ga, L, 0);
        }
        if (!only || *only == 'b') {
            usleep((useconds_t) (pause * 1000)); if (pause > 0) { gpu(0); gpu(1); }   // two warm-up jobs: a real run never lets the GPU idle
            tb_[r] = pass(gb, L, 1);
            for (int l = 0; l < L && ng < 4096; l++) tg[ng++] = t_done[l] - t_sig[l];
        }
        printf("TRIAL %d: ms per layer: NPU alone %.3f, shared %.3f\n", r, ta[r], tb_[r]);
    }
    if (n_sg) stages("next to the NPU");
    qsort(ta, (size_t) nr, 8, cmpd); qsort(tb_, (size_t) nr, 8, cmpd); qsort(tg, (size_t) ng, 8, cmpd);
    if (nr && !only) printf("VKLAYER GPU rows %d, %d layers, %d rounds: median ms per layer: NPU alone %.3f, shared %.3f (%+.1f %%); GPU signal -> done median %.2f, 90 %% %.2f\n", R, L, nr, ta[nr / 2], tb_[nr / 2], 100 * (tb_[nr / 2] / ta[nr / 2] - 1), tg[ng / 2], tg[ng * 9 / 10]);
    return bad;
}

// vkmm.c: times a matrix product on the phone GPU through VK_KHR_cooperative_matrix (mm.comp) and checks it against
// the CPU in double on sampled outputs. Stand-alone (no backend code).
// usage: vkmm SPV NT ROWS K N [REPS]     NT = tile width the shader was built with; ROWS is padded to 64, N must be a
//                                         multiple of NT, K of 16
//        vkmm loop SECONDS PERIOD_US SPV NT ROWS K N STOPFILE   one product per period next to an NPU run
// env VK_FFN=elt.spv: the whole feed-forward pair for these rows in one submit: up (K -> N), GELU, down (N -> K), f32
//        residual add; checked against the CPU in double on sampled rows (the integer self-check does not apply)
// env VK_ROWS / VK_COLS: tiles per dispatch; VK_SWAP: shader built with -DSWAP; VK_PER: vec4 per invocation in elt.comp
// Self-check: a product of exactly representable values (small integers) must match the CPU bit for bit.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { printf("VKMM failed %d: %s\n", (int) r_, #x); exit(2); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static uint16_t f2hr(float f) {  // round to nearest, normal range
    if (fabsf(f) < 6.2e-5f) return 0;
    int e; const float m = frexpf(fabsf(f), &e); int q = (int) lrintf(m * 2048);
    if (q == 2048) { q = 1024; e++; }
    return (uint16_t) ((f < 0 ? 0x8000 : 0) | ((e - 1 + 15) << 10) | (q & 0x3ff));
}
static float h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 0x3ff; const float s = (h & 0x8000) ? -1.0f : 1.0f;
    return e == 0 ? s * ldexpf((float) m, -24) : s * ldexpf((float) (m | 0x400), e - 25);
}
static int cmpd(const void * a, const void * b) { const double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }

static VkDevice dev; static VkPhysicalDevice pd;
static VkBuffer mkbuf(VkDeviceSize sz, void ** map) {
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VkBuffer b; CK(vkCreateBuffer(dev, &bi, NULL, &b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    int best = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags, need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((mr.memoryTypeBits >> i & 1) && (f & need) == need && (best < 0 || (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))) best = (int) i;
    }
    if (best < 0) { printf("VKMM no host-visible memory type\n"); exit(2); }
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = (uint32_t) best };
    VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, NULL, &m)); CK(vkBindBufferMemory(dev, b, m, 0)); CK(vkMapMemory(dev, m, 0, sz, 0, map));
    return b;
}
// dispatches of one product: its tiles in pieces of cy x cx
static uint32_t mm_cmd(VkCommandBuffer cb, VkPipelineLayout pl, uint32_t K, uint32_t N, uint32_t ty_n, uint32_t tx_n, uint32_t cy, uint32_t cx, int swap) {
    uint32_t n_disp = 0;
    for (uint32_t x0 = 0; x0 < tx_n; x0 += cx) {
        for (uint32_t y0 = 0; y0 < ty_n; y0 += cy) {
            const uint32_t pc[4] = { K, N, y0, x0 }, ny = ty_n - y0 < cy ? ty_n - y0 : cy, nx = tx_n - x0 < cx ? tx_n - x0 : cx;
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, swap ? ny : nx, swap ? nx : ny, 1); n_disp++;
        }
    }
    return n_disp;
}
static VkPipeline mkpipe(const char * path, VkPipelineLayout pl, VkPipelineShaderStageCreateFlags fl) {
    FILE * f = fopen(path, "rb"); if (!f) { printf("VKMM cannot open %s\n", path); exit(1); }
    static uint32_t spv[1 << 16]; const size_t spv_n = fread(spv, 1, sizeof(spv), f); fclose(f);
    VkShaderModuleCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_n, .pCode = spv };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &smi, NULL, &sm));
    VkComputePipelineCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .flags = fl, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" } };
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe));
    return pipe;
}
int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const int loop = argc > 1 && !strcmp(argv[1], "loop"), ao = loop ? 3 : 0;
    if (argc < 6 + ao) { printf("usage: vkmm SPV NT ROWS K N [REPS] | vkmm loop SECONDS PERIOD_US SPV NT ROWS K N STOPFILE\n"); return 1; }
    argv += ao; argc -= ao;
    const uint32_t NT = (uint32_t) atoi(argv[2]), rows = (uint32_t) atoi(argv[3]), K = (uint32_t) atoi(argv[4]), N = (uint32_t) atoi(argv[5]);
    const int reps = !loop && argc > 6 ? atoi(argv[6]) : 6;
    const uint32_t R = (rows + 63) / 64 * 64;
    if (K % 16 || N % NT || !rows) { printf("VKMM bad shape\n"); return 1; }

    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vkmm", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 1; vkEnumeratePhysicalDevices(inst, &n, &pd); if (n < 1) { printf("VKMM no device\n"); return 1; }
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, NULL);
    VkQueueFamilyProperties qf[16]; if (qn > 16) qn = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf);
    uint32_t qi = 0; while (qi < qn && !(qf[qi].queueFlags & VK_QUEUE_COMPUTE_BIT)) qi++;
    if (qi == qn) { printf("VKMM no compute queue\n"); return 1; }
    // every feature the driver has (the chain is filled by the query and handed back unchanged)
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &cf };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f11 };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f13 };
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!cf.cooperativeMatrix || !f12.shaderFloat16 || !f11.storageBuffer16BitAccess || !f13.computeFullSubgroups) {
        printf("VKMM missing feature: coop %u f16 %u storage16 %u fullsubgroups %u\n", cf.cooperativeMatrix, f12.shaderFloat16, f11.storageBuffer16BitAccess, f13.computeFullSubgroups);
        return 1;
    }
    cf.cooperativeMatrixRobustBufferAccess = 0; f2.features.robustBufferAccess = 0;
    const float prio = 1.0f; const char * exts[] = { "VK_KHR_cooperative_matrix" };
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qi, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .enabledExtensionCount = 1, .ppEnabledExtensionNames = exts };
    CK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qi, 0, &q);

    uint16_t * A, * B, * C; void * m;
    const VkDeviceSize sa = (VkDeviceSize) R * K * 2, sb = (VkDeviceSize) K * N * 2, sc = (VkDeviceSize) R * N * 2;
    VkBuffer ba = mkbuf(sa, &m); A = m; VkBuffer bb = mkbuf(sb, &m); B = m; VkBuffer bc = mkbuf(sc, &m); C = m;
    const char * ffn = getenv("VK_FFN");   // then also: down weights D [N][K], product E [rows][K], f32 residual in / out
    uint16_t * D = NULL; float * Fi = NULL, * Fo = NULL; VkBuffer bd = ba, be = ba, bf = ba, bg = ba; const VkDeviceSize sf = (VkDeviceSize) R * K * 4;
    if (ffn) { bd = mkbuf(sb, &m); D = m; be = mkbuf(sa, &m); bf = mkbuf(sf, &m); Fi = m; bg = mkbuf(sf, &m); Fo = m; }

    VkDescriptorSetLayoutBinding lb[3];
    for (int i = 0; i < 3; i++) lb[i] = (VkDescriptorSetLayoutBinding) { .binding = (uint32_t) i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = lb };
    VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    const double tc0 = now();
    VkPipeline pipe = mkpipe(argv[1], pl, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT), pipe2 = ffn ? mkpipe(ffn, pl, 0) : pipe;
    const double t_pipe = now() - tc0;
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 4, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetLayout dls[4] = { dl, dl, dl, dl };
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 4, .pSetLayouts = dls };
    VkDescriptorSet dss[4]; CK(vkAllocateDescriptorSets(dev, &dai, dss));
    // sets: up product (A, B -> C), down product (C, D -> E), GELU on C, residual (E + Fi -> Fo)
    VkDescriptorBufferInfo dbi[12] = { { ba, 0, sa }, { bb, 0, sb }, { bc, 0, sc }, { bc, 0, sc }, { bd, 0, sb }, { be, 0, sa },
                                       { bc, 0, sc }, { bf, 0, VK_WHOLE_SIZE }, { bg, 0, VK_WHOLE_SIZE }, { be, 0, sa }, { bf, 0, VK_WHOLE_SIZE }, { bg, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[12];
    for (int i = 0; i < 12; i++) wr[i] = (VkWriteDescriptorSet) { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dss[i / 3], .dstBinding = (uint32_t) (i % 3), .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[i] };
    vkUpdateDescriptorSets(dev, 12, wr, 0, NULL);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qi };
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    // env VK_ROWS / VK_COLS: tiles per dispatch (default: everything in one); env VK_SWAP: the shader was built with -DSWAP
    const uint32_t ty_n = R / 64, tx_n = N / NT, swap = getenv("VK_SWAP") != NULL;
    const uint32_t cy = getenv("VK_ROWS") ? (uint32_t) atoi(getenv("VK_ROWS")) : ty_n, cx = getenv("VK_COLS") ? (uint32_t) atoi(getenv("VK_COLS")) : tx_n;
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bgi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dss[0], 0, NULL);
    uint32_t n_disp = mm_cmd(cb, pl, K, N, ty_n, tx_n, cy, cx, (int) swap);
    if (ffn) {
        const uint32_t per = getenv("VK_PER") ? (uint32_t) atoi(getenv("VK_PER")) : 4;
        const uint32_t e1[4] = { 0, R * N / 4, per, 0 }, e2[4] = { 1, R * K / 4, per, 0 };
        VkMemoryBarrier mbar = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
#define STAGE(p_, set_) do { vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbar, 0, NULL, 0, NULL); \
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dss[set_], 0, NULL); } while (0)
        STAGE(pipe2, 2); vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, e1); vkCmdDispatch(cb, (e1[1] / per + 63) / 64, 1, 1);
        STAGE(pipe, 1); n_disp += mm_cmd(cb, pl, N, K, ty_n, K / NT, cy, K / NT, (int) swap);
        STAGE(pipe2, 3); vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, e2); vkCmdDispatch(cb, (e2[1] / per + 63) / 64, 1, 1);
        n_disp += 2;
    }
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
#define RUN() do { CK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CK(vkQueueWaitIdle(q)); } while (0)

    // self-check: small integers, every partial sum exact in fp16 (|sum| <= 2048): bit for bit against the CPU
    srand(3);
    for (size_t i = 0; i < (size_t) R * K; i++) A[i] = f2hr((float) (rand() % 3 - 1));
    for (size_t i = 0; i < (size_t) K * N; i++) B[i] = f2hr((float) (rand() % 3 - 1));
    memset(C, 0xff, sc); if (!ffn) RUN();
    long bad = 0, seen = 0;
    for (int s = 0; s < 4000 && !ffn; s++) {
        const uint32_t r = (uint32_t) rand() % rows, c = (uint32_t) rand() % N; double v = 0;
        for (uint32_t k = 0; k < K; k++) v += (double) h2f(A[(size_t) r * K + k]) * h2f(B[(size_t) k * N + c]);
        if (fabs(v) <= 2048) { seen++; bad += (double) h2f(C[(size_t) r * N + c]) != v; }
    }
    if (!ffn) printf("VKMM self-check (exact integers, %ld sampled outputs): %ld wrong: %s\n", seen, bad, bad == 0 && seen > 100 ? "PASS" : "FAIL");

    for (size_t i = 0; i < (size_t) R * K; i++) A[i] = i / K < rows ? f2hr((float) (rand() / (double) RAND_MAX * 2 - 1)) : 0;
    for (size_t i = 0; i < (size_t) K * N; i++) B[i] = f2hr((float) ((rand() / (double) RAND_MAX * 2 - 1) / sqrt((double) K)));
    double ffn_err = 0;
    if (ffn) {  // the pair against the CPU in double on 4 rows; this is the check of this mode
        if (K % NT) { printf("VKMM bad shape\n"); return 1; }
        for (size_t i = 0; i < (size_t) K * N; i++) D[i] = f2hr((float) ((rand() / (double) RAND_MAX * 2 - 1) / sqrt((double) N)));
        for (size_t i = 0; i < (size_t) R * K; i++) Fi[i] = (float) (rand() / (double) RAND_MAX * 2 - 1);
        RUN();
        double num = 0, den = 0; double * hid = malloc(N * sizeof(double));
        for (int s = 0; s < 4; s++) {
            const uint32_t r = (uint32_t) rand() % rows;
            for (uint32_t j = 0; j < N; j++) {
                double v = 0; for (uint32_t k = 0; k < K; k++) v += (double) h2f(A[(size_t) r * K + k]) * h2f(B[(size_t) k * N + j]);
                hid[j] = 0.5 * v * (1.0 + tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
            }
            for (uint32_t c = 0; c < K; c++) {
                double y = 0; for (uint32_t j = 0; j < N; j++) y += hid[j] * h2f(D[(size_t) j * K + c]);
                const double d = ((double) Fo[(size_t) r * K + c] - Fi[(size_t) r * K + c]) - y; num += d * d; den += y * y;
            }
        }
        ffn_err = sqrt(num / den); seen = 1000; bad = !(ffn_err < 3e-2);
        printf("VKMM feed-forward pair against the CPU (4 rows): error %.2e: %s\n", ffn_err, bad ? "FAIL" : "PASS");
    }
    if (loop) {
        // argv was moved past "loop SECONDS PERIOD_US"
        const double secs = atof(argv[-1]), period = atof(argv[0]) / 1e3; const char * stop = argc > 6 ? argv[6] : "";
        enum { CAP = 65536 }; static double h[CAP]; int cnt = 0, late = 0;
        printf("READY vkmm loop rows %u K %u N %u period %.3f ms self-check %s\n", rows, K, N, period, bad == 0 && seen > 100 ? "PASS" : "FAIL");
        const double t_start = now(); double next = t_start;
        while (now() - t_start < secs * 1e3 && (cnt & 15 || access(stop, F_OK) != 0)) {
            while (now() < next) { }
            const double t0 = now(); RUN(); if (cnt < CAP) h[cnt] = now() - t0;
            cnt++; next += period; if (now() > next) { late++; next = now(); }
        }
        const int m = cnt < CAP ? cnt : CAP; qsort(h, m, sizeof(double), cmpd);
        printf("LOOP vk %srows %u K %u N %u period %.3f ms: %d products in %.1f s, %d started late; submit -> done median %.3f ms, 90 %% %.3f, 99 %% %.3f\n", ffn ? "feed-forward pair " : "", rows, K, N, period, cnt,
               (now() - t_start) / 1e3, late, h[m / 2], h[m * 9 / 10], h[m * 99 / 100]);
        return 0;
    }
    double t[64]; int nr = 0;
    for (int r = 0; r < reps && r < 64; r++) { const double t0 = now(); RUN(); t[nr++] = now() - t0; }
    double num = 0, den = 1e-30;
    for (int s = 0; s < 4000 && !ffn; s++) {
        const uint32_t r = (uint32_t) rand() % rows, c = (uint32_t) rand() % N; double v = 0;
        for (uint32_t k = 0; k < K; k++) v += (double) h2f(A[(size_t) r * K + k]) * h2f(B[(size_t) k * N + c]);
        const double d = h2f(C[(size_t) r * N + c]) - v; num += d * d; den += v * v;
    }
    if (ffn) { num = ffn_err * ffn_err; den = 1; }
    qsort(t, nr, sizeof(double), cmpd);
    const double fl = (ffn ? 4.0 : 2.0) * R * K * N;
    printf("VKMM %stile 64x%u rows %u (padded %u) K %u N %u, %u dispatches%s: best %.3f ms = %.2f TFLOP/s, median %.3f ms = %.2f; error %.2e; pipeline build %.0f ms\n", ffn ? "feed-forward pair, " : "", NT, rows, R, K, N, n_disp, swap ? " (rows first)" : "",
           t[0], fl / t[0] / 1e9, t[nr / 2], fl / t[nr / 2] / 1e9, sqrt(num / den), t_pipe);
    return bad != 0;
}

// vkconvw.c: times convw.comp (a causal 3 x 3 x 3 convolution, two output pictures, a third of the products) on the phone GPU and checks sampled outputs
// against the direct convolution in double. usage: vkconvw PREFIX C N W H [REPS]    shaders PREFIX0.spv .. PREFIX2.spv
// env ROWS: rows of a stripe (default 8), CHIP=0: the memory between the stages in DRAM, not on chip, STAGES: leaves stages out (bit mask, timing only); SECS, STOP, GATE: run_timed
#include "vkutil.h"
static uint32_t rs = 1; static float rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return (float) (rs >> 8) / (1 << 23) - 1; }
typedef struct { uint32_t W, H, C, N, R, y0, om; float sc; } pc_t;
int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 6) { printf("usage: vkconvw PREFIX C N W H [REPS]\n"); return 1; }
    const uint32_t C = atoi(argv[2]), N = atoi(argv[3]), W = atoi(argv[4]), H = atoi(argv[5]), R = getenv("ROWS") ? atoi(getenv("ROWS")) : 8, only = getenv("STAGES") ? atoi(getenv("STAGES")) : 7;
    const int reps = argc > 6 ? atoi(argv[6]) : 12, chip = !getenv("CHIP") || atoi(getenv("CHIP"));
    if (C % 32 || N % 32 || N < 64 || W % 4 || !H || !R || R * W % 256) { printf("VKCONVW bad shape\n"); return 1; }
    float sc = 1; while (sc * sc < 27 * C) sc *= 2;  // weights up to about 1
    if (chip) VK_CHIP();
    uint32_t qi; VkQueue q = vk_open(&qi);
    const size_t pic = (size_t) H * W * C, opic = (size_t) H * W * N, nw = (size_t) 72 * C * N, um = (size_t) 24 * (R + 2) * (W / 4) * C, mm = (size_t) 24 * R * (W / 4) * N;
    void * m[3], * cm; const VkDeviceSize sz[3] = { 4 * pic * 2, nw * 2, 2 * opic * 2 }; VkBuffer buf[5]; for (int i = 0; i < 3; i++) buf[i] = mkbuf(sz[i], &m[i]);
    buf[3] = buf[4] = chip ? mkchip((um + mm) * 2) : mkbuf((um + mm) * 2, &cm);
    uint16_t * A = m[0], * B = m[1], * O = m[2];
    VkDescriptorSetLayoutBinding lb[5]; VkDescriptorBufferInfo bi[5]; VkWriteDescriptorSet wr[5];
    for (uint32_t i = 0; i < 5; i++) lb[i] = (VkDescriptorSetLayoutBinding) { .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 5, .pBindings = lb }; VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_t) };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    VkPipeline pipe[3]; for (int i = 0; i < 3; i++) { char f[256]; snprintf(f, sizeof(f), "%s%d.spv", argv[1], i); pipe[i] = mkpipe(f, pl, i == 1 ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0); }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 }; VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp)); VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dl };
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
    for (uint32_t i = 0; i < 5; i++) {
        bi[i] = (VkDescriptorBufferInfo) { buf[i], 0, VK_WHOLE_SIZE };
        wr[i] = (VkWriteDescriptorSet) { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i] };
    }
    vkUpdateDescriptorSets(dev, 5, wr, 0, NULL);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qi }; VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 }; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cb, &bgi));
    if (chip) vk_chip_on(cb);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    const VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    for (uint32_t y = 0; y < H; y += R) {
        const pc_t pc = { W, H, C, N, R, y, (uint32_t) (um / 4), 1 / sc }; const uint32_t g[3][3] = { { C / 32, W / 32, R + 2 }, { 24, (N + 63) / 64, R * (W / 4) / 64 }, { N / 32, W / 32, R } };
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        for (int i = 0; i < 3; i++) if (only >> i & 1) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[i]); vkCmdDispatch(cb, g[i][0], g[i][1], g[i][2]);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        }
    }
    CK(vkEndCommandBuffer(cb));

    for (size_t i = 0; i < 4 * pic; i++) A[i] = f2hr(rnd());
    float * D = malloc((size_t) 27 * C * N * 4); for (size_t i = 0; i < (size_t) 27 * C * N; i++) D[i] = rnd() / sqrtf(27.0f * C);  // direct weights [t][dy][dx][C][N]
    static const double GT[4][3] = { { 1, 0, 0 }, { .5, .5, .5 }, { .5, -.5, .5 }, { 0, 0, 1 } };
    static const double GR[6][3] = { { .25, 0, 0 }, { -1 / 6., -1 / 6., -1 / 6. }, { -1 / 6., 1 / 6., -1 / 6. }, { 1 / 24., 1 / 12., 1 / 6. }, { 1 / 24., -1 / 12., 1 / 6. }, { 0, 0, 1 } };
    for (uint32_t tp = 0; tp < 4; tp++) for (uint32_t rp = 0; rp < 6; rp++) for (uint32_t dy = 0; dy < 3; dy++) for (uint32_t c = 0; c < C; c++) for (uint32_t n = 0; n < N; n++) {
        double v = 0; for (int t = 0; t < 3; t++) for (int d = 0; d < 3; d++) v += GT[tp][t] * GR[rp][d] * D[((size_t) ((t * 3 + dy) * 3 + d) * C + c) * N + n];
        B[(((size_t) (tp * 6 + rp) * 3 + dy) * C + c) * N + n] = f2hr((float) v * sc);
    }
    static double tm[4096]; const int nr = run_timed(q, cb, reps, tm);
    double num = 0, den = 1e-30;
    for (int s = 0; s < 3000; s++) {  // a third of the samples on the border pixels
        const uint32_t e = s % 3 ? 4 : (uint32_t) s / 3 % 4, n = (uint32_t) rand() % N, x = e == 0 ? 0 : e == 1 ? W - 1 : (uint32_t) rand() % W, y = e == 2 ? 0 : e == 3 ? H - 1 : (uint32_t) rand() % H, k = s & 1;
        double v = 0;
        for (uint32_t t = 0; t < 3; t++) for (uint32_t dy = 0; dy < 3; dy++) for (uint32_t d = 0; d < 3; d++) if (y + dy >= 1 && y + dy <= H && x + d >= 1 && x + d <= W) for (uint32_t c = 0; c < C; c++)
            v += (double) h2f(A[(t + k) * pic + ((size_t) (y + dy - 1) * W + x + d - 1) * C + c]) * D[((size_t) ((t * 3 + dy) * 3 + d) * C + c) * N + n];
        const double g = h2f(O[k * opic + ((size_t) y * W + x) * N + n]) - v; num += g * g; den += v * v;
    }
    const double err = sqrt(num / den); qsort(tm, nr, sizeof(double), cmpd);
    printf("VKCONVW c %u n %u %u x %u rows %u %s: median %.3f ms per picture, best %.3f; error %.2e %s\n", C, N, H, W, R, chip ? "on chip" : "in DRAM", tm[nr / 2] / 2, tm[0] / 2, err, only != 7 ? "-" : err < 3e-2 ? "OK" : "FAIL");
    return only == 7 && !(err < 3e-2);
}

// vkconv.c: times conv.comp on the phone GPU on one decoder convolution and checks sampled outputs against the CPU in double.
// usage: vkconv SPV NT C N W H T [REPS]    env ROWS: picture rows per dispatch (default all), COLS_FIRST: shader built with it
#include "vkutil.h"
int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 8) { printf("usage: vkconv SPV NT C N W H T [REPS]\n"); return 1; }
    const uint32_t NT = atoi(argv[2]), C = atoi(argv[3]), N = atoi(argv[4]), W = atoi(argv[5]), H = atoi(argv[6]), T = atoi(argv[7]), K = T * 9 * C;
    const int reps = argc > 8 ? atoi(argv[8]) : 12; const uint32_t step = getenv("ROWS") ? (uint32_t) atoi(getenv("ROWS")) : H;
    if (C % 16 || N % NT || W < 64 || !H || (T != 1 && T != 3) || !step) { printf("VKCONV bad shape\n"); return 1; }
    uint32_t qi; VkQueue q = vk_open(&qi);
    const VkDeviceSize sz[3] = { (VkDeviceSize) T * (H + 2) * (W + 2) * C * 2, (VkDeviceSize) K * N * 2, (VkDeviceSize) H * W * N * 2 };
    uint16_t * M[3]; VkBuffer buf[3]; for (int i = 0; i < 3; i++) { void * m; buf[i] = mkbuf(sz[i], &m); M[i] = m; }
    uint16_t * A = M[0], * B = M[1], * O = M[2];

    VkDescriptorSetLayoutBinding lb[3]; VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet wr[3];
    for (uint32_t i = 0; i < 3; i++) lb[i] = (VkDescriptorSetLayoutBinding) { .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = lb };
    VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 24 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    VkPipeline pipe = mkpipe(argv[1], pl, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT);
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dl };
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
    for (uint32_t i = 0; i < 3; i++) {
        bi[i] = (VkDescriptorBufferInfo) { buf[i], 0, VK_WHOLE_SIZE };
        wr[i] = (VkWriteDescriptorSet) { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i] };
    }
    vkUpdateDescriptorSets(dev, 3, wr, 0, NULL);
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qi };
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cb, &bgi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    for (uint32_t y = 0; y < H; y += step) {
        const uint32_t pc[6] = { W, H, C, N, T, y }, ny = H - y < step ? H - y : step, nx = (W + 63) / 64;
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, pc);
        if (getenv("COLS_FIRST")) vkCmdDispatch(cb, N / NT, nx, ny); else vkCmdDispatch(cb, nx, N / NT, ny);
    }
    CK(vkEndCommandBuffer(cb));

    srand(5);   // pictures in [-1, 1) inside a zero border, weights scaled so that outputs are about 0.3
    for (uint32_t t = 0; t < T; t++) for (uint32_t y = 0; y < H + 2; y++) for (uint32_t x = 0; x < W + 2; x++) for (uint32_t c = 0; c < C; c++)
        A[((size_t) (t * (H + 2) + y) * (W + 2) + x) * C + c] = !x || !y || x > W || y > H ? 0 : f2hr((float) (rand() / (double) RAND_MAX * 2 - 1));
    for (size_t i = 0; i < (size_t) K * N; i++) B[i] = f2hr((float) ((rand() / (double) RAND_MAX * 2 - 1) / sqrt((double) K)));
    memset(O, 0xff, sz[2]);
    double tm[64]; int nr = 0;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    for (int r = 0; r < reps && r < 64; r++) { const double t0 = now(); CK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CK(vkQueueWaitIdle(q)); tm[nr++] = now() - t0; }
    double num = 0, den = 1e-30;
    for (int s = 0; s < 3000; s++) {   // a third of the samples on the border pixels
        const uint32_t e = s % 3 ? 4 : (uint32_t) s / 3 % 4, n = (uint32_t) rand() % N, x = e == 0 ? 0 : e == 1 ? W - 1 : (uint32_t) rand() % W, y = e == 2 ? 0 : e == 3 ? H - 1 : (uint32_t) rand() % H;
        double v = 0;
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t c = k % C, d = k / C % 9, t = k / C / 9;
            v += (double) h2f(A[((size_t) (t * (H + 2) + y + d / 3) * (W + 2) + x + d % 3) * C + c]) * h2f(B[(size_t) k * N + n]);
        }
        const double g = h2f(O[((size_t) y * W + x) * N + n]) - v; num += g * g; den += v * v;
    }
    const double err = sqrt(num / den), fl = 2.0 * K * N * W * H; qsort(tm, nr, sizeof(double), cmpd);
    printf("VKCONV c %u n %u %u x %u t %u: median %.3f ms = %.2f TFLOP/s, best %.3f ms = %.2f; error %.2e %s\n", C, N, H, W, T, tm[nr / 2], fl / tm[nr / 2] / 1e9, tm[0], fl / tm[0] / 1e9, err, err < 3e-2 ? "OK" : "FAIL");
    return !(err < 3e-2);
}

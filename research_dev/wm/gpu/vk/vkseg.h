// vkseg.h: one GPU submit for a fixed set of rows of a Matrix-Game layer, from the self-attention's output to the next
// layer's q, k, v (every step works row by row): o + residual, norm, xq, cross-attention (257 keys, 12 heads x 128), xo +
// residual, norm, up, GELU, down, residual, norm, qkv. Used by vkseg.c (alone, own buffers) and vklayer.c (with the NPU).
#include "vkutil.h"
enum { D = 1536, H = 8960, NH = 12, DH = 128, KEYS = 257, KP = 320, KA = 272 };
// value (r, c) of a matrix of width w in the NPU's tile order, and with every tile transposed (what the attention reads as K)
static size_t tix(size_t r, size_t c, size_t w) { return ((r / 32) * (w / 32) + c / 32) * 1024 + r % 32 / 2 * 64 + c % 32 * 2 + r % 2; }
static size_t tixt(size_t r, size_t c, size_t w) { return ((r / 32) * (w / 32) + c / 32) * 1024 + c % 32 / 2 * 64 + r % 32 * 2 + c % 2; }
static float rnd(void) { return (float) (rand() / (double) RAND_MAX * 2 - 1); }
static VkCommandBuffer cb; static VkPipelineLayout pl; static VkPipeline p_mm, p_mt, p_el; static VkQueryPool qp; static uint32_t nq;
static const char * qn[40]; static uint32_t kseg = 512; static int tiled;   // tiled: the six big weight matrices are in the NPU's tile order (one copy for both)
static void stamp(const char * name) { vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, nq); qn[nq++] = name; }
static void bar(void) {
    VkMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, NULL, 0, NULL);
}
// in pieces of 512 rows: more in one dispatch re-read the weights once per row tile (vkmm, VK_ROWS)
static void mm(uint32_t rows, uint32_t K, uint32_t N, uint32_t a0, uint32_t astr, uint32_t az, uint32_t b0, uint32_t bstr, uint32_t bz, uint32_t c0, uint32_t cstr, uint32_t cz, uint32_t nz, const char * name) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, tiled && nz == 1 ? p_mt : p_mm);   // the cross keys and values stay in rows
    for (uint32_t r = 0; r < rows; r += 512) {
        const uint32_t pc[11] = { K, a0 + r * astr, astr, az, b0, bstr, bz, c0 + r * cstr, cstr, cz, kseg }, n = rows - r < 512 ? rows - r : 512;
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc); vkCmdDispatch(cb, N / 64, n / 64, nz);
    }
    bar(); stamp(name);
}
static void el(uint32_t mode, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t n, uint32_t w, uint32_t gx, uint32_t gy, const char * name) {
    const uint32_t pc[9] = { mode, a, b, c, d, n, w, 0x3727c5ac, (uint32_t) tiled };  // 1e-5
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_el); vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cb, gx, gy, 1); bar(); stamp(name);
}
// (offsets in fp16 values, for one block in this order; vklayer.c points them into the NPU's weights instead)
// weights: o, xq, xo, up, down, qkv as [inputs][outputs], then the cross keys [head][128][320] and values [head][272][128]
static size_t wo = 0, wxq = (size_t) D * D, wxo = (size_t) 2 * D * D, wup = (size_t) 3 * D * D, wdn = (size_t) 3 * D * D + (size_t) D * H, wqkv = (size_t) 3 * D * D + (size_t) 2 * D * H,
                    ck = (size_t) 6 * D * D + (size_t) 2 * D * H, cv = (size_t) 6 * D * D + (size_t) 2 * D * H + (size_t) NH * DH * KP,
                    wn = (size_t) 6 * D * D + (size_t) 2 * D * H + (size_t) NH * DH * KP + (size_t) NH * KA * DH;
// where a segment finds its data, in values: fp16 input tiles, f32 residual rows (read, and written at the end), fp16
// q, k, v tiles (written, k transposed), scratch fp16 (SEG_S per row) and f32 (SEG_F per row)
typedef struct { uint32_t in, res, qkv, s, f; } seg_at;
enum { SEG_S = 6 * D + NH * KP + H + 3 * D, SEG_F = 2 * D };
// the six matrices and the cross keys / values, [K][outputs] -> the GPU's buffer: as they are, or in the NPU's tile order;
// then the cross values' columns are in the activations' order (every 32: even, odd), as xo reads them
static void seg_weights(uint16_t * g, const uint16_t * w, int tile) {
    static const int kk[6] = { D, D, D, D, H, D }, nn[6] = { D, D, D, H, D, 3 * D }; const size_t off[6] = { wo, wxq, wxo, wup, wdn, wqkv };
    if (!tile) { memcpy(g, w, wn * 2); return; }
    for (int i = 0; i < 6; i++) for (size_t c = 0; c < (size_t) nn[i]; c++) for (size_t k = 0; k < (size_t) kk[i]; k++)
        g[off[i] + (c / 32 * (size_t) (kk[i] / 32) + k / 32) * 1024 + k % 32 / 2 * 64 + c % 32 * 2 + k % 2] = w[off[i] + k * (size_t) nn[i] + c];
    memcpy(g + ck, w + ck, (cv - ck) * 2);
    for (size_t i = cv; i < wn; i += 32) for (size_t j = 0; j < 32; j++) g[i + j % 2 * 16 + j / 2] = w[i + j];
}
static VkDescriptorSet seg_ds;
static void seg_setup(const char * mm_spv, const char * mt_spv, const char * el_spv, VkBuffer bs, VkBuffer bw, VkBuffer bf) {  // bs fp16 activations, bw weights, bf f32 (may be bs)
    if (getenv("KSEG")) kseg = (uint32_t) atoi(getenv("KSEG"));
    if (!kseg || kseg % 16) { printf("VKSEG KSEG must be a multiple of 16\n"); exit(1); }
    VkDescriptorSetLayoutBinding lb[4];
    for (int i = 0; i < 4; i++) lb[i] = (VkDescriptorSetLayoutBinding) { .binding = (uint32_t) i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = lb };
    VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 44 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    p_mm = mkpipe(mm_spv, pl, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT); p_mt = mt_spv ? mkpipe(mt_spv, pl, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : p_mm; tiled = mt_spv != NULL; p_el = mkpipe(el_spv, pl, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT);
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dl };
    CK(vkAllocateDescriptorSets(dev, &dai, &seg_ds));
    VkDescriptorBufferInfo dbi[4] = { { bs, 0, VK_WHOLE_SIZE }, { bw, 0, VK_WHOLE_SIZE }, { bf, 0, VK_WHOLE_SIZE }, { bs, 0, VK_WHOLE_SIZE } }; VkWriteDescriptorSet wr[4];
    for (int i = 0; i < 4; i++) wr[i] = (VkWriteDescriptorSet) { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = seg_ds, .dstBinding = (uint32_t) i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi[i] };
    vkUpdateDescriptorSets(dev, 4, wr, 0, NULL);
    VkQueryPoolCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 40 }; CK(vkCreateQueryPool(dev, &qci, NULL, &qp));
}
static void seg_record(VkCommandBuffer c, uint32_t R, seg_at at) {
    const uint32_t sin = at.s, sno = sin + R * D, sq = sno + R * D, sp = sq + R * D, sx = sp + NH * R * KP, sy = sx + R * D, sh = sy + R * D, sk = sh + R * H, f1 = at.f, f2 = f1 + R * D;
    cb = c; nq = 0;
    VkCommandBufferBeginInfo bgi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bgi));
    vkCmdResetQueryPool(cb, qp, 0, 40);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &seg_ds, 0, NULL);
    stamp("start");
    el(4, at.in, sin, 0, D / 32, R, D, (R / 2 * (D / 32) + 63) / 64, 1, "untile input");
    mm(R, D, D, sin, D, 0, wo, D, 0, sy, D, 0, 1, "o");
    el(1, at.res, sy, f1, sno, 0, D, R, 1, "residual + norm");
    mm(R, D, D, sno, D, 0, wxq, D, 0, sq, D, 0, 1, "xq");
    mm(R, DH, KP, sq, D, DH, ck, KP, DH * KP, sp, KP, R * KP, NH, "cross scores");
    el(2, sp, 0, 0, 0, KEYS, R, R, NH, "cross softmax");
    mm(R, KA, DH, sp, KP, R * KP, cv, DH, KA * DH, sx, D, DH, NH, "cross values");
    mm(R, D, D, sx, D, 0, wxo, D, 0, sy, D, 0, 1, "xo");
    el(1, f1, sy, f2, sno, 0, D, R, 1, "residual + norm");
    mm(R, D, H, sno, D, 0, wup, H, 0, sh, H, 0, 1, "up");
    el(0, sh, 0, 0, 0, R * H, 0, (R * H / 32 + 63) / 64, 1, "GELU");
    mm(R, H, D, sh, H, 0, wdn, D, 0, sy, D, 0, 1, "down");
    el(1, f2, sy, at.res, sno, 0, D, R, 1, "residual + norm");
    mm(R, D, 3 * D, sno, D, 0, wqkv, 3 * D, 0, sk, 3 * D, 0, 1, "qkv");
    el(3, sk, at.qkv, 0, D / 32, R, 3 * D, (R / 2 * (D / 32) + 63) / 64, 1, "tile q");
    el(5, sk, at.qkv, D / 32, D / 32, R, 3 * D, (R / 32 * (D / 32) * 8 + 63) / 64, 1, "tile k");
    el(3, sk, at.qkv, 2 * D / 32, D / 32, R, 3 * D, (R / 2 * (D / 32) + 63) / 64, 1, "tile v");
    VkMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, NULL, 0, NULL);
    CK(vkEndCommandBuffer(cb));
}

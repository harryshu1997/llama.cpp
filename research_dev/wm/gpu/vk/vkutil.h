// vkutil.h: what the stand-alone Vulkan tests of this folder share: clock, fp16 conversion, a compute device with
// cooperative matrices, host-visible buffers, pipelines. Any failure prints a line and exits.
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
static VkPipeline mkpipe(const char * path, VkPipelineLayout pl, VkPipelineShaderStageCreateFlags fl) {
    FILE * f = fopen(path, "rb"); if (!f) { printf("VKMM cannot open %s\n", path); exit(1); }
    static uint32_t spv[1 << 16]; const size_t spv_n = fread(spv, 1, sizeof(spv), f); fclose(f);
    VkShaderModuleCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_n, .pCode = spv };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &smi, NULL, &sm));
    VkComputePipelineCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .flags = fl, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" } };
    VkPipeline pipe; const VkResult rc = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe);
    if (rc) { printf("VKMM the driver refused %s: %d\n", path, rc); exit(2); }
    return pipe;
}
static const char * vk_exts[8] = { "VK_KHR_cooperative_matrix" }; static uint32_t vk_n_exts = 1;  // a program may add its own before vk_open
static VkQueue vk_open(uint32_t * family) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vkmm", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 1; vkEnumeratePhysicalDevices(inst, &n, &pd); if (n < 1) { printf("VKMM no device\n"); exit(1); }
    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, NULL);
    VkQueueFamilyProperties qf[16]; if (qn > 16) qn = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf);
    uint32_t qi = 0; while (qi < qn && !(qf[qi].queueFlags & VK_QUEUE_COMPUTE_BIT)) qi++;
    if (qi == qn) { printf("VKMM no compute queue\n"); exit(1); }
    // every feature the driver has (the chain is filled by the query and handed back unchanged)
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &cf };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f11 };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f13 };
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!cf.cooperativeMatrix || !f12.shaderFloat16 || !f11.storageBuffer16BitAccess || !f13.computeFullSubgroups) {
        printf("VKMM missing feature: coop %u f16 %u storage16 %u fullsubgroups %u\n", cf.cooperativeMatrix, f12.shaderFloat16, f11.storageBuffer16BitAccess, f13.computeFullSubgroups);
        exit(1);
    }
    cf.cooperativeMatrixRobustBufferAccess = 0; f2.features.robustBufferAccess = 0;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qi, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .enabledExtensionCount = vk_n_exts, .ppEnabledExtensionNames = vk_exts };
    CK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qi, 0, &q);
    *family = qi;
    return q;
}

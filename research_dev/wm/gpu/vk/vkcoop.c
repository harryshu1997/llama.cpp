// vkcoop.c: what the phone's Vulkan driver reports for VK_KHR_cooperative_matrix (sizes, component types, scope) and
// the related features. Read-only: creates an instance, asks, exits.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static const char * ct(VkComponentTypeKHR t) {
    static const char * n[] = { "f16", "f32", "f64", "s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64" };
    return t <= VK_COMPONENT_TYPE_UINT64_KHR ? n[t] : "other";
}
int main(void) {
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vkcoop", 1, NULL, 0, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL };
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("no instance\n"); return 1; }
    uint32_t n = 1; VkPhysicalDevice pd;
    if (vkEnumeratePhysicalDevices(inst, &n, &pd) < 0 || n < 1) { printf("no device\n"); return 1; }
    VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pd, &pr);
    printf("VK device %s, api %u.%u.%u, driver %u\n", pr.deviceName, VK_API_VERSION_MAJOR(pr.apiVersion), VK_API_VERSION_MINOR(pr.apiVersion), VK_API_VERSION_PATCH(pr.apiVersion), pr.driverVersion);
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &cf };
    VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12 };
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13 };
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    printf("VK features: cooperativeMatrix %u robustBufferAccess %u, shaderFloat16 %u shaderInt8 %u storageBuffer16? (see 1.1), subgroupSizeControl %u computeFullSubgroups %u, shaderIntegerDotProduct %u\n",
           cf.cooperativeMatrix, cf.cooperativeMatrixRobustBufferAccess, f12.shaderFloat16, f12.shaderInt8, f13.subgroupSizeControl, f13.computeFullSubgroups, f13.shaderIntegerDotProduct);
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR cp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
    VkPhysicalDeviceVulkan13Properties p13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES, &cp };
    VkPhysicalDeviceVulkan11Properties p11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &p13 };
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11 };
    vkGetPhysicalDeviceProperties2(pd, &p2);
    printf("VK subgroup size %u (min %u max %u), stages 0x%x, cooperative matrix stages 0x%x, max compute work group %u x %u x %u, invocations %u\n", p11.subgroupSize,
           p13.minSubgroupSize, p13.maxSubgroupSize, p11.subgroupSupportedStages, cp.cooperativeMatrixSupportedStages, pr.limits.maxComputeWorkGroupSize[0],
           pr.limits.maxComputeWorkGroupSize[1], pr.limits.maxComputeWorkGroupSize[2], pr.limits.maxComputeWorkGroupInvocations);
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!get) { printf("VK no vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR\n"); return 0; }
    uint32_t c = 0; get(pd, &c, NULL);
    VkCooperativeMatrixPropertiesKHR * m = calloc(c ? c : 1, sizeof(*m));
    for (uint32_t i = 0; i < c; i++) m[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    get(pd, &c, m);
    printf("VK cooperative matrix configurations: %u\n", c);
    for (uint32_t i = 0; i < c; i++)
        printf("VK   M %u N %u K %u: A %s x B %s -> C %s, result %s, saturating %u, scope %s\n", m[i].MSize, m[i].NSize, m[i].KSize, ct(m[i].AType), ct(m[i].BType), ct(m[i].CType),
               ct(m[i].ResultType), m[i].saturatingAccumulation, m[i].scope == VK_SCOPE_SUBGROUP_KHR ? "subgroup" : m[i].scope == VK_SCOPE_WORKGROUP_KHR ? "workgroup" : "other");
    return 0;
}

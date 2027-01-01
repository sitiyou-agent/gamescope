#pragma once
#include "vulkan_include.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct GsPlImage {
    VkImage image;
    VkFormat format;
    uint32_t width, height;
};

bool gs_pl_init(VkInstance instance, PFN_vkGetInstanceProcAddr get_proc,
                VkPhysicalDevice physical, VkDevice device, uint32_t family,
                const VkDeviceCreateInfo *info, const char *scale,
                const char *const *paths, int count);
void gs_pl_destroy(void);

// The compositor and libplacebo submit on the same graphics+compute queue.
// Input starts in GENERAL, output is discarded. Both return in GENERAL.
bool gs_pl_render(struct GsPlImage src, struct GsPlImage dst,
                  VkSemaphore ready, VkSemaphore read_done, VkSemaphore write_done,
                  uint64_t point);

#ifdef __cplusplus
}
#endif

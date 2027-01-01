// libplacebo owns its command buffers. Gamescope owns all interop images and
// semaphores. Calls are serialized with the compositor's queue submissions.
#include "placebo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <libplacebo/vulkan.h>
#include <libplacebo/renderer.h>
#include <libplacebo/shaders/custom.h>

static pl_log log_ctx;
static pl_vulkan vk;
static pl_renderer renderer;
static struct pl_render_params params;
static const struct pl_hook **hooks;

static const struct pl_hook *load_hook(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return NULL;
    }
    const struct pl_hook *hook = NULL;
    long size = fseek(f, 0, SEEK_END) ? -1 : ftell(f);
    if (size > 0 && size <= 64 * 1024 * 1024 && !fseek(f, 0, SEEK_SET)) {
        char *text = malloc(size + 1);
        if (text && fread(text, 1, size, f) == (size_t) size) {
            text[size] = 0;
            hook = pl_mpv_user_shader_parse(vk->gpu, text, size);
        }
        free(text);
    }
    fclose(f);
    if (hook && !hook->stages)
        pl_mpv_user_shader_destroy(&hook);
    return hook;
}

void gs_pl_destroy(void)
{
    if (!vk)
        return;
    pl_gpu_finish(vk->gpu);
    pl_renderer_destroy(&renderer);
    for (int i = 0; i < params.num_hooks; i++)
        pl_mpv_user_shader_destroy(&hooks[i]);
    free(hooks);
    hooks = NULL;
    params = (struct pl_render_params) {0};
    pl_vulkan_destroy(&vk);
    pl_log_destroy(&log_ctx);
}

bool gs_pl_init(VkInstance instance, PFN_vkGetInstanceProcAddr get_proc,
                VkPhysicalDevice physical, VkDevice device, uint32_t family,
                const VkDeviceCreateInfo *info, const char *scale,
                const char *const *paths, int count)
{
    params = pl_render_fast_params;
    params.upscaler = pl_find_filter_config(scale, PL_FILTER_UPSCALING);
    params.downscaler = pl_find_filter_config(scale, PL_FILTER_DOWNSCALING);
    if (!params.upscaler || !params.downscaler) {
        fprintf(stderr, "libplacebo: invalid spatial filter '%s'\n", scale);
        return false;
    }

    log_ctx = pl_log_create(PL_API_VER, pl_log_params(
        .log_cb = pl_log_simple, .log_priv = stderr, .log_level = PL_LOG_WARN));
    vk = pl_vulkan_import(log_ctx, pl_vulkan_import_params(
        .instance = instance, .get_proc_addr = get_proc, .phys_device = physical,
        .device = device, .extensions = info->ppEnabledExtensionNames,
        .num_extensions = info->enabledExtensionCount, .features = info->pNext,
        .queue_graphics = { .index = family, .count = 1 }));
    if (!vk) {
        pl_log_destroy(&log_ctx);
        return false;
    }
    renderer = pl_renderer_create(log_ctx, vk->gpu);
    hooks = calloc(count, sizeof(*hooks));
    if (!renderer || (count && !hooks))
        goto fail;
    params.hooks = hooks;
    for (int i = 0; i < count; i++) {
        hooks[i] = load_hook(paths[i]);
        if (!hooks[i]) {
            fprintf(stderr, "libplacebo: failed to parse shader '%s'\n", paths[i]);
            goto fail;
        }
        params.num_hooks++;
        fprintf(stderr, "libplacebo: loaded %s\n", paths[i]);
    }
    fprintf(stderr, "libplacebo: SDR scaler %s, %d hook file(s)\n", scale, count);
    return true;
fail:
    gs_pl_destroy();
    return false;
}

static pl_tex wrap(struct GsPlImage image, VkImageUsageFlags usage)
{
    return pl_vulkan_wrap(vk->gpu, pl_vulkan_wrap_params(
        .image = image.image, .width = image.width, .height = image.height,
        .format = image.format, .usage = usage));
}

static struct pl_frame rgb_frame(pl_tex tex)
{
    // The opaque X11 base layer may have undefined X bits. Do not treat
    // those as alpha. Gamescope applies opacity, LUTs and output encoding.
    // Map the native memory order back to Vulkan's sampled RGB order.
    // In particular DRM XRGB8888 wraps as B8G8R8A8, not R8G8B8A8.
    const int *order = tex->params.format->sample_order;
    return (struct pl_frame) {
        .num_planes = 1,
        .planes = {{ .texture = tex, .components = 3, .component_mapping = {order[0], order[1], order[2], -1} }},
        .repr = pl_color_repr_rgb, .color = pl_color_space_srgb,
    };
}

bool gs_pl_render(struct GsPlImage src, struct GsPlImage dst,
                  VkSemaphore ready, VkSemaphore read_done, VkSemaphore write_done,
                  uint64_t point)
{
    pl_gpu gpu = vk->gpu;
    pl_tex in = wrap(src, VK_IMAGE_USAGE_SAMPLED_BIT);
    pl_tex out = wrap(dst, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    if (!in || !out) {
        pl_tex_destroy(gpu, &in);
        pl_tex_destroy(gpu, &out);
        return false;
    }
    pl_vulkan_release_ex(gpu, pl_vulkan_release_params(
        .tex = in, .layout = VK_IMAGE_LAYOUT_GENERAL, .qf = VK_QUEUE_FAMILY_IGNORED,
        .semaphore = { ready, point }));
    pl_vulkan_release_ex(gpu, pl_vulkan_release_params(
        .tex = out, .layout = VK_IMAGE_LAYOUT_UNDEFINED, .qf = VK_QUEUE_FAMILY_IGNORED,
        .semaphore = { ready, point }));

    struct pl_frame input = rgb_frame(in), output = rgb_frame(out);
    bool ok = pl_render_image(renderer, &input, &output, &params);
    struct pl_render_errors err = pl_renderer_get_errors(renderer);
    if (err.errors || err.num_disabled_hooks) {
        fprintf(stderr, "libplacebo: renderer errors %#x, disabled hooks %d\n",
                err.errors, err.num_disabled_hooks);
        ok = false;
    }
    // Never queue a wait on a point which failed to signal.
    if (!pl_vulkan_hold_ex(gpu, pl_vulkan_hold_params(
            .tex = in, .layout = VK_IMAGE_LAYOUT_GENERAL, .qf = VK_QUEUE_FAMILY_IGNORED,
            .semaphore = { read_done, point })) ||
        !pl_vulkan_hold_ex(gpu, pl_vulkan_hold_params(
            .tex = out, .layout = VK_IMAGE_LAYOUT_GENERAL, .qf = VK_QUEUE_FAMILY_IGNORED,
            .semaphore = { write_done, point }))) {
        fprintf(stderr, "libplacebo: could not return Vulkan image ownership\n");
        abort();
    }
    pl_gpu_flush(gpu);
    pl_tex_destroy(gpu, &in);
    pl_tex_destroy(gpu, &out);
    // A failed hook can leave an otherwise valid render. Drain only on
    // this exceptional path before switching back to linear sampling.
    if (!ok)
        pl_gpu_finish(gpu);
    return ok;
}

// CORTAO screen-space ambient occlusion for OoT (REKARINA_AO on or off, REKARINA_AO_STRENGTH in percent,
// REKARINA_AO_RADIUS in centimetres; all three apply at once). CORTAO is Daniel Isheden's MIT-licensed SSAO
// (https://github.com/theagentd/CORTAO): each pixel gathers a few circular occluders from a mip chain of packed depth and
// normals and traces 16 rays over its hemisphere against them, which converges with far fewer samples than a horizon
// search. Its shader headers are vendored unchanged in runtime/shaders/cortao/; the glue around them, the passes' order
// and the use of the result are ours.
//
// Where the result goes: OoT draws forward, so there is no G-buffer and no ambient term to darken after the fact. Its
// sun-shadow mask (RGBA8 at the scene's size, vk_maskfilter.c) carries in red a screen-space term of its own, made at
// half the size by a chain of R8 compute passes, but the lighting shaders read the mask for the sun's light alone: the
// sky's, the environment's and the point lights' never see it (docs/oot-notes.md, "Where the mask's red goes"). So the
// term here darkens the lit picture itself, once the opaque lighting passes are done and before the fog and the
// see-through things are drawn over it. After the sun's pass into the mask (vk_maskfilter_pass_end, which finds the
// mask, the scene depth and the camera), and after the contact shadows, these compute passes run:
//   0. runtime/shaders/cortao_normal.comp: a normal rebuilt from the scene depth, flat across each polygon, then
//      cortao_normal_blur.comp across and down: smoothed within each surface as a model's smoothing groups would be,
//      so a coarse curved surface does not come out in facets of different occlusion;
//   1. cortao_prepass.comp: the scene depth's linear distance and that normal, packed into one R32_UINT word, written
//      into the eight mips of the packed buffer;
//   2. cortao_main.comp: the occlusion of each pixel (R8);
//   3. cortao_filter.comp: CORTAO's sparse depth- and normal-aware blur (R8);
//   4. cortao_apply.comp: averaged over time by the camera's reprojection, as the mask's own filter does.
// The mask is left as the game made it. Then, at the first pass that draws over the lit picture (vk_cortao_pass_begin):
//   5. cortao_composite.comp: the lit picture times the term, by REKARINA_AO_STRENGTH, by half where the sun lights the
//      pixel (REKARINA_AO_DEBUG=1: the picture is the term in grey).
//
// The camera is the scene context block's (rows 0-2 the view, rows 7-10 the projection: vk_dlaa.c ocam_vp). CORTAO's
// projection model is a perspective with a scale and an off-centre term per axis (the jitter): rows 0 and 1 may carry
// z, rows 2 and 3 z and w only, and row 3 is -z (up to a scale). A frame whose projection is not of that shape is left
// as the game drew it.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "vk_dlaa.h"
#include "vk_exec.h"
#include "vk_rec.h"
#include "cortao_apply_spv.h"
#include "cortao_composite_spv.h"
#include "cortao_filter_spv.h"
#include "cortao_main_spv.h"
#include "cortao_normal_blur_spv.h"
#include "cortao_normal_spv.h"
#include "cortao_prepass_spv.h"

#ifdef GAME_OOT

#define AO_MIPS 8           // the packed buffer's mips (the prepass writes up to eight; CORTAO samples them all)
#define AO_HIST_WEIGHT 0.9f // the history's weight in the temporal average (CORTAO's noise moves every frame)
#define AO_SUNLIT_KEEP 0.5f // the share of the occlusion a fully sunlit pixel is spared (its light is mostly the sun's,
                            // which the game's own shadows already shape)
// CORTAO's tuning (CORTAOParameters.h CORTAOConfigurationParameters), its defaults
#define AO_MAX_SCREEN_RADIUS 0.2f   // the sampling circle's largest radius, a share of the screen's height
#define AO_MIP_BIAS -4.0f
#define AO_MAX_SLOPE 4.0f
#define AO_BACKFACE_THRESHOLD 0.5f
#define AO_BACKFACE_BOOST 0.0f
#define AO_FILTER_DEPTH 512.0f
#define AO_FILTER_NORMAL 128.0f
// The normals' smoothing (cortao_normal_blur.comp): the crease angle, the largest slope of a neighbour off the centre's
// tangent plane, and the taps' spacing, one pixel per 280 of the screen's height (6 taps a side: about 2.6 % of it)
#define AO_CREASE_DEG 40.0f
#define AO_SLOPE_DEG 35.0f
#define AO_NORMAL_STEP_DIV 280u

enum { P_NORMAL, P_NBLUR, P_PREPASS, P_MAIN, P_FILTER, P_APPLY, P_COMPOSITE, P_COUNT };

typedef struct {   // cortao/CORTAOPrepass.h CORTAOPrepassParameters, then the glue's own
    uint32_t packed_resolution;
    float depth_scale, depth_offset;
    uint32_t random_seed, mip_count, pad[3];
    float screen[4];   // the screen's size; packed_resolution is the padded buffer's
} PrepassPush;

typedef struct {   // cortao/CORTAOMainPass.h CORTAOMainPassParameters, then the glue's own
    uint32_t packed_resolution, random_seed;
    float normal_bias, radius;
    float unproject[4], project[4];
    float max_apparent_circle_radius_coefficient, mip_bias, inverse_max_slope_compensation, backface_threshold;
    float backface_boost;
    uint32_t pad[3];
    float lin[4];   // depthScale, depthOffset, the sky's depth, the screen's share of the packed buffer's width
    float pad_y;    // and of its height
    uint32_t pad2[3];
} MainPush;

typedef struct {   // cortao/CORTAOFilterPass.h CORTAOFilterPassParameters
    uint32_t packed_resolution;
    float depth_sensitivity, normal_sensitivity;
    uint32_t pad;
    float packed_size[2];   // the padded buffer's size
    uint32_t pad2[2];
} FilterPush;

typedef struct { float m[16], p[4], opt[4]; } ApplyPush;   // cortao_apply.comp
typedef struct { float p[4], q[4]; } CompositePush;          // cortao_composite.comp
typedef struct { float unproject[4], lin[4], size[4]; } NormalPush;   // cortao_normal.comp
typedef struct { float unproject[4], size[4], crease[4]; } BlurPush;   // cortao_normal_blur.comp

static struct {
    unsigned seen;   // cfg_version() + 1 at the last read, 0 before
    int on, strength, radius_cm, debug;
    int ready;       // the pipelines: 0 not made, 1 made, -1 failed
    VkDescriptorSetLayout dsl[P_COUNT];
    VkPipelineLayout layout[P_COUNT];
    VkPipeline pipe[P_COUNT];
    VkSampler near_border, near_clamp, lin_clamp;
    VkFormat ao_format;   // R8_UNORM where the device stores into it, else R32_SFLOAT
    uint32_t w, h;        // the images' size
    uint32_t pw, ph;      // the packed buffer's: the screen rounded up to a multiple of 1 << (AO_MIPS - 1), so that a
                          // texel of every mip covers whole pixels and normalised coordinates line up across the mips
    VkImage packed, ao, aof, hist[2], nrm[2];
    VmaAllocation packed_mem, ao_mem, aof_mem, hist_mem[2], nrm_mem[2];
    VkImageView packed_all, packed_mip[AO_MIPS], ao_view, aof_view, hist_view[2], nrm_view[2];
    int cur, hist_ok, fresh;
    double prev_vp[16];
    int prev_ok;
    uint32_t seed;
    uint64_t ran;
    int told_proj, told_images;
    // this frame's term for the composite (vk_cortao_pass_begin): the present it was made for, the history image that
    // holds it, the scene depth and the mask it was made with, and the lit picture once its passes were seen
    uint64_t made_frame, lit_frame, done_frame, seen_frame;
    int made;
    const VkTexImage *zimg;
    VkExecTarget mask_t, lit_t;
    // the lit pictures' runs of lit passes this frame (run_*), the longest so far (best_*: the later one on a tie) and
    // last frame's longest: the scene's picture, which the composite darkens
    const VkTexImage *run_img, *best_img, *scene_img;
    int run_n, best_n;
    int told_scene, told_composite;
    // REKARINA_AO_DUMP=<n>: the n-th frame's mask red and our averaged term, read back as PNGs
    uint64_t dump_at;
    VkBuffer dump_buf;
    VmaAllocation dump_mem;
    uint8_t *dump_ptr;
    uint32_t dump_w, dump_h;
} A;

int vk_cortao_on(void) { return __atomic_load_n(&A.on, __ATOMIC_RELAXED); }

// The replay thread, once a frame: the settings again when they changed (the menu applies them at once).
void vk_cortao_settings(void) {
    unsigned v = cfg_version() + 1;
    if (A.seen == v) return;
    A.seen = v;
    int on = cfg_bool("REKARINA_AO"), s = cfg_int("REKARINA_AO_STRENGTH"), r = cfg_int("REKARINA_AO_RADIUS");
    s = s < 0 ? 0 : s > 100 ? 100 : s;
    r = r < 25 ? 25 : r > 400 ? 400 : r;
    const char *e = cfg_get("REKARINA_AO_DEBUG");   // 1: the lit picture is our term in grey
    int debug = e && *e && strcmp(e, "0");
    on = on && (s > 0 || debug);
    if (on != A.on || debug != A.debug)
        rt_log("vk: CORTAO ambient occlusion %s%s", on ? "on" : "off", on && debug ? " (debug: the term alone)" : "");
    if (on && (s != A.strength || r != A.radius_cm))
        rt_log("vk: CORTAO ambient occlusion at %d %% strength, %d cm radius", s, r);
    A.strength = s, A.radius_cm = r, A.debug = debug;
    const char *d = cfg_get("REKARINA_AO_DUMP");
    if (d && *d && !A.dump_at && !A.dump_buf) A.dump_at = strtoull(d, NULL, 10);
    __atomic_store_n(&A.on, on, __ATOMIC_RELAXED);
}

// ---- REKARINA_AO_DUMP=<n> (a test tool): at the n-th frame the passes run, the mask's red (the game's own half-size
// occlusion, which its lighting gives the sun alone) and our averaged term are copied out; 30 frames later, when the GPU
// is long past them, they are written as grey PNGs into REKARINA_SHOTS_DIR (else the working folder): ao_mask_red.png
// and ao_term.png.
static void dump_copy(VkCommandBuffer cb, VkImage img, uint32_t level, uint32_t layer, VkDeviceSize off) {
    VkBufferImageCopy r = {.bufferOffset = off, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1},
                           .imageExtent = {A.dump_w, A.dump_h, 1}};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, A.dump_buf, 1, &r);
}

static int dump_begin(uint32_t w, uint32_t h) {
    const VkCtx *c = vk_ctx();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)w * h * 8,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &A.dump_buf, &A.dump_mem, &info) != VK_SUCCESS) {
        rt_log("vk: CORTAO dump: no read-back buffer");
        A.dump_at = 0;
        return 0;
    }
    A.dump_ptr = info.pMappedData, A.dump_w = w, A.dump_h = h;
    return 1;
}

static void dump_write(void) {
    const char *dir = cfg_get("REKARINA_SHOTS_DIR");
    uint32_t w = A.dump_w, h = A.dump_h;
    size_t n = (size_t)w * h;
    uint8_t *out = malloc(n * 4);
    const VkCtx *c = vk_ctx();
    vmaInvalidateAllocation(c->vma, A.dump_mem, 0, VK_WHOLE_SIZE);
    static const char *const names[2] = {"ao_mask_red", "ao_term"};
    for (int k = 0; out && k < 2; k++) {
        const uint8_t *src = A.dump_ptr + (size_t)k * n * 4;
        for (size_t i = 0; i < n; i++) {
            uint8_t v = k < 1 ? src[i * 4]
                        : A.ao_format == VK_FORMAT_R8_UNORM ? src[i]
                        : (uint8_t)fminf(fmaxf(((const float *)src)[i] * 255.0f + 0.5f, 0.0f), 255.0f);
            out[i * 4] = out[i * 4 + 1] = out[i * 4 + 2] = v, out[i * 4 + 3] = 255;
        }
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.png", dir && *dir ? dir : ".", names[k]);
        rt_write_png(path, out, w, h);
        rt_log("vk: CORTAO dump: %s (%ux%u)", path, w, h);
    }
    free(out);
    vk_defer_buffer(A.dump_buf, A.dump_mem);
    A.dump_buf = VK_NULL_HANDLE, A.dump_mem = NULL, A.dump_ptr = NULL, A.dump_at = 0;
}

static int make_pass(int i, const VkDescriptorSetLayoutBinding *b, uint32_t nb, uint32_t push, const uint32_t *code,
                     size_t code_size) {
    const VkCtx *c = vk_ctx();
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = nb, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &A.dsl[i]) != VK_SUCCESS) return 0;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &A.dsl[i], .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &A.layout[i]) != VK_SUCCESS) return 0;
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = code_size,
                                   .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = A.layout[i]};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &A.pipe[i]);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

#define BIND(n, type, count) {n, VK_DESCRIPTOR_TYPE_##type, count, VK_SHADER_STAGE_COMPUTE_BIT, NULL}

static int pipelines(void) {
    if (A.ready) return A.ready > 0;
    A.ready = -1;
    const VkCtx *c = vk_ctx();
    // Off the screen the packed buffer reads 0, a distance of 0, which CORTAO takes for the sky (no occluder).
    VkSamplerCreateInfo sb = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, .maxLod = VK_LOD_CLAMP_NONE,
                              .borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK};
    VkSamplerCreateInfo sc = sb;
    sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sc.maxLod = 0;
    VkSamplerCreateInfo sl = sc;
    sl.magFilter = sl.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(c->device, &sb, NULL, &A.near_border) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sc, NULL, &A.near_clamp) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &A.lin_clamp) != VK_SUCCESS)
        goto fail;
    static const VkDescriptorSetLayoutBinding one_in[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1), BIND(1, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding pre[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1), BIND(1, STORAGE_IMAGE, AO_MIPS),
                                                       BIND(2, COMBINED_IMAGE_SAMPLER, 1)};
    static const VkDescriptorSetLayoutBinding mainb[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                         BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding filt[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                        BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding app[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1), BIND(1, COMBINED_IMAGE_SAMPLER, 1),
                                                       BIND(2, COMBINED_IMAGE_SAMPLER, 1), BIND(3, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding comp[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                        BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    if (!make_pass(P_NORMAL, one_in, 2, sizeof(NormalPush), cortao_normal_spv, sizeof cortao_normal_spv) ||
        !make_pass(P_NBLUR, one_in, 2, sizeof(BlurPush), cortao_normal_blur_spv, sizeof cortao_normal_blur_spv) ||
        !make_pass(P_PREPASS, pre, 3, sizeof(PrepassPush), cortao_prepass_spv, sizeof cortao_prepass_spv) ||
        !make_pass(P_MAIN, mainb, 3, sizeof(MainPush), cortao_main_spv, sizeof cortao_main_spv) ||
        !make_pass(P_FILTER, filt, 3, sizeof(FilterPush), cortao_filter_spv, sizeof cortao_filter_spv) ||
        !make_pass(P_APPLY, app, 4, sizeof(ApplyPush), cortao_apply_spv, sizeof cortao_apply_spv) ||
        !make_pass(P_COMPOSITE, comp, 3, sizeof(CompositePush), cortao_composite_spv, sizeof cortao_composite_spv))
        goto fail;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R8_UNORM, &fp);
    A.ao_format = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ? VK_FORMAT_R8_UNORM
                                                                                     : VK_FORMAT_R32_SFLOAT;
    return (A.ready = 1);
fail:
    rt_log("vk: CORTAO ambient occlusion off: its pipelines could not be created");
    return 0;
}

// The images and their views go once the GPU is past them, or at once (now: the device is idle, at its release).
static void drop_images(int now) {
    const VkCtx *c = vk_ctx();
    VkImageView *views[7 + AO_MIPS] = {&A.packed_all, &A.ao_view,     &A.aof_view,    &A.hist_view[0],
                                       &A.hist_view[1], &A.nrm_view[0], &A.nrm_view[1]};
    for (int i = 0; i < AO_MIPS; i++) views[7 + i] = &A.packed_mip[i];
    for (int i = 0; i < 7 + AO_MIPS; i++) {
        if (!*views[i]) continue;
        if (now) vkDestroyImageView(c->device, *views[i], NULL);
        else vk_defer_view(*views[i]);
        *views[i] = VK_NULL_HANDLE;
    }
    VkImage *imgs[] = {&A.packed, &A.ao, &A.aof, &A.hist[0], &A.hist[1], &A.nrm[0], &A.nrm[1]};
    VmaAllocation *mems[] = {&A.packed_mem, &A.ao_mem, &A.aof_mem, &A.hist_mem[0], &A.hist_mem[1], &A.nrm_mem[0], &A.nrm_mem[1]};
    for (size_t i = 0; i < sizeof imgs / sizeof *imgs; i++) {
        if (!*imgs[i]) continue;
        if (now) vmaDestroyImage(c->vma, *imgs[i], *mems[i]);
        else vk_defer_image(*imgs[i], *mems[i]);
        *imgs[i] = VK_NULL_HANDLE, *mems[i] = NULL;
    }
    A.w = A.h = 0, A.hist_ok = 0;
}

static int make_image(VkFormat f, uint32_t w, uint32_t h, uint32_t mips, VkImage *img, VmaAllocation *mem,
                      VkImageView *all) {
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                            .extent = {w, h, 1}, .mipLevels = mips, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, img, mem, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
    return vkCreateImageView(c->device, &vi, NULL, all) == VK_SUCCESS;
}

// The images at the mask's size (made again when it changes; the old ones go once the GPU is past them).
static int images(uint32_t w, uint32_t h) {
    if (A.w == w && A.h == h && A.packed) return 1;
    const VkCtx *c = vk_ctx();
    drop_images(0);
    const uint32_t step = 1u << (AO_MIPS - 1);
    A.pw = (w + step - 1) / step * step, A.ph = (h + step - 1) / step * step;
    if (!make_image(VK_FORMAT_R32_UINT, A.pw, A.ph, AO_MIPS, &A.packed, &A.packed_mem, &A.packed_all) ||
        !make_image(A.ao_format, w, h, 1, &A.ao, &A.ao_mem, &A.ao_view) ||
        !make_image(A.ao_format, w, h, 1, &A.aof, &A.aof_mem, &A.aof_view) ||
        !make_image(A.ao_format, w, h, 1, &A.hist[0], &A.hist_mem[0], &A.hist_view[0]) ||
        !make_image(A.ao_format, w, h, 1, &A.hist[1], &A.hist_mem[1], &A.hist_view[1]) ||
        !make_image(VK_FORMAT_R16G16B16A16_SFLOAT, w, h, 1, &A.nrm[0], &A.nrm_mem[0], &A.nrm_view[0]) ||
        !make_image(VK_FORMAT_R16G16B16A16_SFLOAT, w, h, 1, &A.nrm[1], &A.nrm_mem[1], &A.nrm_view[1]))
        goto fail;
    for (uint32_t i = 0; i < AO_MIPS; i++) {
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = A.packed,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_UINT,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, i, 1, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &A.packed_mip[i]) != VK_SUCCESS) goto fail;
    }
    A.w = w, A.h = h, A.fresh = 1;
    rt_log("vk: CORTAO ambient occlusion at %ux%u, packed buffer %ux%u (occlusion stored as %s)", w, h, A.pw, A.ph,
           A.ao_format == VK_FORMAT_R8_UNORM ? "R8" : "R32F");
    return 1;
fail:
    drop_images(0);
    if (!A.told_images++) rt_log("vk: CORTAO ambient occlusion skipped: its %ux%u images could not be made", w, h);
    return 0;
}

static void barrier_all(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

// New images: UNDEFINED -> GENERAL, every mip.
static void first_layouts(VkCommandBuffer cb) {
    VkImage imgs[7] = {A.packed, A.ao, A.aof, A.hist[0], A.hist[1], A.nrm[0], A.nrm[1]};
    VkImageMemoryBarrier2 ib[7];
    for (int i = 0; i < 7; i++)
        ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = imgs[i],
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 7, .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(cb, &di);
}

// The reprojection from this frame's clip space to last frame's into out (rows); 0 when there is none.
static int reprojection(const float *rows, float out[16]) {
    double vp[16], inv[16];
    vk_dlaa_ocam_vp(rows, vp);
    int ok = A.prev_ok && vk_dlaa_inv4(vp, inv);
    if (ok)
        for (int r = 0; r < 4; r++)
            for (int k = 0; k < 4; k++) {
                double v = 0;
                for (int j = 0; j < 4; j++) v += A.prev_vp[r * 4 + j] * inv[j * 4 + k];
                out[r * 4 + k] = (float)v;
            }
    memcpy(A.prev_vp, vp, sizeof vp);
    A.prev_ok = 1;
    return ok;
}

static uint32_t hash32(uint32_t x) {   // a frame's random seed (lowbias32)
    x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
    return x;
}

static void push(VkCommandBuffer cb, int pass, uint32_t n, const VkWriteDescriptorSet *w, const void *pc, uint32_t size) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.pipe[pass]);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.layout[pass], 0, n, w);
    vkCmdPushConstants(cb, A.layout[pass], VK_SHADER_STAGE_COMPUTE_BIT, 0, size, pc);
}

#define WRITE(b, type, count, info) {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = b, \
                                     .descriptorCount = count, .descriptorType = VK_DESCRIPTOR_TYPE_##type, .pImageInfo = info}

// vk_maskfilter.c vk_maskfilter_pass_end, the replay thread, after the sun's pass into the mask and the contact
// shadows: mask the mask's target, depth the scene depth attached to its first pass (the same size), rows the camera's
// scene context block (rows 0-10).
void vk_cortao_mask(VkExec *ex, const VkExecTarget *mask, const VkExecTarget *depth, const float *rows) {
    if (!A.on || !mask->img || !depth->img || mask->is3d || mask->blocks || mask->width != depth->width ||
        mask->height != depth->height) {
        A.prev_ok = 0;
        return;
    }
    if (!rows) {
        A.prev_ok = 0;
        return;
    }
    // The projection, rows 7-10 (row-major, column vectors, the camera down -z), scaled so that row 3 is (0, 0, -1, 0).
    const float *P = rows + 28;
    float s = -P[14];
    if (fabsf(P[1]) > 1e-4f || fabsf(P[3]) > 1e-4f || fabsf(P[4]) > 1e-4f || fabsf(P[7]) > 1e-4f ||
        fabsf(P[8]) > 1e-4f || fabsf(P[9]) > 1e-4f || fabsf(P[12]) > 1e-4f || fabsf(P[13]) > 1e-4f ||
        fabsf(P[15]) > 1e-4f || !(s > 1e-6f) || !(fabsf(P[0]) > 1e-4f) || !(fabsf(P[5]) > 1e-4f) ||
        !(fabsf(P[11]) > 1e-9f)) {
        if (!A.told_proj++)
            rt_log("vk: CORTAO ambient occlusion skipped: a projection it cannot take (%g %g %g %g / %g %g %g %g / "
                   "%g %g %g %g / %g %g %g %g)", P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8], P[9], P[10],
                   P[11], P[12], P[13], P[14], P[15]);
        A.prev_ok = 0;
        return;
    }
    if (!pipelines() || !images(mask->width, mask->height)) {
        A.prev_ok = 0;
        return;
    }
    VkImageView zv = vk_exec_target_view(depth->img, depth->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT,
                                         depth->level, depth->base_layer, 1, 0);
    if (!zv) return;
    const uint32_t w = mask->width, h = mask->height;
    const float projX = P[0] / s, offX = P[2] / s, projY = P[5] / s, offY = P[6] / s;
    // The stored depth d to clip depth n = a d + b, then to the inverse of the view distance: n w = P10 z + P11 with
    // w = -z (scaled), so 1 / distance = (P10 / s - n * P14 / s) / (P11 / s).
    const int minus_w = nvn_depth_minus_w();
    const float a = minus_w ? 2.0f : 1.0f, b = minus_w ? -1.0f : 0.0f;
    const float p10 = P[10] / s, p11 = P[11] / s, p14 = -1.0f;
    const float depth_scale = -a * p14 / p11, depth_offset = (p10 - b * p14) / p11;
    const float sky = depth_scale < 0 ? 1.0f : 0.0f;   // CORTAO's rule: standard depth clears to 1, reversed to 0
    const uint32_t res = w | h << 16;
    A.seed = hash32(A.seed + 0x9e3779b9u);
    // cortao/../CORTAOParameters.h populateMainPassParameters with flipY (window y grows downwards from ndc y = +1):
    // its inverse projection's terms are 1 / projX, 1 / projY, offX / projX and offY / projY.
    const float invX = 1.0f / projX, invY = 1.0f / projY;
    const float unproject[4] = {2.0f * invX, -2.0f * invY, -invX + offX * invX, invY + offY * invY};
    PrepassPush pp = {A.pw | A.ph << 16, depth_scale, depth_offset, A.seed, AO_MIPS, {0}, {(float)w, (float)h, 0, 0}};
    float r = 2.0f * fabsf(invY) * AO_MAX_SCREEN_RADIUS;
    MainPush mp = {.packed_resolution = res, .random_seed = A.seed, .normal_bias = fabsf(invX) / (float)w * sqrtf(2.0f),
                   .radius = (float)A.radius_cm / 100.0f,
                   .project = {0.5f * projX, -0.5f * projY, -0.5f + 0.5f * offX, -0.5f - 0.5f * offY},
                   .max_apparent_circle_radius_coefficient = r / sqrtf(r * r + 1.0f),
                   .mip_bias = log2f(fabsf(projY) * (float)h * 0.5f) + AO_MIP_BIAS,
                   .inverse_max_slope_compensation = 1.0f / AO_MAX_SLOPE, .backface_threshold = AO_BACKFACE_THRESHOLD,
                   .backface_boost = AO_BACKFACE_BOOST,
                   .lin = {depth_scale, depth_offset, sky, (float)w / (float)A.pw}, .pad_y = (float)h / (float)A.ph};
    memcpy(mp.unproject, unproject, sizeof unproject);
    FilterPush fp = {res, AO_FILTER_DEPTH, AO_FILTER_NORMAL, 0, {(float)A.pw, (float)A.ph}, {0}};
    float m[16];
    int have = reprojection(rows, m);
    ApplyPush ap = {{0}, {(float)w, (float)h, AO_HIST_WEIGHT, have && A.hist_ok ? 1.0f : 0.0f},
                    {0, 0, sky, minus_w ? 1.0f : 0.0f}};
    if (have) memcpy(ap.m, m, sizeof m);
    if (!A.ran)
        rt_log("vk: CORTAO ambient occlusion on a %ux%u mask: projection %.4f %.4f, off-centre %.5f %.5f, depth to "
               "1/distance %g d + %g, sky at %.0f", w, h, projX, projY, offX, offY, depth_scale, depth_offset, sky);

    VkCommandBuffer cb = ex->cb;
    if (A.fresh) first_layouts(cb), A.fresh = 0;
    barrier_all(cb);   // the mask passes' and the contact shadows' writes

    VkDescriptorImageInfo zi = {A.near_clamp, zv, VK_IMAGE_LAYOUT_GENERAL};
    // the normals: rebuilt into nrm[0], smoothed across into nrm[1] and down into nrm[0]
    VkDescriptorImageInfo n0w = {VK_NULL_HANDLE, A.nrm_view[0], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n1w = {VK_NULL_HANDLE, A.nrm_view[1], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n0r = {A.near_clamp, A.nrm_view[0], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n1r = {A.near_clamp, A.nrm_view[1], VK_IMAGE_LAYOUT_GENERAL};
    NormalPush np = {{0}, {depth_scale, depth_offset, sky, 0}, {(float)w, (float)h, 0, 0}};
    memcpy(np.unproject, unproject, sizeof unproject);
    VkWriteDescriptorSet wn[2] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &zi), WRITE(1, STORAGE_IMAGE, 1, &n0w)};
    push(cb, P_NORMAL, 2, wn, &np, sizeof np);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    barrier_all(cb);
    const float stride = (float)(h / AO_NORMAL_STEP_DIV > 0 ? h / AO_NORMAL_STEP_DIV : 1);
    BlurPush bp = {{0}, {(float)w, (float)h, stride, 0},
                   {cosf(AO_CREASE_DEG * 3.14159265f / 180.0f), sinf(AO_SLOPE_DEG * 3.14159265f / 180.0f), 0, 0}};
    memcpy(bp.unproject, unproject, sizeof unproject);
    VkWriteDescriptorSet wb[2] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &n0r), WRITE(1, STORAGE_IMAGE, 1, &n1w)};
    push(cb, P_NBLUR, 2, wb, &bp, sizeof bp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    barrier_all(cb);
    bp.size[2] = 0, bp.size[3] = stride;
    VkWriteDescriptorSet wb2[2] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &n1r), WRITE(1, STORAGE_IMAGE, 1, &n0w)};
    push(cb, P_NBLUR, 2, wb2, &bp, sizeof bp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    barrier_all(cb);

    VkDescriptorImageInfo mips[AO_MIPS];
    for (int i = 0; i < AO_MIPS; i++) mips[i] = (VkDescriptorImageInfo){VK_NULL_HANDLE, A.packed_mip[i], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w1[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &zi), WRITE(1, STORAGE_IMAGE, AO_MIPS, mips),
                                  WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &n0r)};
    push(cb, P_PREPASS, 3, w1, &pp, sizeof pp);
    vkCmdDispatch(cb, A.pw / 8, A.ph / 8, 1);   // the padding too: it is written as sky
    barrier_all(cb);

    VkDescriptorImageInfo pk = {A.near_border, A.packed_all, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ao_w = {VK_NULL_HANDLE, A.ao_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w2[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &pk), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &n0r),
                                  WRITE(2, STORAGE_IMAGE, 1, &ao_w)};
    push(cb, P_MAIN, 3, w2, &mp, sizeof mp);
    vkCmdDispatch(cb, (w + 15) / 16, (h + 15) / 16, 1);
    barrier_all(cb);

    VkDescriptorImageInfo ao_r = {A.near_border, A.ao_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo aof_w = {VK_NULL_HANDLE, A.aof_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w3[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &pk), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &ao_r),
                                  WRITE(2, STORAGE_IMAGE, 1, &aof_w)};
    push(cb, P_FILTER, 3, w3, &fp, sizeof fp);
    vkCmdDispatch(cb, (w / 2 + 8) / 8, (h / 2 + 8) / 8, 1);   // a thread per 2x2 block, the blocks offset by one pixel
    barrier_all(cb);

    int o = A.cur, hp = o ^ 1;   // write hist[o], read last frame's hist[hp]
    VkDescriptorImageInfo aof_r = {A.near_clamp, A.aof_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo hi = {A.lin_clamp, A.hist_view[hp], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ho = {VK_NULL_HANDLE, A.hist_view[o], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w4[4] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &aof_r), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &hi),
                                  WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &zi), WRITE(3, STORAGE_IMAGE, 1, &ho)};
    push(cb, P_APPLY, 4, w4, &ap, sizeof ap);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    barrier_all(cb);   // the composite reads the term
    int dump = A.dump_at && A.ran + 1 == A.dump_at && !A.dump_buf && dump_begin(w, h);
    if (dump) {
        dump_copy(cb, mask->image, mask->level, mask->base_layer, 0);
        dump_copy(cb, A.hist[o], 0, 0, (VkDeviceSize)w * h * 4);
        barrier_all(cb);
    }
    if (A.dump_buf && A.ran + 1 == A.dump_at + 30) dump_write();

    ex->recorded += 34;
    vk_exec_draw_new_cb();   // the game's bound compute pipeline and descriptors were replaced: bind them again
    A.cur = hp, A.hist_ok = 1;
    A.made = o, A.made_frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    A.zimg = depth->img, A.mask_t = *mask;
    if (++A.ran % 6000 == 0) rt_log("vk: CORTAO ambient occlusion ran %llu frames", (unsigned long long)A.ran);
}

// ---- The composite: this frame's averaged term darkens the lit picture once the game's opaque lighting is done.
// The lit passes draw into a B10G11R11 colour of the mask's size with a D32F depth that is not the scene depth (a copy
// they test for equality against); the first later pass into that colour with the scene depth (the fog and the
// see-through things) starts the composite, before it begins. A pass of the same colour and scene depth also runs
// before the lit passes; it is ignored, since no lit pass has been seen yet that frame. The characters' skin layer is
// lit the same way, in a pass or two of its own before the scene's; the scene's picture is the one with the longest run
// of lit passes, taken from the frame before.
static int lit_pass(const VkExec *ex, const VkExecTarget **scene) {
    *scene = NULL;
    if (ex->pass_noatt || ex->depth.format != VK_FORMAT_D32_SFLOAT || !ex->depth.img || ex->depth.img == A.zimg) return 0;
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++) {
        const VkExecTarget *t = &ex->color[i];
        if (t->img && !t->level && !t->is3d && !t->blocks && t->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
            t->width == A.mask_t.width && t->height == A.mask_t.height) {
            *scene = t;
            return 1;
        }
    }
    return 0;
}

static int after_lit(const VkExec *ex) {
    if (ex->pass_noatt || ex->depth.img != A.zimg) return 0;
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++)
        if (ex->color[i].img == A.lit_t.img && ex->color[i].level == A.lit_t.level &&
            ex->color[i].base_layer == A.lit_t.base_layer)
            return 1;
    return 0;
}

static void composite(VkExec *ex) {
    const VkExecTarget *t = &A.lit_t, *mk = &A.mask_t;
    if (!(t->img->usage & VK_IMAGE_USAGE_STORAGE_BIT) || !vk_ctx()->has_extended_storage_formats) {
        if (!A.told_scene++) rt_log("vk: CORTAO ambient occlusion has no composite: the lit picture is not storable");
        return;
    }
    VkImageView sv = vk_exec_target_view(t->img, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1, 0);
    VkImageView mv = vk_exec_target_view(mk->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, mk->level, mk->base_layer, 1, 0);
    if (!sv || !mv) return;
    const uint32_t w = t->width, h = t->height;
    VkCommandBuffer cb = ex->cb;
    barrier_all(cb);   // the lit passes' writes
    VkDescriptorImageInfo ai = {A.near_clamp, A.hist_view[A.made], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mi = {A.near_clamp, mv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo si = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &ai), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &mi),
                                  WRITE(2, STORAGE_IMAGE, 1, &si)};
    CompositePush cp = {{(float)w, (float)h, (float)A.strength / 100.0f, A.debug ? 1.0f : 0.0f},
                        {AO_SUNLIT_KEEP, 0, 0, 0}};
    push(cb, P_COMPOSITE, 3, wr, &cp, sizeof cp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    barrier_all(cb);   // the pass that follows draws over the darkened picture
    ex->recorded += 6;
    vk_exec_draw_new_cb();   // the game's bound compute pipeline and descriptors were replaced: bind them again
    if (!A.told_composite++) rt_log("vk: CORTAO ambient occlusion composited into a %ux%u lit picture", w, h);
}

// vk_exec.c vk_exec_pass_begin, the replay thread: a pass about to begin, its targets resolved, no pass open.
void vk_cortao_pass_begin(VkExec *ex) {
    if (!A.on || vk_exec_ac_value || ex->in_pass) return;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    if (A.made_frame != f) return;
    if (A.seen_frame != f) {
        A.scene_img = A.seen_frame + 1 == f ? A.best_img : NULL;
        A.seen_frame = f, A.run_img = A.best_img = NULL, A.run_n = A.best_n = 0;
    }
    const VkExecTarget *scene;
    if (lit_pass(ex, &scene)) {
        A.run_n = scene->img == A.run_img ? A.run_n + 1 : 1, A.run_img = scene->img;
        if (A.run_n >= A.best_n) A.best_img = A.run_img, A.best_n = A.run_n;
        if (scene->img == A.scene_img) A.lit_t = *scene, A.lit_frame = f;
        return;
    }
    if (A.done_frame == f) return;
    if (A.lit_frame != f || !after_lit(ex)) return;
    A.done_frame = f;
    composite(ex);
}

void vk_cortao_release(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    drop_images(1);
    if (A.dump_buf) vmaDestroyBuffer(c->vma, A.dump_buf, A.dump_mem);
    A.dump_buf = VK_NULL_HANDLE, A.dump_mem = NULL, A.dump_ptr = NULL;
    for (int i = 0; i < P_COUNT; i++) {
        if (A.pipe[i]) vkDestroyPipeline(c->device, A.pipe[i], NULL);
        if (A.layout[i]) vkDestroyPipelineLayout(c->device, A.layout[i], NULL);
        if (A.dsl[i]) vkDestroyDescriptorSetLayout(c->device, A.dsl[i], NULL);
        A.pipe[i] = VK_NULL_HANDLE, A.layout[i] = VK_NULL_HANDLE, A.dsl[i] = VK_NULL_HANDLE;
    }
    VkSampler *sm[] = {&A.near_border, &A.near_clamp, &A.lin_clamp};
    for (int i = 0; i < 3; i++)
        if (*sm[i]) vkDestroySampler(c->device, *sm[i], NULL), *sm[i] = VK_NULL_HANDLE;
    A.ready = 0, A.prev_ok = 0;
}
#else   // TotK: not wired to its frame
int vk_cortao_on(void) { return 0; }
void vk_cortao_settings(void) {}
void vk_cortao_mask(VkExec *ex, const VkExecTarget *mask, const VkExecTarget *depth, const float *rows) {
    (void)ex, (void)mask, (void)depth, (void)rows;
}
void vk_cortao_pass_begin(VkExec *ex) { (void)ex; }
void vk_cortao_release(void) {}
#endif

// CORTAO screen-space ambient occlusion for OoT, one of the two methods runtime/vk_ssfx.c chooses between
// (REKARINA_AO_METHOD=cortao, the default). CORTAO is Daniel Isheden's MIT-licensed SSAO
// (https://github.com/theagentd/CORTAO): each pixel gathers a few circular occluders from a mip chain of packed depth and
// normals and traces 16 rays over its hemisphere against them, which converges with far fewer samples than a horizon
// search. Its shader headers are vendored unchanged in runtime/shaders/cortao/; the glue around them, the passes' order
// and the use of the result are ours.
//
// vk_ssfx.c reads the camera and rebuilds the normals (its passes 0); then, after the sun's pass into the mask and the
// contact shadows, these compute passes run at the mask's size (vk_cortao_mask):
//   1. cortao_prepass.comp: the scene depth's linear distance and that normal, packed into one R32_UINT word, written
//      into the eight mips of the packed buffer;
//   2. cortao_main.comp: the occlusion of each pixel (R8);
//   3. cortao_filter.comp: CORTAO's sparse depth- and normal-aware blur (R8);
//   4. cortao_apply.comp: averaged over time by the camera's reprojection, as the mask's own filter does.
// The mask is left as the game made it. Then, at the first pass that draws over the lit picture (vk_cortao_composite):
//   5. cortao_composite.comp: the lit picture times the term, by REKARINA_AO_STRENGTH, by half where the sun lights the
//      pixel (REKARINA_AO_DEBUG=1: the picture is the term in grey). With REKARINA_AO_BOUNCE=fit the term is first
//      lifted and tinted by GTAO's multi-bounce fit (cortao_bounce.glsl cb_lift).
// With REKARINA_AO_BOUNCE=traced, one bounce of this frame's lit picture is gathered from CORTAO's own occluders, so
// the main pass waits for the lit picture: at the mask's moment only the prepass (1) runs, and at the composite's
// moment (traced_passes), before the composite:
//   a. cortao_radiance.comp: the lit picture in a depth-aware mip pyramid the packed buffer's size, one dispatch a mip;
//   b. cortao_gi_main.comp: CORTAO's main pass (2) through its debug hooks, the occlusion as cortao_main.comp writes it
//      and the light its occluders send back (RGBA16F at the mask's size);
//   c. the filter (3) and the apply (4) of the occlusion, unchanged;
//   d. the visibility bitmask's denoise (vbgi_denoise.comp) twice, at tap spacing 1 then 2, and its temporal average
//      (vbgi_temporal.comp), on the raw bounce light;
// and the composite adds the averaged bounce times the surface colour guessed from the pixel's hue
// (REKARINA_AO_DEBUG=2: the picture is the bounce light).
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_ssfx.h"
#include "cortao_apply_spv.h"
#include "cortao_composite_spv.h"
#include "cortao_filter_spv.h"
#include "cortao_gi_main_spv.h"
#include "cortao_main_spv.h"
#include "cortao_prepass_spv.h"
#include "cortao_radiance_spv.h"
#include "vbgi_denoise_spv.h"
#include "vbgi_temporal_spv.h"

#ifdef GAME_OOT

#define AO_MIPS 8           // the packed buffer's mips (the prepass writes up to eight; CORTAO samples them all)
#define AO_HIST_WEIGHT 0.9f // the history's weight in the temporal average (CORTAO's noise moves every frame)
#define AO_BOUNCE_HIST_WEIGHT 0.9f // the bounce light's history weight in its temporal pass (spec: 0.9; the same value as
                                   // the occlusion's, kept apart so that tuning one leaves the other)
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

enum { P_PREPASS, P_MAIN, P_FILTER, P_APPLY, P_COMPOSITE, P_RADIANCE, P_GI_MAIN, P_BDENOISE, P_BTEMPORAL, P_COUNT };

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
typedef struct { uint32_t level, pad; float screen[2]; } RadiancePush;   // cortao_radiance.comp
typedef struct { float size[4]; } SizePush;                                // vbgi_denoise.comp: w, h, tap spacing
typedef struct { float m[16], p[4], opt[4]; } TemporalPush;                // vbgi_temporal.comp

// The push blocks' sizes, as their shaders declare them (a drift would shift every field after it)
_Static_assert(sizeof(PrepassPush) == 48, "cortao_prepass.comp Push");
_Static_assert(sizeof(MainPush) == 112, "cortao_main.comp and cortao_gi_main.comp Push");
_Static_assert(sizeof(FilterPush) == 32, "cortao_filter.comp Push");
_Static_assert(sizeof(ApplyPush) == 96, "cortao_apply.comp Push");
_Static_assert(sizeof(CompositePush) == 32, "cortao_composite.comp Push");
_Static_assert(sizeof(RadiancePush) == 16, "cortao_radiance.comp Push");
_Static_assert(sizeof(SizePush) == 16, "vbgi_denoise.comp Push");
_Static_assert(sizeof(TemporalPush) == 96, "vbgi_temporal.comp Push");

static struct {
    int ready;       // the pipelines: 0 not made, 1 made, -1 failed
    int traced_ready;   // the traced bounce light's (P_RADIANCE .. P_BTEMPORAL), likewise; made when it first runs
    SsfxPass pass[P_COUNT];
    VkFormat ao_format;   // R8_UNORM where the device stores into it, else R32_SFLOAT
    uint32_t w, h;        // the images' size
    uint32_t pw, ph;      // the packed buffer's: the screen rounded up to a multiple of 1 << (AO_MIPS - 1), so that a
                          // texel of every mip covers whole pixels and normalised coordinates line up across the mips
    VkImage packed, ao, aof, hist[2];
    VmaAllocation packed_mem, ao_mem, aof_mem, hist_mem[2];
    VkImageView packed_all, packed_mip[AO_MIPS], ao_view, aof_view, hist_view[2];
    int cur, hist_ok, fresh;
    int made;   // the history image that holds this frame's term
    uint64_t hist_frame;   // the SsfxFrame.frame of the last apply: the frame whose term the history holds
    // REKARINA_AO_BOUNCE=traced only (bounce_images): the radiance pyramid, the packed buffer's size and mips with a
    // storage view per mip, the raw bounce light at the mask's size, the denoise's intermediate (btmp) and the bounce's
    // two histories (bhist; the averaged bounce light the composite reads)
    VkImage pyr, bounce, btmp, bhist[2];
    VmaAllocation pyr_mem, bounce_mem, btmp_mem, bhist_mem[2];
    VkImageView pyr_all, pyr_mip[AO_MIPS], bounce_view, btmp_view, bhist_view[2];
    int bounce_fresh;
    int bounce_made;       // 1 from a whole set's making (bounce_images) to its drop (drop_bounce), which it logs
    int bcur, bhist_ok;    // bhist: the one this frame writes; 1 when the other holds an averaged bounce
    int bmade;             // the bhist image that holds this frame's averaged bounce light
    uint64_t bhist_frame;  // the SsfxFrame.frame of the last bounce temporal pass
    uint64_t pending;   // SsfxFrame.frame + 1 of a traced mask whose main pass waits for the composite (0: none)
    uint64_t ran;
    int told_on, told_images, told_scene, told_composite, told_bounce;
    // REKARINA_AO_DUMP=<n>: the n-th frame's mask red and our averaged term, read back as PNGs
    uint64_t dump_at;
    VkBuffer dump_buf;
    VmaAllocation dump_mem;
    uint8_t *dump_ptr;
    uint32_t dump_w, dump_h;
} A;

// ---- REKARINA_AO_DUMP=<n> (a test tool): at the n-th frame the passes run, the mask's red (the game's own half-size
// occlusion, which its lighting gives the sun alone) and our averaged term are copied out; 30 frames later, when the GPU
// is long past them, they are written as grey PNGs into REKARINA_SHOTS_DIR (else the working folder): ao_mask_red.png
// and ao_term.png. The copy is made where the term is (filter_apply): at the mask's moment, and with
// REKARINA_AO_BOUNCE=traced at the composite's, so the n-th frame is the n-th that got as far as its composite.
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

#define BIND SSFX_BIND
#define WRITE SSFX_WRITE

static int pipelines(void) {
    if (A.ready) return A.ready > 0;
    A.ready = -1;
    const VkCtx *c = vk_ctx();
    static const VkDescriptorSetLayoutBinding pre[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1), BIND(1, STORAGE_IMAGE, AO_MIPS),
                                                       BIND(2, COMBINED_IMAGE_SAMPLER, 1)};
    static const VkDescriptorSetLayoutBinding mainb[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                         BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding filt[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                        BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding app[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1), BIND(1, COMBINED_IMAGE_SAMPLER, 1),
                                                       BIND(2, COMBINED_IMAGE_SAMPLER, 1), BIND(3, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding comp[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                        BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1),
                                                        BIND(3, COMBINED_IMAGE_SAMPLER, 1)};
    if (!ssfx_make_pass(&A.pass[P_PREPASS], pre, 3, sizeof(PrepassPush), cortao_prepass_spv, sizeof cortao_prepass_spv) ||
        !ssfx_make_pass(&A.pass[P_MAIN], mainb, 3, sizeof(MainPush), cortao_main_spv, sizeof cortao_main_spv) ||
        !ssfx_make_pass(&A.pass[P_FILTER], filt, 3, sizeof(FilterPush), cortao_filter_spv, sizeof cortao_filter_spv) ||
        !ssfx_make_pass(&A.pass[P_APPLY], app, 4, sizeof(ApplyPush), cortao_apply_spv, sizeof cortao_apply_spv) ||
        !ssfx_make_pass(&A.pass[P_COMPOSITE], comp, 4, sizeof(CompositePush), cortao_composite_spv,
                        sizeof cortao_composite_spv)) {
        rt_log("vk: CORTAO ambient occlusion off: its pipelines could not be created");
        return 0;
    }
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R8_UNORM, &fp);
    A.ao_format = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ? VK_FORMAT_R8_UNORM
                                                                                     : VK_FORMAT_R32_SFLOAT;
    return (A.ready = 1);
}

// The traced bounce light's passes, made the first time it runs: without it, CORTAO makes and runs what it did before.
static int traced_pipelines(void) {
    if (A.traced_ready) return A.traced_ready > 0;
    A.traced_ready = -1;
    static const VkDescriptorSetLayoutBinding rad[] = {BIND(0, STORAGE_IMAGE, 1), BIND(1, COMBINED_IMAGE_SAMPLER, 1),
                                                       BIND(2, COMBINED_IMAGE_SAMPLER, 1), BIND(3, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding two[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                       BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding three[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                         BIND(1, COMBINED_IMAGE_SAMPLER, 1),
                                                         BIND(2, COMBINED_IMAGE_SAMPLER, 1), BIND(3, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding gim[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                       BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1),
                                                       BIND(3, COMBINED_IMAGE_SAMPLER, 1), BIND(4, STORAGE_IMAGE, 1)};
    if (!ssfx_make_pass(&A.pass[P_RADIANCE], rad, 4, sizeof(RadiancePush), cortao_radiance_spv,
                        sizeof cortao_radiance_spv) ||
        !ssfx_make_pass(&A.pass[P_GI_MAIN], gim, 5, sizeof(MainPush), cortao_gi_main_spv, sizeof cortao_gi_main_spv) ||
        !ssfx_make_pass(&A.pass[P_BDENOISE], two, 3, sizeof(SizePush), vbgi_denoise_spv, sizeof vbgi_denoise_spv) ||
        !ssfx_make_pass(&A.pass[P_BTEMPORAL], three, 4, sizeof(TemporalPush), vbgi_temporal_spv,
                        sizeof vbgi_temporal_spv)) {
        rt_log("vk: CORTAO's traced bounce light off: its pipelines could not be created");
        return 0;
    }
    return (A.traced_ready = 1);
}

// The traced bounce light's images go once the GPU is past them, or at once (now); a main pass left for the
// composite cannot run without them. Logged only when a whole set was made, so that a run's log pairs each drop with
// the "traced bounce light at" line of its making (bounce_images); a making that fails part way, retried each frame,
// logs nothing here.
static void drop_bounce(int now) {
    if (A.bounce_made) rt_log("vk: CORTAO traced bounce light: its images dropped");
    for (int i = 0; i < AO_MIPS; i++) ssfx_drop_view(now, &A.pyr_mip[i]);
    ssfx_drop_image(now, &A.pyr, &A.pyr_mem, &A.pyr_all);
    ssfx_drop_image(now, &A.bounce, &A.bounce_mem, &A.bounce_view);
    ssfx_drop_image(now, &A.btmp, &A.btmp_mem, &A.btmp_view);
    for (int i = 0; i < 2; i++) ssfx_drop_image(now, &A.bhist[i], &A.bhist_mem[i], &A.bhist_view[i]);
    A.pending = 0, A.bhist_ok = 0, A.bounce_fresh = 0, A.bounce_made = 0;
}

// The bounce left traced, or CORTAO went off while it was (vk_ssfx.c vk_ssfx_settings, which runs at every pass end,
// vk_maskfilter.c): its images go once the GPU is past them, so the drop is safe at any moment. A change between a
// frame's mask and its composite clears A.pending: that frame gets no CORTAO composite and the next frame's occlusion
// starts without history, a one-frame transient on a settings change. Entering traced makes the images afresh, with no
// bounce history (bounce_images).
void vk_cortao_drop_bounce(void) { drop_bounce(0); }

// The images and their views go once the GPU is past them, or at once (now: the device is idle, at its release).
static void drop_images(int now) {
    drop_bounce(now);
    for (int i = 0; i < AO_MIPS; i++) ssfx_drop_view(now, &A.packed_mip[i]);
    ssfx_drop_image(now, &A.packed, &A.packed_mem, &A.packed_all);
    ssfx_drop_image(now, &A.ao, &A.ao_mem, &A.ao_view);
    ssfx_drop_image(now, &A.aof, &A.aof_mem, &A.aof_view);
    for (int i = 0; i < 2; i++) ssfx_drop_image(now, &A.hist[i], &A.hist_mem[i], &A.hist_view[i]);
    A.w = A.h = 0, A.hist_ok = 0;
}

// The images at the mask's size (made again when it changes; the old ones go once the GPU is past them).
static int images(uint32_t w, uint32_t h) {
    if (A.w == w && A.h == h && A.packed) return 1;
    const VkCtx *c = vk_ctx();
    drop_images(0);
    const uint32_t step = 1u << (AO_MIPS - 1);
    A.pw = (w + step - 1) / step * step, A.ph = (h + step - 1) / step * step;
    if (!ssfx_make_image(VK_FORMAT_R32_UINT, A.pw, A.ph, AO_MIPS, &A.packed, &A.packed_mem, &A.packed_all) ||
        !ssfx_make_image(A.ao_format, w, h, 1, &A.ao, &A.ao_mem, &A.ao_view) ||
        !ssfx_make_image(A.ao_format, w, h, 1, &A.aof, &A.aof_mem, &A.aof_view) ||
        !ssfx_make_image(A.ao_format, w, h, 1, &A.hist[0], &A.hist_mem[0], &A.hist_view[0]) ||
        !ssfx_make_image(A.ao_format, w, h, 1, &A.hist[1], &A.hist_mem[1], &A.hist_view[1]))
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

// The traced bounce light's images, for the w x h mask that images() made the rest for: the radiance pyramid (the
// packed buffer's size and mips, a storage view per mip), the raw bounce light, the denoise's intermediate and the two
// histories. images() drops them with the rest when the size changes, vk_cortao_drop_bounce when the bounce leaves
// traced. Made afresh, they hold no bounce history (bhist_ok 0).
static int bounce_images(uint32_t w, uint32_t h) {
    if (A.pyr) return 1;
    const VkCtx *c = vk_ctx();
    const VkFormat f = VK_FORMAT_R16G16B16A16_SFLOAT;
    if (!ssfx_make_image(f, A.pw, A.ph, AO_MIPS, &A.pyr, &A.pyr_mem, &A.pyr_all) ||
        !ssfx_make_image(f, w, h, 1, &A.bounce, &A.bounce_mem, &A.bounce_view) ||
        !ssfx_make_image(f, w, h, 1, &A.btmp, &A.btmp_mem, &A.btmp_view) ||
        !ssfx_make_image(f, w, h, 1, &A.bhist[0], &A.bhist_mem[0], &A.bhist_view[0]) ||
        !ssfx_make_image(f, w, h, 1, &A.bhist[1], &A.bhist_mem[1], &A.bhist_view[1]))
        goto fail;
    for (uint32_t i = 0; i < AO_MIPS; i++) {
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = A.pyr,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, i, 1, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &A.pyr_mip[i]) != VK_SUCCESS) goto fail;
    }
    A.bounce_fresh = 1, A.bounce_made = 1, A.bhist_ok = 0, A.bcur = 0;
    rt_log("vk: CORTAO traced bounce light at %ux%u, radiance pyramid %ux%u", w, h, A.pw, A.ph);
    return 1;
fail:
    drop_bounce(0);
    if (!A.told_bounce++)
        rt_log("vk: CORTAO's traced bounce light skipped: its %ux%u images could not be made (the occlusion runs "
               "alone)", w, h);
    return 0;
}

// CORTAO's main pass parameters for frame f (cortao/CORTAOParameters.h populateMainPassParameters, ported), then the
// glue's own.
static MainPush main_push(const SsfxFrame *f) {
    const uint32_t w = f->w, h = f->h;
    const SsfxCamera *cam = &f->cam;
    const float invX = 1.0f / cam->proj_x, invY = 1.0f / cam->proj_y;
    float r = 2.0f * fabsf(invY) * AO_MAX_SCREEN_RADIUS;
    MainPush mp = {.packed_resolution = w | h << 16, .random_seed = f->seed,
                   .normal_bias = fabsf(invX) / (float)w * sqrtf(2.0f), .radius = (float)f->set->radius_cm / 100.0f,
                   .max_apparent_circle_radius_coefficient = r / sqrtf(r * r + 1.0f),
                   .mip_bias = log2f(fabsf(cam->proj_y) * (float)h * 0.5f) + AO_MIP_BIAS,
                   .inverse_max_slope_compensation = 1.0f / AO_MAX_SLOPE, .backface_threshold = AO_BACKFACE_THRESHOLD,
                   .backface_boost = AO_BACKFACE_BOOST,
                   .lin = {cam->depth_scale, cam->depth_offset, cam->sky, (float)w / (float)A.pw},
                   .pad_y = (float)h / (float)A.ph};
    memcpy(mp.unproject, cam->unproject, sizeof mp.unproject);
    memcpy(mp.project, cam->project, sizeof mp.project);
    return mp;
}

// Passes 3 and 4: CORTAO's filter and the temporal average of the main pass's occlusion (A.ao) into this frame's
// history image (A.made), at the mask's moment, or at the composite's when the bounce is traced. Last frame's history
// is blended in only when it holds last frame's term (vk_ssfx_pure.h vbgi_history_ok): with the bounce traced, a frame
// whose composite found no lit picture made none.
static void filter_apply(VkExec *ex, const SsfxFrame *f) {
    const uint32_t w = f->w, h = f->h;
    const SsfxCamera *cam = &f->cam;
    FilterPush fp = {w | h << 16, AO_FILTER_DEPTH, AO_FILTER_NORMAL, 0, {(float)A.pw, (float)A.ph}, {0}};
    const int hist = vbgi_history_ok(f->have_reproj, A.hist_ok, A.hist_frame, f->frame);
    ApplyPush ap = {{0}, {(float)w, (float)h, AO_HIST_WEIGHT, hist ? 1.0f : 0.0f},
                    {0, 0, cam->sky, f->minus_w ? 1.0f : 0.0f}};
    if (f->have_reproj) memcpy(ap.m, f->reproj, sizeof ap.m);

    VkCommandBuffer cb = ex->cb;
    VkDescriptorImageInfo zi = {f->near_clamp, f->zview, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo pk = {f->near_border, A.packed_all, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ao_r = {f->near_border, A.ao_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo aof_w = {VK_NULL_HANDLE, A.aof_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w3[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &pk), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &ao_r),
                                  WRITE(2, STORAGE_IMAGE, 1, &aof_w)};
    ssfx_push(cb, &A.pass[P_FILTER], 3, w3, &fp, sizeof fp);
    vkCmdDispatch(cb, (w / 2 + 8) / 8, (h / 2 + 8) / 8, 1);   // a thread per 2x2 block, the blocks offset by one pixel
    ssfx_barrier(cb);

    int o = A.cur, hp = o ^ 1;   // write hist[o], read last frame's hist[hp]
    VkDescriptorImageInfo aof_r = {f->near_clamp, A.aof_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo hi = {f->lin_clamp, A.hist_view[hp], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ho = {VK_NULL_HANDLE, A.hist_view[o], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w4[4] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &aof_r), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &hi),
                                  WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &zi), WRITE(3, STORAGE_IMAGE, 1, &ho)};
    ssfx_push(cb, &A.pass[P_APPLY], 4, w4, &ap, sizeof ap);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);   // the composite reads the term
    int dump = A.dump_at && A.ran + 1 == A.dump_at && !A.dump_buf && dump_begin(w, h);
    if (dump) {
        dump_copy(cb, f->mask.image, f->mask.level, f->mask.base_layer, 0);
        dump_copy(cb, A.hist[o], 0, 0, (VkDeviceSize)w * h * 4);
        ssfx_barrier(cb);
    }
    if (A.dump_buf && A.ran + 1 == A.dump_at + 30) dump_write();

    ex->recorded += 13;
    A.cur = hp, A.hist_ok = 1, A.made = o, A.hist_frame = f->frame;
    if (++A.ran % 6000 == 0) rt_log("vk: CORTAO ambient occlusion ran %llu frames", (unsigned long long)A.ran);
}

// vk_ssfx.c vk_ssfx_mask, the replay thread, after the normals: the frame's term into one of the history images. With
// the bounce traced, only the packed buffer: the rest needs this frame's lit picture (vk_cortao_composite).
int vk_cortao_mask(VkExec *ex, const SsfxFrame *f) {
    if (!pipelines() || !images(f->w, f->h)) return 0;
    int traced = f->set->bounce == SSFX_BOUNCE_TRACED;
    // without its pipelines or images (each logged once), this frame runs as off
    if (traced && (!traced_pipelines() || !bounce_images(f->w, f->h))) traced = 0;
    const char *d = cfg_get("REKARINA_AO_DUMP");
    if (d && *d && !A.dump_at && !A.dump_buf) A.dump_at = strtoull(d, NULL, 10);
    const uint32_t w = f->w, h = f->h;
    const SsfxCamera *cam = &f->cam;
    PrepassPush pp = {A.pw | A.ph << 16, cam->depth_scale, cam->depth_offset, f->seed, AO_MIPS, {0},
                      {(float)w, (float)h, 0, 0}};
    if (!A.told_on) {
        A.told_on = 1;
        rt_log("vk: CORTAO ambient occlusion on a %ux%u mask: projection %.4f %.4f, off-centre %.5f %.5f, depth to "
               "1/distance %g d + %g, sky at %.0f", w, h, cam->proj_x, cam->proj_y, cam->off_x, cam->off_y,
               cam->depth_scale, cam->depth_offset, cam->sky);
    }

    VkCommandBuffer cb = ex->cb;
    if (A.fresh) {
        VkImage imgs[5] = {A.packed, A.ao, A.aof, A.hist[0], A.hist[1]};
        ssfx_first_layouts(cb, imgs, 5), A.fresh = 0;
    }
    if (A.bounce_fresh) {
        VkImage imgs[5] = {A.pyr, A.bounce, A.btmp, A.bhist[0], A.bhist[1]};
        ssfx_first_layouts(cb, imgs, 5), A.bounce_fresh = 0;
    }
    VkDescriptorImageInfo zi = {f->near_clamp, f->zview, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n0r = {f->near_clamp, f->normal_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mips[AO_MIPS];
    for (int i = 0; i < AO_MIPS; i++) mips[i] = (VkDescriptorImageInfo){VK_NULL_HANDLE, A.packed_mip[i], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w1[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &zi), WRITE(1, STORAGE_IMAGE, AO_MIPS, mips),
                                  WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &n0r)};
    ssfx_push(cb, &A.pass[P_PREPASS], 3, w1, &pp, sizeof pp);
    vkCmdDispatch(cb, A.pw / 8, A.ph / 8, 1);   // the padding too: it is written as sky
    ssfx_barrier(cb);
    ex->recorded += 6;
    if (traced) {
        A.pending = f->frame + 1;
        return 1;
    }

    MainPush mp = main_push(f);
    VkDescriptorImageInfo pk = {f->near_border, A.packed_all, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ao_w = {VK_NULL_HANDLE, A.ao_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w2[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &pk), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &n0r),
                                  WRITE(2, STORAGE_IMAGE, 1, &ao_w)};
    ssfx_push(cb, &A.pass[P_MAIN], 3, w2, &mp, sizeof mp);
    vkCmdDispatch(cb, (w + 15) / 16, (h + 15) / 16, 1);
    ssfx_barrier(cb);
    ex->recorded += 5;
    filter_apply(ex, f);
    return 1;
}

// The raw bounce light (A.bounce) smoothed over space and time with the visibility bitmask's passes
// (runtime/vk_vbgi.c vk_vbgi_composite records the same two): vbgi_denoise.comp twice, raw -> btmp at tap spacing 1, then btmp -> raw at
// 2 (edge-avoiding a-trous, Dammertz et al. 2010: the second pass reaches twice as far with the same 25 taps), then
// vbgi_temporal.comp, raw and last frame's bhist -> this frame's bhist (A.bmade), which the composite reads. The
// geometry of both is the normals' view (distance in w, 0 on the sky), the layout vk_vbgi.c's half-size one has.
static void bounce_filter(VkExec *ex, const SsfxFrame *f) {
    const uint32_t w = f->w, h = f->h;
    const SsfxCamera *cam = &f->cam;
    VkCommandBuffer cb = ex->cb;
    VkDescriptorImageInfo geo = {f->near_clamp, f->normal_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo raw_r = {f->near_clamp, A.bounce_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo raw_w = {VK_NULL_HANDLE, A.bounce_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo tmp_r = {f->near_clamp, A.btmp_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo tmp_w = {VK_NULL_HANDLE, A.btmp_view, VK_IMAGE_LAYOUT_GENERAL};

    // raw -> btmp at spacing 1, then btmp -> raw at spacing 2; the barrier between them also orders the second pass's
    // writes of raw after the first one's reads of it
    VkWriteDescriptorSet d1[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &raw_r), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &geo),
                                  WRITE(2, STORAGE_IMAGE, 1, &tmp_w)};
    SizePush dp = {{(float)w, (float)h, 1, 0}};
    ssfx_push(cb, &A.pass[P_BDENOISE], 3, d1, &dp, sizeof dp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);
    VkWriteDescriptorSet d2[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &tmp_r), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &geo),
                                  WRITE(2, STORAGE_IMAGE, 1, &raw_w)};
    dp.size[2] = 2;
    ssfx_push(cb, &A.pass[P_BDENOISE], 3, d2, &dp, sizeof dp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);

    int o = A.bcur, hp = o ^ 1;   // write bhist[o], read last frame's bhist[hp]
    VkDescriptorImageInfo hi = {f->lin_clamp, A.bhist_view[hp], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ho = {VK_NULL_HANDLE, A.bhist_view[o], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet d3[4] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &raw_r), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &hi),
                                  WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &geo), WRITE(3, STORAGE_IMAGE, 1, &ho)};
    const int hist = vbgi_history_ok(f->have_reproj, A.bhist_ok, A.bhist_frame, f->frame);
    TemporalPush tp = {{0}, {(float)w, (float)h, AO_BOUNCE_HIST_WEIGHT, hist ? 1.0f : 0.0f},
                       {cam->depth_scale, cam->depth_offset, f->minus_w ? 1.0f : 0.0f, 0}};
    if (f->have_reproj) memcpy(tp.m, f->reproj, sizeof tp.m);
    ssfx_push(cb, &A.pass[P_BTEMPORAL], 4, d3, &tp, sizeof tp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);   // the composite reads the averaged bounce light
    ex->recorded += 12;
    A.bcur = hp, A.bhist_ok = 1, A.bmade = o, A.bhist_frame = f->frame;
}

// The bounce traced, at the composite's moment, once the lit picture (sv, storable) is done: the passes this frame's
// mask left. The radiance pyramid one mip at a time, each mip read by the next; CORTAO's main pass with the bounce
// gathered from its occluders (cortao_gi_main.comp: the same occlusion as cortao_main.comp); then the occlusion's
// filter and apply, as at the mask's moment without the bounce.
static void traced_passes(VkExec *ex, const SsfxFrame *f, VkImageView sv) {
    VkCommandBuffer cb = ex->cb;
    VkDescriptorImageInfo lit = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo pk = {f->near_border, A.packed_all, VK_IMAGE_LAYOUT_GENERAL};
    // the packed buffer's sampler: the main pass reads the pyramid at the texel and mip it reads the occluder from
    VkDescriptorImageInfo pyr = {f->near_border, A.pyr_all, VK_IMAGE_LAYOUT_GENERAL};
    for (uint32_t l = 0; l < AO_MIPS; l++) {
        const uint32_t lw = A.pw >> l, lh = A.ph >> l;   // whole: the buffer is padded to 1 << (AO_MIPS - 1)
        VkDescriptorImageInfo out = {VK_NULL_HANDLE, A.pyr_mip[l], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet wr[4] = {WRITE(0, STORAGE_IMAGE, 1, &lit), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &pk),
                                      WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &pyr), WRITE(3, STORAGE_IMAGE, 1, &out)};
        RadiancePush rp = {l, 0, {(float)f->w, (float)f->h}};
        ssfx_push(cb, &A.pass[P_RADIANCE], 4, wr, &rp, sizeof rp);
        vkCmdDispatch(cb, (lw + 7) / 8, (lh + 7) / 8, 1);
        ssfx_barrier(cb);   // the next mip reads this one, the main pass all of them
    }

    MainPush mp = main_push(f);
    VkDescriptorImageInfo n0r = {f->near_clamp, f->normal_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ao_w = {VK_NULL_HANDLE, A.ao_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo bo_w = {VK_NULL_HANDLE, A.bounce_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w2[5] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &pk), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &n0r),
                                  WRITE(2, STORAGE_IMAGE, 1, &ao_w), WRITE(3, COMBINED_IMAGE_SAMPLER, 1, &pyr),
                                  WRITE(4, STORAGE_IMAGE, 1, &bo_w)};
    ssfx_push(cb, &A.pass[P_GI_MAIN], 5, w2, &mp, sizeof mp);
    vkCmdDispatch(cb, (f->w + 15) / 16, (f->h + 15) / 16, 1);
    ssfx_barrier(cb);
    ex->recorded += AO_MIPS * 4 + 4;
    filter_apply(ex, f);
    bounce_filter(ex, f);
}

// vk_ssfx.c vk_ssfx_pass_begin: this frame's averaged term darkens the lit picture (lit) before the pass that draws
// the fog over it begins. With the bounce traced, the passes this frame's mask left run first, against that picture,
// and the bounce light is added.
void vk_cortao_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit) {
    const VkExecTarget *t = lit, *mk = &f->mask;
    const int traced = A.pending == f->frame + 1;   // this frame's mask ran the prepass alone
    A.pending = 0;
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
    ssfx_barrier(cb);   // the lit passes' writes
    if (traced) traced_passes(ex, f, sv);
    if (!A.hist_ok || A.hist_frame != f->frame) return;   // no term was made for this frame
    VkDescriptorImageInfo ai = {f->near_clamp, A.hist_view[A.made], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mi = {f->near_clamp, mv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo si = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
    // the bounce light: the averaged one (bounce_filter); without it the term again, which the mode leaves
    // unread
    VkDescriptorImageInfo bi = {f->near_clamp, traced ? A.bhist_view[A.bmade] : A.hist_view[A.made], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[4] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &ai), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &mi),
                                  WRITE(2, STORAGE_IMAGE, 1, &si), WRITE(3, COMBINED_IMAGE_SAMPLER, 1, &bi)};
    // The bounce mode as this frame ran (0 off, 1 fit, 2 traced: only when its passes ran); the bounce light alone
    // (debug 2) shows the occlusion on a frame without it.
    const int mode = traced ? 2 : f->set->bounce == SSFX_BOUNCE_FIT ? 1 : 0;
    const int debug = f->set->debug == 2 && mode != 2 ? 1 : f->set->debug;
    CompositePush cp = {{(float)w, (float)h, (float)f->set->strength / 100.0f, (float)debug},
                        {AO_SUNLIT_KEEP, (float)mode, (float)f->set->gi_strength / 100.0f, 0}};
    ssfx_push(cb, &A.pass[P_COMPOSITE], 4, wr, &cp, sizeof cp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);   // the pass that follows draws over the darkened picture
    ex->recorded += 6;
    if (!A.told_composite++) rt_log("vk: CORTAO ambient occlusion composited into a %ux%u lit picture", w, h);
}

void vk_cortao_drop(void) { drop_images(0); }

void vk_cortao_release(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    drop_images(1);
    if (A.dump_buf) vmaDestroyBuffer(c->vma, A.dump_buf, A.dump_mem);
    A.dump_buf = VK_NULL_HANDLE, A.dump_mem = NULL, A.dump_ptr = NULL;
    for (int i = 0; i < P_COUNT; i++) ssfx_destroy_pass(&A.pass[i]);
    A.ready = A.traced_ready = 0;
}
#else   // TotK: not wired to its frame
int vk_cortao_mask(VkExec *ex, const SsfxFrame *f) { (void)ex, (void)f; return 0; }
void vk_cortao_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit) { (void)ex, (void)f, (void)lit; }
void vk_cortao_drop(void) {}
void vk_cortao_drop_bounce(void) {}
void vk_cortao_release(void) {}
#endif

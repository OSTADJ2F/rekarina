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
//      pixel (REKARINA_AO_DEBUG=1: the picture is the term in grey).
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
#include "cortao_main_spv.h"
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

enum { P_PREPASS, P_MAIN, P_FILTER, P_APPLY, P_COMPOSITE, P_COUNT };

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

static struct {
    int ready;       // the pipelines: 0 not made, 1 made, -1 failed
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
    uint64_t ran;
    int told_images, told_scene, told_composite;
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
                                                        BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    if (!ssfx_make_pass(&A.pass[P_PREPASS], pre, 3, sizeof(PrepassPush), cortao_prepass_spv, sizeof cortao_prepass_spv) ||
        !ssfx_make_pass(&A.pass[P_MAIN], mainb, 3, sizeof(MainPush), cortao_main_spv, sizeof cortao_main_spv) ||
        !ssfx_make_pass(&A.pass[P_FILTER], filt, 3, sizeof(FilterPush), cortao_filter_spv, sizeof cortao_filter_spv) ||
        !ssfx_make_pass(&A.pass[P_APPLY], app, 4, sizeof(ApplyPush), cortao_apply_spv, sizeof cortao_apply_spv) ||
        !ssfx_make_pass(&A.pass[P_COMPOSITE], comp, 3, sizeof(CompositePush), cortao_composite_spv,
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

// The images and their views go once the GPU is past them, or at once (now: the device is idle, at its release).
static void drop_images(int now) {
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

// vk_ssfx.c vk_ssfx_mask, the replay thread, after the normals: the frame's term into one of the history images.
int vk_cortao_mask(VkExec *ex, const SsfxFrame *f) {
    if (!pipelines() || !images(f->w, f->h)) return 0;
    const char *d = cfg_get("REKARINA_AO_DUMP");
    if (d && *d && !A.dump_at && !A.dump_buf) A.dump_at = strtoull(d, NULL, 10);
    const uint32_t w = f->w, h = f->h;
    const SsfxCamera *cam = &f->cam;
    const uint32_t res = w | h << 16;
    PrepassPush pp = {A.pw | A.ph << 16, cam->depth_scale, cam->depth_offset, f->seed, AO_MIPS, {0},
                      {(float)w, (float)h, 0, 0}};
    const float invX = 1.0f / cam->proj_x, invY = 1.0f / cam->proj_y;
    float r = 2.0f * fabsf(invY) * AO_MAX_SCREEN_RADIUS;
    MainPush mp = {.packed_resolution = res, .random_seed = f->seed, .normal_bias = fabsf(invX) / (float)w * sqrtf(2.0f),
                   .radius = (float)f->set->radius_cm / 100.0f,
                   .max_apparent_circle_radius_coefficient = r / sqrtf(r * r + 1.0f),
                   .mip_bias = log2f(fabsf(cam->proj_y) * (float)h * 0.5f) + AO_MIP_BIAS,
                   .inverse_max_slope_compensation = 1.0f / AO_MAX_SLOPE, .backface_threshold = AO_BACKFACE_THRESHOLD,
                   .backface_boost = AO_BACKFACE_BOOST,
                   .lin = {cam->depth_scale, cam->depth_offset, cam->sky, (float)w / (float)A.pw},
                   .pad_y = (float)h / (float)A.ph};
    memcpy(mp.unproject, cam->unproject, sizeof mp.unproject);
    memcpy(mp.project, cam->project, sizeof mp.project);
    FilterPush fp = {res, AO_FILTER_DEPTH, AO_FILTER_NORMAL, 0, {(float)A.pw, (float)A.ph}, {0}};
    ApplyPush ap = {{0}, {(float)w, (float)h, AO_HIST_WEIGHT, f->have_reproj && A.hist_ok ? 1.0f : 0.0f},
                    {0, 0, cam->sky, f->minus_w ? 1.0f : 0.0f}};
    if (f->have_reproj) memcpy(ap.m, f->reproj, sizeof ap.m);
    if (!A.ran)
        rt_log("vk: CORTAO ambient occlusion on a %ux%u mask: projection %.4f %.4f, off-centre %.5f %.5f, depth to "
               "1/distance %g d + %g, sky at %.0f", w, h, cam->proj_x, cam->proj_y, cam->off_x, cam->off_y,
               cam->depth_scale, cam->depth_offset, cam->sky);

    VkCommandBuffer cb = ex->cb;
    if (A.fresh) {
        VkImage imgs[5] = {A.packed, A.ao, A.aof, A.hist[0], A.hist[1]};
        ssfx_first_layouts(cb, imgs, 5), A.fresh = 0;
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

    VkDescriptorImageInfo pk = {f->near_border, A.packed_all, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ao_w = {VK_NULL_HANDLE, A.ao_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w2[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &pk), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &n0r),
                                  WRITE(2, STORAGE_IMAGE, 1, &ao_w)};
    ssfx_push(cb, &A.pass[P_MAIN], 3, w2, &mp, sizeof mp);
    vkCmdDispatch(cb, (w + 15) / 16, (h + 15) / 16, 1);
    ssfx_barrier(cb);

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

    ex->recorded += 24;
    A.cur = hp, A.hist_ok = 1, A.made = o;
    if (++A.ran % 6000 == 0) rt_log("vk: CORTAO ambient occlusion ran %llu frames", (unsigned long long)A.ran);
    return 1;
}

// vk_ssfx.c vk_ssfx_pass_begin: this frame's averaged term darkens the lit picture (lit) before the pass that draws
// the fog over it begins.
void vk_cortao_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit) {
    const VkExecTarget *t = lit, *mk = &f->mask;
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
    VkDescriptorImageInfo ai = {f->near_clamp, A.hist_view[A.made], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mi = {f->near_clamp, mv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo si = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &ai), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &mi),
                                  WRITE(2, STORAGE_IMAGE, 1, &si)};
    CompositePush cp = {{(float)w, (float)h, (float)f->set->strength / 100.0f, f->set->debug ? 1.0f : 0.0f},
                        // The mode is 1 for the fit only: "traced" has no pass yet and acts as "off" until its own
                        // task pushes the full mode (0 off, 1 fit, 2 traced).
                        {AO_SUNLIT_KEEP, f->set->bounce == SSFX_BOUNCE_FIT ? 1.0f : 0.0f,
                         (float)f->set->gi_strength / 100.0f, 0}};
    ssfx_push(cb, &A.pass[P_COMPOSITE], 3, wr, &cp, sizeof cp);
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
    A.ready = 0;
}
#else   // TotK: not wired to its frame
int vk_cortao_mask(VkExec *ex, const SsfxFrame *f) { (void)ex, (void)f; return 0; }
void vk_cortao_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit) { (void)ex, (void)f, (void)lit; }
void vk_cortao_drop(void) {}
void vk_cortao_release(void) {}
#endif

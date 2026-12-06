// OoT's screen-space ambient occlusion: what its two methods share, and the choice between them. REKARINA_AO switches
// it on; REKARINA_AO_METHOD picks CORTAO (vk_cortao.c, the occlusion and, with REKARINA_AO_BOUNCE, a bounce light) or the visibility bitmask (vk_vbgi.c, occlusion
// and one bounce of light); only the chosen one runs, and the one left frees its images. REKARINA_AO_STRENGTH and
// REKARINA_AO_RADIUS apply to both, REKARINA_GI_STRENGTH to either method's bounce light; all apply at once.
//
// OoT draws forward, so there is no G-buffer and no ambient term to darken after the fact; the lighting shaders read
// the sun-shadow mask for the sun's light alone (docs/oot-notes.md, "Where the mask's red goes"). So the term darkens
// the lit picture itself, once the opaque lighting passes are done and before the fog and the see-through things are
// drawn over it. Two moments of the frame:
//   - after the sun's pass into the mask and the contact shadows (vk_maskfilter.c vk_maskfilter_pass_end calls
//     vk_ssfx_mask): the camera is read from the scene context block (rows 0-2 the view, rows 7-10 the projection:
//     vk_dlaa.c ocam_vp), a normal is rebuilt from the scene depth (cortao_normal.comp) and smoothed within each
//     surface (cortao_normal_blur.comp, across then down), and the chosen method's first passes run;
//   - at the first pass that draws over the lit picture (vk_exec.c vk_exec_pass_begin calls vk_ssfx_pass_begin): the
//     chosen method's composite.
// A frame whose projection is not of CORTAO's shape (vk_ssfx_pure.h ssfx_camera) is left as the game drew it.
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
#include "vk_ssfx.h"
#include "cortao_normal_blur_spv.h"
#include "cortao_normal_spv.h"

// ---- Helpers both methods use
int ssfx_make_pass(SsfxPass *p, const VkDescriptorSetLayoutBinding *b, uint32_t nb, uint32_t push, const uint32_t *code,
                   size_t code_size) {
    const VkCtx *c = vk_ctx();
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = nb, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &p->dsl) != VK_SUCCESS) return 0;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &p->dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &p->layout) != VK_SUCCESS) return 0;
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = code_size,
                                   .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = p->layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &p->pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

void ssfx_destroy_pass(SsfxPass *p) {
    const VkCtx *c = vk_ctx();
    if (p->pipe) vkDestroyPipeline(c->device, p->pipe, NULL);
    if (p->layout) vkDestroyPipelineLayout(c->device, p->layout, NULL);
    if (p->dsl) vkDestroyDescriptorSetLayout(c->device, p->dsl, NULL);
    p->pipe = VK_NULL_HANDLE, p->layout = VK_NULL_HANDLE, p->dsl = VK_NULL_HANDLE;
}

int ssfx_make_image(VkFormat f, uint32_t w, uint32_t h, uint32_t mips, VkImage *img, VmaAllocation *mem,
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

void ssfx_drop_view(int now, VkImageView *view) {
    if (!*view) return;
    if (now) vkDestroyImageView(vk_ctx()->device, *view, NULL);
    else vk_defer_view(*view);
    *view = VK_NULL_HANDLE;
}

void ssfx_drop_image(int now, VkImage *img, VmaAllocation *mem, VkImageView *view) {
    if (view) ssfx_drop_view(now, view);
    if (!*img) return;
    if (now) vmaDestroyImage(vk_ctx()->vma, *img, *mem);
    else vk_defer_image(*img, *mem);
    *img = VK_NULL_HANDLE, *mem = NULL;
}

void ssfx_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

void ssfx_first_layouts(VkCommandBuffer cb, const VkImage *imgs, int n) {
    VkImageMemoryBarrier2 ib[16];
    if (n > 16) n = 16;
    for (int i = 0; i < n; i++)
        ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = imgs[i],
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = (uint32_t)n,
                           .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(cb, &di);
}

void ssfx_push(VkCommandBuffer cb, const SsfxPass *p, uint32_t n, const VkWriteDescriptorSet *w, const void *pc,
               uint32_t size) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, n, w);
    vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, pc);
}

#ifdef GAME_OOT

// The normals' smoothing (cortao_normal_blur.comp): the crease angle, the largest slope of a neighbour off the centre's
// tangent plane, and the taps' spacing, one pixel per 280 of the screen's height (6 taps a side: about 2.6 % of it)
#define NRM_CREASE_DEG 40.0f
#define NRM_SLOPE_DEG 35.0f
#define NRM_STEP_DIV 280u

typedef struct { float unproject[4], lin[4], size[4]; } NormalPush;   // cortao_normal.comp
typedef struct { float unproject[4], size[4], crease[4]; } BlurPush;   // cortao_normal_blur.comp

static struct {
    unsigned seen;   // cfg_version() + 1 at the last read, 0 before
    int on;          // read by any thread
    SsfxSettings set;
    int told_bad, told_bad_bounce;
    int ready;       // the pipelines: 0 not made, 1 made, -1 failed
    SsfxPass p_normal, p_blur;
    VkSampler near_border, near_clamp, lin_clamp;
    uint32_t w, h;
    VkImage nrm[2];
    VmaAllocation nrm_mem[2];
    VkImageView nrm_view[2];
    int fresh, told_proj, told_images;
    double prev_vp[16];
    int prev_ok;
    uint32_t seed;
    SsfxFrame frame;   // this frame's, for the composite
    // the composite's moment (vk_ssfx_pass_begin): the present the term was made for, the scene depth and the mask it
    // was made with, and the lit picture once its passes were seen
    uint64_t made_frame, lit_frame, done_frame, seen_frame;
    const VkTexImage *zimg;
    VkExecTarget lit_t;
    // the lit pictures' runs of lit passes this frame (run_*), the longest so far (best_*: the later one on a tie) and
    // last frame's longest: the scene's picture, which the composite changes
    const VkTexImage *run_img, *best_img, *scene_img;
    int run_n, best_n;
} S;

int vk_ssfx_on(void) { return __atomic_load_n(&S.on, __ATOMIC_RELAXED); }

static const char *method_name(SsfxMethod m) { return m == SSFX_VBGI ? "visibility bitmask" : "CORTAO"; }

static void drop_method(SsfxMethod m) {
    if (m == SSFX_VBGI) vk_vbgi_drop();
    else vk_cortao_drop();
}

// The replay thread, once a frame: the settings again when they changed (the menu applies them at once).
void vk_ssfx_settings(void) {
    unsigned v = cfg_version() + 1;
    if (S.seen == v) return;
    int first = !S.seen;
    S.seen = v;
    const char *e = cfg_get("REKARINA_AO_DEBUG");   // 1: the picture is the occlusion in grey, 2: the bounce light
    int debug = e && *e ? (!strcmp(e, "2") ? 2 : strcmp(e, "0") ? 1 : 0) : 0;
    SsfxCfgIn in = {cfg_bool("REKARINA_AO"), cfg_get("REKARINA_AO_METHOD"), cfg_int("REKARINA_AO_STRENGTH"),
                    cfg_int("REKARINA_AO_RADIUS"), cfg_int("REKARINA_GI_STRENGTH"), debug,
                    cfg_get("REKARINA_AO_BOUNCE")};
    SsfxSettings n;
    ssfx_resolve(&in, &n);
    const SsfxSettings o = S.set;
    if (n.bad_method && !S.told_bad++)
        rt_log("vk: ambient occlusion method \"%s\" unknown: CORTAO runs", in.method ? in.method : "");
    if (n.bad_bounce && !S.told_bad_bounce++)
        rt_log("vk: ambient occlusion bounce \"%s\" unknown: off", in.bounce ? in.bounce : "");
    if (!first && n.method != o.method) {
        drop_method(o.method);   // its images and history: the next frame starts the new method afresh
        S.prev_ok = 0, S.made_frame = 0;
    }
    if (!first && o.on && o.bounce == SSFX_BOUNCE_TRACED && !(n.on && n.bounce == SSFX_BOUNCE_TRACED))
        vk_cortao_drop_bounce();   // also when this change only turns CORTAO off (resolve keeps bounce = traced then):
                                   // the images are not kept while it is off, and entering traced again makes them afresh
    if (first || n.on != o.on || n.method != o.method || n.debug != o.debug ||
        n.bounce != o.bounce)
        rt_log("vk: ambient occlusion %s%s%s%s", n.on ? "on, " : "off", n.on ? method_name(n.method) : "",
               n.on && n.debug == 1 ? " (debug: the occlusion alone)" : "",
               n.on && n.debug == 2 ? " (debug: the bounce light alone)" : "");
    if (n.on && (n.strength != o.strength || n.radius_cm != o.radius_cm || n.gi_strength != o.gi_strength ||
                 n.method != o.method || n.bounce != o.bounce)) {
        if (n.method == SSFX_VBGI)
            rt_log("vk: ambient occlusion at %d %% strength, %d cm radius, bounce light at %d %%", n.strength,
                   n.radius_cm, n.gi_strength);
        else if (n.bounce != SSFX_BOUNCE_OFF)
            rt_log("vk: ambient occlusion at %d %% strength, %d cm radius, bounce light %s at %d %%", n.strength,
                   n.radius_cm, n.bounce == SSFX_BOUNCE_FIT ? "fit" : "traced", n.gi_strength);
        else
            rt_log("vk: ambient occlusion at %d %% strength, %d cm radius", n.strength, n.radius_cm);
    }
    S.set = n;
    __atomic_store_n(&S.on, n.on, __ATOMIC_RELAXED);
}

static int pipelines(void) {
    if (S.ready) return S.ready > 0;
    S.ready = -1;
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
    if (vkCreateSampler(c->device, &sb, NULL, &S.near_border) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sc, NULL, &S.near_clamp) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &S.lin_clamp) != VK_SUCCESS)
        goto fail;
    static const VkDescriptorSetLayoutBinding one_in[] = {SSFX_BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                          SSFX_BIND(1, STORAGE_IMAGE, 1)};
    if (!ssfx_make_pass(&S.p_normal, one_in, 2, sizeof(NormalPush), cortao_normal_spv, sizeof cortao_normal_spv) ||
        !ssfx_make_pass(&S.p_blur, one_in, 2, sizeof(BlurPush), cortao_normal_blur_spv, sizeof cortao_normal_blur_spv))
        goto fail;
    return (S.ready = 1);
fail:
    rt_log("vk: ambient occlusion off: its pipelines could not be created");
    return 0;
}

static void drop_images(int now) {
    for (int i = 0; i < 2; i++) ssfx_drop_image(now, &S.nrm[i], &S.nrm_mem[i], &S.nrm_view[i]);
    S.w = S.h = 0;
}

// The normals at the mask's size (made again when it changes; the old ones go once the GPU is past them).
static int images(uint32_t w, uint32_t h) {
    if (S.w == w && S.h == h && S.nrm[0]) return 1;
    drop_images(0);
    for (int i = 0; i < 2; i++)
        if (!ssfx_make_image(VK_FORMAT_R16G16B16A16_SFLOAT, w, h, 1, &S.nrm[i], &S.nrm_mem[i], &S.nrm_view[i])) {
            drop_images(0);
            if (!S.told_images++) rt_log("vk: ambient occlusion skipped: its %ux%u normals could not be made", w, h);
            return 0;
        }
    S.w = w, S.h = h, S.fresh = 1;
    return 1;
}

// The reprojection from this frame's clip space to last frame's into out (rows); 0 when there is none.
static int reprojection(const float *rows, float out[16]) {
    double vp[16], inv[16];
    vk_dlaa_ocam_vp(rows, vp);
    int ok = S.prev_ok && vk_dlaa_inv4(vp, inv);
    if (ok)
        for (int r = 0; r < 4; r++)
            for (int k = 0; k < 4; k++) {
                double v = 0;
                for (int j = 0; j < 4; j++) v += S.prev_vp[r * 4 + j] * inv[j * 4 + k];
                out[r * 4 + k] = (float)v;
            }
    memcpy(S.prev_vp, vp, sizeof vp);
    S.prev_ok = 1;
    return ok;
}

static uint32_t hash32(uint32_t x) {   // a frame's random seed (lowbias32)
    x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
    return x;
}

// vk_maskfilter.c vk_maskfilter_pass_end, the replay thread, after the sun's pass into the mask and the contact
// shadows: mask the mask's target, depth the scene depth attached to its first pass (the same size), rows the camera's
// scene context block (rows 0-10).
void vk_ssfx_mask(VkExec *ex, const VkExecTarget *mask, const VkExecTarget *depth, const float *rows) {
    if (!S.on || !rows || !mask->img || !depth->img || mask->is3d || mask->blocks || mask->width != depth->width ||
        mask->height != depth->height) {
        S.prev_ok = 0;
        return;
    }
    SsfxFrame *f = &S.frame;
    const int minus_w = nvn_depth_minus_w();
    if (!ssfx_camera(rows, minus_w, &f->cam)) {
        const float *P = rows + 28;
        if (!S.told_proj++)
            rt_log("vk: ambient occlusion skipped: a projection it cannot take (%g %g %g %g / %g %g %g %g / "
                   "%g %g %g %g / %g %g %g %g)", P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8], P[9], P[10],
                   P[11], P[12], P[13], P[14], P[15]);
        S.prev_ok = 0;
        return;
    }
    if (!pipelines() || !images(mask->width, mask->height)) {
        S.prev_ok = 0;
        return;
    }
    VkImageView zv = vk_exec_target_view(depth->img, depth->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT,
                                         depth->level, depth->base_layer, 1, 0);
    if (!zv) return;
    const uint32_t w = mask->width, h = mask->height;
    S.seed = hash32(S.seed + 0x9e3779b9u);
    f->w = w, f->h = h, f->minus_w = minus_w;
    f->have_reproj = reprojection(rows, f->reproj);
    f->zview = zv, f->normal_view = S.nrm_view[0];
    f->near_clamp = S.near_clamp, f->lin_clamp = S.lin_clamp, f->near_border = S.near_border;
    // The present the frame is made for, which vk_maskfilter.c vk_maskfilter_pass_end gives the mask at most once: a
    // present without it (a load, a full-screen menu, the ambient occlusion off) leaves a gap in the numbers, and no
    // history from before the gap is blended (vk_ssfx_pure.h vbgi_history_ok).
    f->frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    f->seed = S.seed, f->mask = *mask, f->set = &S.set;

    VkCommandBuffer cb = ex->cb;
    if (S.fresh) ssfx_first_layouts(cb, S.nrm, 2), S.fresh = 0;
    ssfx_barrier(cb);   // the mask passes' and the contact shadows' writes
    // the normals: rebuilt into nrm[0], smoothed across into nrm[1] and down into nrm[0]
    const SsfxCamera *cam = &f->cam;
    VkDescriptorImageInfo zi = {S.near_clamp, zv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n0w = {VK_NULL_HANDLE, S.nrm_view[0], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n1w = {VK_NULL_HANDLE, S.nrm_view[1], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n0r = {S.near_clamp, S.nrm_view[0], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo n1r = {S.near_clamp, S.nrm_view[1], VK_IMAGE_LAYOUT_GENERAL};
    NormalPush np = {{0}, {cam->depth_scale, cam->depth_offset, cam->sky, 0}, {(float)w, (float)h, 0, 0}};
    memcpy(np.unproject, cam->unproject, sizeof np.unproject);
    VkWriteDescriptorSet wn[2] = {SSFX_WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &zi), SSFX_WRITE(1, STORAGE_IMAGE, 1, &n0w)};
    ssfx_push(cb, &S.p_normal, 2, wn, &np, sizeof np);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);
    const float stride = (float)(h / NRM_STEP_DIV > 0 ? h / NRM_STEP_DIV : 1);
    BlurPush bp = {{0}, {(float)w, (float)h, stride, 0},
                   {cosf(NRM_CREASE_DEG * 3.14159265f / 180.0f), sinf(NRM_SLOPE_DEG * 3.14159265f / 180.0f), 0, 0}};
    memcpy(bp.unproject, cam->unproject, sizeof bp.unproject);
    VkWriteDescriptorSet wb[2] = {SSFX_WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &n0r), SSFX_WRITE(1, STORAGE_IMAGE, 1, &n1w)};
    ssfx_push(cb, &S.p_blur, 2, wb, &bp, sizeof bp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);
    bp.size[2] = 0, bp.size[3] = stride;
    VkWriteDescriptorSet wb2[2] = {SSFX_WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &n1r), SSFX_WRITE(1, STORAGE_IMAGE, 1, &n0w)};
    ssfx_push(cb, &S.p_blur, 2, wb2, &bp, sizeof bp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);
    ex->recorded += 10;

    int made = S.set.method == SSFX_VBGI ? vk_vbgi_mask(ex, f) : vk_cortao_mask(ex, f);
    vk_exec_draw_new_cb();   // the game's bound compute pipeline and descriptors were replaced: bind them again
    if (made) {
        S.made_frame = f->frame;
        S.zimg = depth->img;
    }
}

// ---- The composite's moment: the term changes the lit picture once the game's opaque lighting is done. The lit
// passes draw into a B10G11R11 colour of the mask's size with a D32F depth that is not the scene depth (a copy they
// test for equality against); the first later pass into that colour with the scene depth (the fog and the see-through
// things) starts the composite, before it begins. A pass of the same colour and scene depth also runs before the lit
// passes; it is ignored, since no lit pass has been seen yet that frame. The characters' skin layer is lit the same
// way, in a pass or two of its own before the scene's; the scene's picture is the one with the longest run of lit
// passes, taken from the frame before.
static int lit_pass(const VkExec *ex, const VkExecTarget **scene) {
    *scene = NULL;
    if (ex->pass_noatt || ex->depth.format != VK_FORMAT_D32_SFLOAT || !ex->depth.img || ex->depth.img == S.zimg) return 0;
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++) {
        const VkExecTarget *t = &ex->color[i];
        if (t->img && !t->level && !t->is3d && !t->blocks && t->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
            t->width == S.frame.mask.width && t->height == S.frame.mask.height) {
            *scene = t;
            return 1;
        }
    }
    return 0;
}

static int after_lit(const VkExec *ex) {
    if (ex->pass_noatt || ex->depth.img != S.zimg) return 0;
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++)
        if (ex->color[i].img == S.lit_t.img && ex->color[i].level == S.lit_t.level &&
            ex->color[i].base_layer == S.lit_t.base_layer)
            return 1;
    return 0;
}

// vk_exec.c vk_exec_pass_begin, the replay thread: a pass about to begin, its targets resolved, no pass open.
void vk_ssfx_pass_begin(VkExec *ex) {
    if (!S.on || vk_exec_ac_value || ex->in_pass) return;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    if (S.made_frame != f) return;
    if (S.seen_frame != f) {
        S.scene_img = S.seen_frame + 1 == f ? S.best_img : NULL;
        S.seen_frame = f, S.run_img = S.best_img = NULL, S.run_n = S.best_n = 0;
    }
    const VkExecTarget *scene;
    if (lit_pass(ex, &scene)) {
        S.run_n = scene->img == S.run_img ? S.run_n + 1 : 1, S.run_img = scene->img;
        if (S.run_n >= S.best_n) S.best_img = S.run_img, S.best_n = S.run_n;
        if (scene->img == S.scene_img) S.lit_t = *scene, S.lit_frame = f;
        return;
    }
    if (S.done_frame == f) return;
    if (S.lit_frame != f || !after_lit(ex)) return;
    S.done_frame = f;
    if (S.set.method == SSFX_VBGI) vk_vbgi_composite(ex, &S.frame, &S.lit_t);
    else vk_cortao_composite(ex, &S.frame, &S.lit_t);
    vk_exec_draw_new_cb();   // the game's bound compute pipeline and descriptors were replaced: bind them again
}

void vk_ssfx_release(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    vk_cortao_release();
    vk_vbgi_release();
    drop_images(1);
    ssfx_destroy_pass(&S.p_normal);
    ssfx_destroy_pass(&S.p_blur);
    VkSampler *sm[] = {&S.near_border, &S.near_clamp, &S.lin_clamp};
    for (int i = 0; i < 3; i++)
        if (*sm[i]) vkDestroySampler(c->device, *sm[i], NULL), *sm[i] = VK_NULL_HANDLE;
    S.ready = 0, S.prev_ok = 0;
}
#else   // TotK: not wired to its frame
int vk_ssfx_on(void) { return 0; }
void vk_ssfx_settings(void) {}
void vk_ssfx_mask(VkExec *ex, const VkExecTarget *mask, const VkExecTarget *depth, const float *rows) {
    (void)ex, (void)mask, (void)depth, (void)rows;
}
void vk_ssfx_pass_begin(VkExec *ex) { (void)ex; }
void vk_ssfx_release(void) {}
#endif

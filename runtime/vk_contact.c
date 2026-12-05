// Screen-space contact shadows. OoT's march into its sun-shadow mask instead: the section at the end of this file.
//
// TotK (REKARINA_CONTACT_SHADOWS, percent strength, 0 = off). TotK fills a full-resolution
// G-buffer whose targets include a B10G11R11 scene colour, an R32F linear depth (view distance / far) and a D32F depth
// (is_gbuffer), lights it in half resolution, and then composites the lighting into that scene colour in one pass
// whose only target is the scene colour, with a D16 depth that sorts pixels into material classes (is_composite).
// When the pass after the composite begins, or a dispatch or copy comes first, runtime/shaders/contact_shadow.comp
// marches each pixel a short way toward the sun through the linear depth and darkens the scene colour where the ray
// passes behind nearby geometry: the small shadows at feet, under stones and in grass that the shadow maps are too
// coarse for. Transparent surfaces, the sky and post-processing come after, untouched.
//
// Inputs from the game, read from the fragment stage's uniform block c4 bound in the composite pass (guest memory,
// so it may be one frame newer than the replay): the projection scales c4[7].x and c4[8].y, the far plane c4[14].y,
// and the first sun cascade's depth row c4[44].xyz, whose negated direction points from a view-space position toward
// the sun (the G-buffer shaders compare dot(c4[44].xyz, pos) + c4[44].w with the cascade map). The scene colour images
// get STORAGE usage when the setting is on (vk_texture.c create_tex).
#include "vk.h"

#include <math.h>
#include <string.h>

#include "cfg.h"
#include "contact_mask_spv.h"
#include "contact_shadow_spv.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "vk_exec.h"
#include "vk_rec.h"

static struct {
    int tried, ok, strength, debug, logged;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler sampler;
    const VkTexImage *scene, *depth;   // the last G-buffer's scene colour and linear depth
    uint32_t w, h;
    int pending;                       // the composite into scene ran; the march waits for the next pass
    uint64_t c4;
} C;

int vk_contact_strength(void) {
#ifdef GAME_OOT
    return 0;   // OoT's contact shadows go into its sun-shadow mask (vk_contact_mask below), not into the scene colour
#else
    if (!C.tried) {
        int s = cfg_int("REKARINA_CONTACT_SHADOWS");
        C.strength = s < 0 ? 0 : s > 100 ? 100 : s;
    }
    return C.strength;
#endif
}

static int init(VkCtx *c) {
    C.tried = 1;
    vk_contact_strength();
    if (!C.strength) return 0;
    const char *e = cfg_get("REKARINA_CONTACT_DEBUG");   // 1: the frame shows the contact shadow factor in grey
    C.debug = e && *e && strcmp(e, "0");
    C.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkDescriptorSetLayoutBinding b[2] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &C.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof contact_shadow_spv, .pCode = contact_shadow_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (!C.push || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &C.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &C.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &C.sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) {
        rt_log("vk: contact shadows off: their pipeline could not be created");
        return 0;
    }
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = C.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &C.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) {
        rt_log("vk: contact shadows off: their pipeline could not be created");
        return 0;
    }
    rt_log("vk: contact shadows on, strength %d%%%s", C.strength, C.debug ? " (debug view)" : "");
    return C.ok = 1;
}

// A G-buffer pass: a B10G11R11 scene colour, an R32F linear depth and a D32F depth, all one size, at least 640 wide.
static int is_gbuffer(const VkExec *ex, const VkTexImage **scene, const VkTexImage **depth) {
    *scene = *depth = NULL;
    if (ex->pass_noatt || ex->pass_w < 640 || ex->depth.format != VK_FORMAT_D32_SFLOAT || ex->depth.level) return 0;
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++) {
        const VkExecTarget *t = &ex->color[i];
        if (!t->image || t->level || t->width != ex->pass_w || t->height != ex->pass_h) continue;
        if (t->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && !*scene) *scene = t->img;
        if (t->format == VK_FORMAT_R32_SFLOAT && !*depth) *depth = t->img;
    }
    return *scene && *depth && ((*scene)->usage & VK_IMAGE_USAGE_STORAGE_BIT);
}

static void mem_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
}

void vk_contact_flush(VkExec *ex) {
    if (!C.pending || vk_exec_ac_value) return;   // a compute rest (async compute) is recorded: the graphics part keeps it
    C.pending = 0;
    if (ex->in_pass) return;
    const float *u = (const float *)(uintptr_t)C.c4;
    float lx = -u[44 * 4 + 0], ly = -u[44 * 4 + 1], lz = -u[44 * 4 + 2], ll = sqrtf(lx * lx + ly * ly + lz * lz);
    float px = u[7 * 4 + 0], py = u[8 * 4 + 1], zfar = u[14 * 4 + 1];
    if (!(ll > 1e-6f) || !(px > 0) || !(py > 0) || !(zfar > 1)) return;
    VkImageView in = vk_exec_target_view(C.depth, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, 0, 1, 0);
    VkImageView out = vk_exec_target_view(C.scene, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_VIEW_TYPE_2D,
                                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    if (!in || !out) return;
    VkCommandBuffer cb = ex->cb;
    float pcv[16] = {px, py, zfar, (float)C.strength / 100.0f,
                     lx / ll, ly / ll, lz / ll, 0.6f,
                     (float)C.w, (float)C.h, 1.0f / (float)C.w, 1.0f / (float)C.h,
                     (float)C.debug, 0, 0, 0};
    if (!C.logged) {
        C.logged = 1;
        rt_log("vk: contact shadows on a %ux%u scene, sun toward %.3f %.3f %.3f (view space), far %g", C.w, C.h,
               pcv[4], pcv[5], pcv[6], zfar);
    }
    mem_barrier(cb);   // the compose passes' writes, before the march reads and writes them
    VkDescriptorImageInfo ii = {C.sampler, in, VK_IMAGE_LAYOUT_GENERAL}, oi = {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.pipe);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.layout, 0, 2, w);
    vkCmdPushConstants(cb, C.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcv, pcv);
    vkCmdDispatch(cb, (C.w + 7) / 8, (C.h + 7) / 8, 1);
    mem_barrier(cb);   // and what follows sees the darkened colour
    ex->recorded += 6;
    vk_exec_draw_new_cb();   // the game's bound compute pipeline and descriptors were replaced: bind them again
}

// The lighting composite: the remembered scene colour as the only target, with a D16 depth of its size.
static int is_composite(const VkExec *ex) {
    return C.scene && ex->pass_ncolor >= 1 && ex->color[0].img == C.scene && !ex->color[0].level &&
           ex->depth.format == VK_FORMAT_D16_UNORM && ex->pass_w == C.w && ex->pass_h == C.h;
}

void vk_contact_pass_begin(VkExec *ex) {
    if (!C.tried && !init(vk_ctx())) return;
    if (!C.ok) return;
    const VkTexImage *scene, *depth;
    // The camera block: c4 of the fragment stage, 0x940 bytes. The composite binds it only after its pass begins, so
    // the newest one seen at any pass start serves.
    const p_bind_buf *b = &ex->ubo[1][1];
    if (b->addr && b->size == 0x940) C.c4 = b->addr;
    if (is_gbuffer(ex, &scene, &depth)) {
        C.pending = 0;
        C.scene = scene, C.depth = depth, C.w = ex->pass_w, C.h = ex->pass_h;
        return;
    }
    if (is_composite(ex)) {
        C.pending = C.c4 != 0;
        return;
    }
    vk_contact_flush(ex);
}

void vk_contact_release(void) {
    vk_contact_mask_release();
    VkCtx *c = vk_ctx();
    if (!c || !C.tried) return;
    if (C.pipe) vkDestroyPipeline(c->device, C.pipe, NULL);
    if (C.sampler) vkDestroySampler(c->device, C.sampler, NULL);
    if (C.layout) vkDestroyPipelineLayout(c->device, C.layout, NULL);
    if (C.dsl) vkDestroyDescriptorSetLayout(c->device, C.dsl, NULL);
    memset(&C, 0, sizeof C);
}

#ifdef GAME_OOT
// ---- OoT: contact shadows in the sun-shadow mask (REKARINA_CONTACT_SHADOWS on or off, REKARINA_CONTACT_STRENGTH and
// REKARINA_CONTACT_LENGTH in percent; all apply at once). OoT draws forward, so there is no G-buffer to march through and no composite to
// darken: every sun shadow goes through one RGBA8 mask at the scene's size that the lighting reads, its green holding
// the hard shadows (vk_maskfilter.c). After the sun's pass into it (vk_maskfilter_pass_end, which finds the mask, the
// scene depth and the camera) runtime/shaders/contact_mask.comp marches each pixel toward the sun through the scene's
// depth and lowers green where something close stands in the way, before the mask's temporal filter runs. The game's
// own screen-space term in red (a half-resolution chain) is left as it is; ours is at the mask's full size. The
// lighting then takes the sun away there and nothing else: ambient and baked light stay the game's.
//
// The camera is the scene context block's (c3, rows 0-2 the view, rows 7-10 the projection: vk_dlaa.c ocam_vp); the
// sun's direction is cascade 0's light basis in guest memory (oot_sunfit.c oot_sun_toward). The mask is written in
// place: every single-sample colour image of an NVN2 game gets STORAGE usage (vk_texture.c create_tex).
int oot_sun_toward(float out[3]);   // oot_sunfit.c

// The march's length at 10 m, in metres, at REKARINA_CONTACT_LENGTH 100 % (contact_mask.comp scales it with distance,
// to 0.6 of it near the camera). 0.6 m, the first length, reached 10-20 cm past a thing's foot close up, a gap only
// foliage is full of: rocks, posts and characters already had their shadow-map shadow there and showed nothing more.
#define MASK_MARCH 1.5f
#define MASK_FAR 40.0f        // the farthest pixel marched, in metres; the term fades out from 60 % of it (further on,
                              // foliage cards speckle and the shadow maps are as fine as the term)

static struct {
    unsigned seen;       // cfg_version() + 1 at the last read, 0 before
    int on, strength, length, debug;   // length: percent of MASK_MARCH
    int ready;           // the pipeline: 0 not made, 1 made, -1 failed
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler near;
    uint64_t ran, noise;
    int told_sun, told_proj, told_usage;
} O;

int vk_contact_mask_on(void) { return __atomic_load_n(&O.on, __ATOMIC_RELAXED); }

// The replay thread, once a frame: the settings again when they changed (the menu applies them at once).
void vk_contact_mask_settings(void) {
    unsigned v = cfg_version() + 1;
    if (O.seen == v) return;
    O.seen = v;
    int on = cfg_bool("REKARINA_CONTACT_SHADOWS"), s = cfg_int("REKARINA_CONTACT_STRENGTH");
    int len = cfg_int("REKARINA_CONTACT_LENGTH");
    s = s < 0 ? 0 : s > 100 ? 100 : s;
    len = len < 25 ? 25 : len > 300 ? 300 : len;
    const char *e = cfg_get("REKARINA_CONTACT_DEBUG");   // 1: the mask's green is the contact term alone
    int debug = e && *e && strcmp(e, "0");
    on = on && (s > 0 || debug);
    if (on != O.on || debug != O.debug)
        rt_log("vk: contact shadows %s%s", on ? "on" : "off", on ? (debug ? " (debug: the term alone)" : "") : "");
    if (on && (s != O.strength || len != O.length))
        rt_log("vk: contact shadows at %d %% strength, %d %% length (%.2f m at 10 m)", s, len, MASK_MARCH * len / 100.0f);
    O.strength = s, O.length = len, O.debug = debug;
    __atomic_store_n(&O.on, on, __ATOMIC_RELAXED);
}

static int mask_pipeline(void) {
    if (O.ready) return O.ready > 0;
    O.ready = -1;
    const VkCtx *c = vk_ctx();
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 112};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof contact_mask_spv, .pCode = contact_mask_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &O.dsl) != VK_SUCCESS) goto fail;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &O.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &O.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &O.near) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        goto fail;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = O.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &O.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) goto fail;
    return (O.ready = 1);
fail:
    rt_log("vk: contact shadows off: their pipeline could not be created");
    return 0;
}

// vk_maskfilter.c vk_maskfilter_pass_end, the replay thread, after the sun's pass into the mask: mask the mask's target,
// depth the scene depth attached to its first pass (the same size), rows the camera's scene context block (rows 0-10).
void vk_contact_mask(VkExec *ex, const VkExecTarget *mask, const VkExecTarget *depth, const float *rows) {
    if (!O.on || !rows || !mask->img || !depth->img || mask->is3d || mask->blocks) return;
    if (!(mask->img->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
        if (!O.told_usage++) rt_log("vk: contact shadows skipped: the shadow mask is not a storage image");
        return;
    }
    float sun[3];
    if (!oot_sun_toward(sun)) {
        if (!O.told_sun++) rt_log("vk: contact shadows wait for the sun's shadow object");
        return;
    }
    // the projection: rows 7-10; only its x and y rows may mix in z (the jitter, an off-centre view), its z and w rows
    // carry z and w alone (contact_mask.comp solves the view position from them)
    const float *P = rows + 28;
    if (fabsf(P[1]) > 1e-4f || fabsf(P[4]) > 1e-4f || fabsf(P[8]) > 1e-4f || fabsf(P[9]) > 1e-4f ||
        fabsf(P[12]) > 1e-4f || fabsf(P[13]) > 1e-4f || !(fabsf(P[0]) > 1e-4f) || !(fabsf(P[5]) > 1e-4f)) {
        if (!O.told_proj++)
            rt_log("vk: contact shadows skipped: a projection they cannot invert (%g %g %g %g / %g %g %g %g)", P[0], P[1],
                   P[2], P[3], P[4], P[5], P[6], P[7]);
        return;
    }
    float l[3];   // toward the sun in view space: the view's rows (right, up, back) applied to the world direction
    for (int i = 0; i < 3; i++) l[i] = rows[i * 4] * sun[0] + rows[i * 4 + 1] * sun[1] + rows[i * 4 + 2] * sun[2];
    float ll = sqrtf(l[0] * l[0] + l[1] * l[1] + l[2] * l[2]);
    if (!(ll > 1e-6f) || !mask_pipeline()) return;
    VkImageView mv = vk_exec_target_view(mask->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, mask->level, mask->base_layer, 1, 0);
    VkImageView zv = vk_exec_target_view(depth->img, depth->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT,
                                         depth->level, depth->base_layer, 1, 0);
    if (!mv || !zv) return;
    float pc[28];
    memcpy(pc, P, 16 * sizeof(float));
    float pc2[12] = {l[0] / ll, l[1] / ll, l[2] / ll, MASK_MARCH * (float)O.length / 100.0f,
                     (float)mask->width, (float)mask->height, nvn_depth_minus_w() ? 1.0f : 0.0f, (float)(O.noise++ & 63),
                     (float)O.strength / 100.0f, O.debug ? 1.0f : 0.0f, MASK_FAR, 0};
    memcpy(pc + 16, pc2, sizeof pc2);
    if (!O.ran)
        rt_log("vk: contact shadows on a %ux%u mask, toward the sun %.3f %.3f %.3f (world), %.3f %.3f %.3f (view)",
               mask->width, mask->height, sun[0], sun[1], sun[2], pc[16], pc[17], pc[18]);
    VkCommandBuffer cb = ex->cb;
    VkDescriptorImageInfo zi = {O.near, zv, VK_IMAGE_LAYOUT_GENERAL}, oi = {VK_NULL_HANDLE, mv, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &zi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    mem_barrier(cb);   // the mask passes' writes, before the march reads and writes the mask
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.layout, 0, 2, w);
    vkCmdPushConstants(cb, O.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (mask->width + 7) / 8, (mask->height + 7) / 8, 1);
    mem_barrier(cb);   // the filter and the lighting read the lowered mask
    ex->recorded += 5;
    vk_exec_draw_new_cb();   // the game's bound compute pipeline and descriptors were replaced: bind them again
    if (++O.ran % 6000 == 0) rt_log("vk: contact shadows ran %llu frames", (unsigned long long)O.ran);
}

void vk_contact_mask_release(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (O.pipe) vkDestroyPipeline(c->device, O.pipe, NULL);
    if (O.near) vkDestroySampler(c->device, O.near, NULL);
    if (O.layout) vkDestroyPipelineLayout(c->device, O.layout, NULL);
    if (O.dsl) vkDestroyDescriptorSetLayout(c->device, O.dsl, NULL);
    O.pipe = VK_NULL_HANDLE, O.near = VK_NULL_HANDLE, O.layout = VK_NULL_HANDLE, O.dsl = VK_NULL_HANDLE, O.ready = 0;
}
#else   // TotK: its contact shadows darken the scene colour (above)
int vk_contact_mask_on(void) { return 0; }
void vk_contact_mask_settings(void) {}
void vk_contact_mask(VkExec *ex, const VkExecTarget *mask, const VkExecTarget *depth, const float *rows) {
    (void)ex, (void)mask, (void)depth, (void)rows;
}
void vk_contact_mask_release(void) {}
#endif

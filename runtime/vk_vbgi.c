// Visibility-bitmask ambient occlusion and bounce light for OoT, one of the two methods runtime/vk_ssfx.c chooses
// between (REKARINA_AO_METHOD=vbgi). Written from Therrien, Levesque and Gilet, "Screen Space Indirect Lighting with
// Visibility Bitmask" (arXiv 2301.11376): each pixel walks a few directions of the screen and marks which sectors of
// its hemisphere the surfaces along them hide, as bits rather than a single horizon, so that one pass gives both the
// occlusion and the light those surfaces send back, and the two agree. REKARINA_AO_STRENGTH sets the occlusion's
// strength, REKARINA_GI_STRENGTH the bounce light's, REKARINA_AO_RADIUS how far a surface still counts.
//
// At half the scene's size. After vk_ssfx.c has rebuilt the normals (after the sun's pass into the mask):
//   1. vbgi_down.comp: of each 2x2 block of normals and distances, the texel nearest the camera.
// Then at the first pass that draws over the lit picture (vk_vbgi_composite), with this frame's lit picture as the
// bounce light's source:
//   2. vbgi_light.comp: the lit picture at half the size, each block's texels on the kept surface averaged;
//   3. vbgi_trace.comp: the bitmask's trace (rgb the bounce light, a the occlusion);
//   4. vbgi_denoise.comp: a 5x5 depth- and normal-aware average;
//   5. vbgi_temporal.comp: averaged over time by the camera's reprojection, held to this frame's 3x3 range;
//   6. vbgi_composite.comp: brought up to the full size with depth and normal checks; the occlusion darkens the lit
//      picture (by half where the sun lights the pixel), the bounce light is added times a surface colour guessed
//      from the pixel's hue. REKARINA_AO_DEBUG=1: the picture is the occlusion in grey; 2: the bounce light alone.
#include <math.h>
#include <string.h>

#include "gfx.h"
#include "host.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_ssfx.h"
#include "vbgi_composite_spv.h"
#include "vbgi_denoise_spv.h"
#include "vbgi_down_spv.h"
#include "vbgi_light_spv.h"
#include "vbgi_temporal_spv.h"
#include "vbgi_trace_spv.h"

#ifdef GAME_OOT

#define VB_THICKNESS 0.5f       // how deep behind its face a sample hides light (view units: metres)
#define VB_MAX_SCREEN_RADIUS 0.2f   // the walk's largest radius, a share of the screen's height (CORTAO's)
#define VB_HIST_WEIGHT 0.9f     // the history's weight in the temporal average
#define VB_SUNLIT_KEEP 0.5f     // the share of the occlusion a fully sunlit pixel is spared (CORTAO's)

enum { P_DOWN, P_LIGHT, P_TRACE, P_DENOISE, P_TEMPORAL, P_COMPOSITE, P_COUNT };

typedef struct { float size[4]; } SizePush;                         // vbgi_down, vbgi_light, vbgi_denoise
typedef struct { float unproject[4], a[4], b[4]; } TracePush;        // vbgi_trace.comp
typedef struct { float m[16], p[4], opt[4]; } TemporalPush;         // vbgi_temporal.comp
typedef struct { float p[4], q[4]; } CompositePush;                 // vbgi_composite.comp

static struct {
    int ready;   // the pipelines: 0 not made, 1 made, -1 failed
    SsfxPass pass[P_COUNT];
    uint32_t w, h, hw, hh;   // the scene's size the images were made for, and the half size
    VkImage geo, light, raw, den, hist[2];
    VmaAllocation geo_mem, light_mem, raw_mem, den_mem, hist_mem[2];
    VkImageView geo_view, light_view, raw_view, den_view, hist_view[2];
    int cur, hist_ok, fresh;
    uint64_t hist_frame;   // the SsfxFrame.frame of the last composite: the history's
    uint64_t ran;
    int told_on, told_images, told_scene, told_composite;
} V;

#define BIND SSFX_BIND
#define WRITE SSFX_WRITE

static int pipelines(void) {
    if (V.ready) return V.ready > 0;
    V.ready = -1;
    static const VkDescriptorSetLayoutBinding one[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1), BIND(1, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding two[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                       BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding light[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                         BIND(1, COMBINED_IMAGE_SAMPLER, 1), BIND(2, STORAGE_IMAGE, 1),
                                                         BIND(3, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding three[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                         BIND(1, COMBINED_IMAGE_SAMPLER, 1),
                                                         BIND(2, COMBINED_IMAGE_SAMPLER, 1), BIND(3, STORAGE_IMAGE, 1)};
    static const VkDescriptorSetLayoutBinding comp[] = {BIND(0, COMBINED_IMAGE_SAMPLER, 1),
                                                        BIND(1, COMBINED_IMAGE_SAMPLER, 1),
                                                        BIND(2, COMBINED_IMAGE_SAMPLER, 1),
                                                        BIND(3, COMBINED_IMAGE_SAMPLER, 1), BIND(4, STORAGE_IMAGE, 1)};
    if (!ssfx_make_pass(&V.pass[P_DOWN], one, 2, sizeof(SizePush), vbgi_down_spv, sizeof vbgi_down_spv) ||
        !ssfx_make_pass(&V.pass[P_LIGHT], light, 4, sizeof(SizePush), vbgi_light_spv, sizeof vbgi_light_spv) ||
        !ssfx_make_pass(&V.pass[P_TRACE], two, 3, sizeof(TracePush), vbgi_trace_spv, sizeof vbgi_trace_spv) ||
        !ssfx_make_pass(&V.pass[P_DENOISE], two, 3, sizeof(SizePush), vbgi_denoise_spv, sizeof vbgi_denoise_spv) ||
        !ssfx_make_pass(&V.pass[P_TEMPORAL], three, 4, sizeof(TemporalPush), vbgi_temporal_spv,
                        sizeof vbgi_temporal_spv) ||
        !ssfx_make_pass(&V.pass[P_COMPOSITE], comp, 5, sizeof(CompositePush), vbgi_composite_spv,
                        sizeof vbgi_composite_spv)) {
        rt_log("vk: visibility bitmask off: its pipelines could not be created");
        return 0;
    }
    return (V.ready = 1);
}

static void drop_images(int now) {
    ssfx_drop_image(now, &V.geo, &V.geo_mem, &V.geo_view);
    ssfx_drop_image(now, &V.light, &V.light_mem, &V.light_view);
    ssfx_drop_image(now, &V.raw, &V.raw_mem, &V.raw_view);
    ssfx_drop_image(now, &V.den, &V.den_mem, &V.den_view);
    for (int i = 0; i < 2; i++) ssfx_drop_image(now, &V.hist[i], &V.hist_mem[i], &V.hist_view[i]);
    V.w = V.h = V.hw = V.hh = 0, V.hist_ok = 0;
}

// The half-size images for a scene of w x h (made again when it changes; the old ones go once the GPU is past them).
static int images(uint32_t w, uint32_t h) {
    if (V.w == w && V.h == h && V.geo) return 1;
    drop_images(0);
    const uint32_t hw = vbgi_half(w), hh = vbgi_half(h);
    const VkFormat f = VK_FORMAT_R16G16B16A16_SFLOAT;
    if (!ssfx_make_image(f, hw, hh, 1, &V.geo, &V.geo_mem, &V.geo_view) ||
        !ssfx_make_image(f, hw, hh, 1, &V.light, &V.light_mem, &V.light_view) ||
        !ssfx_make_image(f, hw, hh, 1, &V.raw, &V.raw_mem, &V.raw_view) ||
        !ssfx_make_image(f, hw, hh, 1, &V.den, &V.den_mem, &V.den_view) ||
        !ssfx_make_image(f, hw, hh, 1, &V.hist[0], &V.hist_mem[0], &V.hist_view[0]) ||
        !ssfx_make_image(f, hw, hh, 1, &V.hist[1], &V.hist_mem[1], &V.hist_view[1])) {
        drop_images(0);
        if (!V.told_images++) rt_log("vk: visibility bitmask skipped: its %ux%u images could not be made", hw, hh);
        return 0;
    }
    V.w = w, V.h = h, V.hw = hw, V.hh = hh, V.fresh = 1;
    rt_log("vk: visibility bitmask at %ux%u for a %ux%u scene", hw, hh, w, h);
    return 1;
}

// vk_ssfx.c vk_ssfx_mask, the replay thread, after the normals: the half-size geometry.
int vk_vbgi_mask(VkExec *ex, const SsfxFrame *f) {
    if (!pipelines() || !images(f->w, f->h)) return 0;
    VkCommandBuffer cb = ex->cb;
    if (V.fresh) {
        VkImage imgs[6] = {V.geo, V.light, V.raw, V.den, V.hist[0], V.hist[1]};
        ssfx_first_layouts(cb, imgs, 6), V.fresh = 0;
    }
    VkDescriptorImageInfo ni = {f->near_clamp, f->normal_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo go = {VK_NULL_HANDLE, V.geo_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[2] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &ni), WRITE(1, STORAGE_IMAGE, 1, &go)};
    SizePush sp = {{(float)f->w, (float)f->h, (float)V.hw, (float)V.hh}};
    ssfx_push(cb, &V.pass[P_DOWN], 2, wr, &sp, sizeof sp);
    vkCmdDispatch(cb, (V.hw + 7) / 8, (V.hh + 7) / 8, 1);
    ssfx_barrier(cb);   // the composite's passes read it
    ex->recorded += 3;
    if (!V.told_on++)
        rt_log("vk: visibility bitmask on a %ux%u scene: projection %.4f %.4f, depth to 1/distance %g d + %g", f->w, f->h,
               f->cam.proj_x, f->cam.proj_y, f->cam.depth_scale, f->cam.depth_offset);
    return 1;
}

// vk_ssfx.c vk_ssfx_pass_begin: the lit picture (lit) is done; trace against it and put the term into it before the
// pass that draws the fog over it begins.
void vk_vbgi_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit) {
    const VkExecTarget *t = lit, *mk = &f->mask;
    if (!V.geo || V.w != t->width || V.h != t->height) return;
    if (!(t->img->usage & VK_IMAGE_USAGE_STORAGE_BIT) || !vk_ctx()->has_extended_storage_formats) {
        if (!V.told_scene++) rt_log("vk: visibility bitmask has no composite: the lit picture is not storable");
        return;
    }
    VkImageView sv = vk_exec_target_view(t->img, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1, 0);
    VkImageView mv = vk_exec_target_view(mk->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, mk->level, mk->base_layer, 1, 0);
    if (!sv || !mv) return;
    const SsfxSettings *set = f->set;
    const SsfxCamera *cam = &f->cam;
    const uint32_t w = f->w, h = f->h, hw = V.hw, hh = V.hh;
    const uint32_t gx = (hw + 7) / 8, gy = (hh + 7) / 8;
    VkCommandBuffer cb = ex->cb;
    ssfx_barrier(cb);   // the lit passes' writes

    VkDescriptorImageInfo geo = {f->near_clamp, V.geo_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo nrm = {f->near_clamp, f->normal_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo scene = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo light_w = {VK_NULL_HANDLE, V.light_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w1[4] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &geo), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &nrm),
                                  WRITE(2, STORAGE_IMAGE, 1, &scene), WRITE(3, STORAGE_IMAGE, 1, &light_w)};
    SizePush sp = {{(float)w, (float)h, (float)hw, (float)hh}};
    ssfx_push(cb, &V.pass[P_LIGHT], 4, w1, &sp, sizeof sp);
    vkCmdDispatch(cb, gx, gy, 1);
    ssfx_barrier(cb);

    VkDescriptorImageInfo light_r = {f->near_clamp, V.light_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo raw_w = {VK_NULL_HANDLE, V.raw_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w2[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &geo), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &light_r),
                                  WRITE(2, STORAGE_IMAGE, 1, &raw_w)};
    TracePush tp = {{0}, {(float)hw, (float)hh, (float)set->radius_cm / 100.0f, VB_THICKNESS},
                    {fabsf(cam->proj_y) * 0.5f * (float)hh, VB_MAX_SCREEN_RADIUS * (float)hh, (float)(f->frame % 64), 0}};
    memcpy(tp.unproject, cam->unproject, sizeof tp.unproject);
    ssfx_push(cb, &V.pass[P_TRACE], 3, w2, &tp, sizeof tp);
    vkCmdDispatch(cb, gx, gy, 1);
    ssfx_barrier(cb);

    VkDescriptorImageInfo raw_r = {f->near_clamp, V.raw_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo den_w = {VK_NULL_HANDLE, V.den_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w3[3] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &raw_r), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &geo),
                                  WRITE(2, STORAGE_IMAGE, 1, &den_w)};
    SizePush dp = {{(float)hw, (float)hh, 0, 0}};
    ssfx_push(cb, &V.pass[P_DENOISE], 3, w3, &dp, sizeof dp);
    vkCmdDispatch(cb, gx, gy, 1);
    ssfx_barrier(cb);

    int o = V.cur, hp = o ^ 1;   // write hist[o], read last frame's hist[hp]
    VkDescriptorImageInfo den_r = {f->near_clamp, V.den_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo hi = {f->lin_clamp, V.hist_view[hp], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ho = {VK_NULL_HANDLE, V.hist_view[o], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w4[4] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &den_r), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &hi),
                                  WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &geo), WRITE(3, STORAGE_IMAGE, 1, &ho)};
    TemporalPush mp = {{0}, {(float)hw, (float)hh, VB_HIST_WEIGHT, vbgi_history_ok(f->have_reproj, V.hist_ok, V.hist_frame, f->frame) ? 1.0f : 0.0f},
                       {cam->depth_scale, cam->depth_offset, f->minus_w ? 1.0f : 0.0f, 0}};
    if (f->have_reproj) memcpy(mp.m, f->reproj, sizeof mp.m);
    ssfx_push(cb, &V.pass[P_TEMPORAL], 4, w4, &mp, sizeof mp);
    vkCmdDispatch(cb, gx, gy, 1);
    ssfx_barrier(cb);

    VkDescriptorImageInfo term = {f->near_clamp, V.hist_view[o], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mi = {f->near_clamp, mv, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w5[5] = {WRITE(0, COMBINED_IMAGE_SAMPLER, 1, &term), WRITE(1, COMBINED_IMAGE_SAMPLER, 1, &geo),
                                  WRITE(2, COMBINED_IMAGE_SAMPLER, 1, &nrm), WRITE(3, COMBINED_IMAGE_SAMPLER, 1, &mi),
                                  WRITE(4, STORAGE_IMAGE, 1, &scene)};
    CompositePush cp = {{(float)w, (float)h, (float)set->strength / 100.0f, (float)set->debug},
                        {VB_SUNLIT_KEEP, (float)set->gi_strength / 100.0f, (float)hw, (float)hh}};
    ssfx_push(cb, &V.pass[P_COMPOSITE], 5, w5, &cp, sizeof cp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    ssfx_barrier(cb);   // the pass that follows draws over the changed picture
    ex->recorded += 15;
    V.cur = hp, V.hist_ok = 1, V.hist_frame = f->frame;
    if (!V.told_composite++) rt_log("vk: visibility bitmask composited into a %ux%u lit picture", w, h);
    if (++V.ran % 6000 == 0) rt_log("vk: visibility bitmask ran %llu frames", (unsigned long long)V.ran);
}

void vk_vbgi_drop(void) { drop_images(0); }

void vk_vbgi_release(void) {
    if (!vk_ctx()) return;
    drop_images(1);
    for (int i = 0; i < P_COUNT; i++) ssfx_destroy_pass(&V.pass[i]);
    V.ready = 0;
}
#else   // TotK: not wired to its frame
int vk_vbgi_mask(VkExec *ex, const SsfxFrame *f) { (void)ex, (void)f; return 0; }
void vk_vbgi_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit) { (void)ex, (void)f, (void)lit; }
void vk_vbgi_drop(void) {}
void vk_vbgi_release(void) {}
#endif

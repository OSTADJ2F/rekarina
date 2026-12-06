// OoT's screen-space ambient occlusion, the parts both methods share (runtime/vk_ssfx.c) and what each method gives it
// (runtime/vk_cortao.c, runtime/vk_vbgi.c). One method runs at a time, the one REKARINA_AO_METHOD names.
#pragma once
#include "vk.h"
#include "vk_exec.h"
#include "vk_ssfx_pure.h"

// A compute pass: its push-descriptor set layout, pipeline layout and pipeline.
typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
} SsfxPass;

#define SSFX_BIND(n, type, count) {n, VK_DESCRIPTOR_TYPE_##type, count, VK_SHADER_STAGE_COMPUTE_BIT, NULL}
#define SSFX_WRITE(b, type, count, info) {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = b, \
                                          .descriptorCount = count, .descriptorType = VK_DESCRIPTOR_TYPE_##type, \
                                          .pImageInfo = info}

int ssfx_make_pass(SsfxPass *p, const VkDescriptorSetLayoutBinding *b, uint32_t nb, uint32_t push, const uint32_t *code,
                   size_t code_size);
void ssfx_destroy_pass(SsfxPass *p);
// A storage and sampled image with a view of all its mips.
int ssfx_make_image(VkFormat f, uint32_t w, uint32_t h, uint32_t mips, VkImage *img, VmaAllocation *mem, VkImageView *all);
// An image and its view go once the GPU is past them, or at once (now: the device is idle, at its release).
void ssfx_drop_image(int now, VkImage *img, VmaAllocation *mem, VkImageView *view);
void ssfx_drop_view(int now, VkImageView *view);
void ssfx_barrier(VkCommandBuffer cb);   // every write before, every read and write after
void ssfx_first_layouts(VkCommandBuffer cb, const VkImage *imgs, int n);   // new images: UNDEFINED -> GENERAL
void ssfx_push(VkCommandBuffer cb, const SsfxPass *p, uint32_t n, const VkWriteDescriptorSet *w, const void *pc,
               uint32_t size);

// This frame, as the methods take it: made after the sun's pass into the mask (vk_ssfx_mask), kept for the composite.
typedef struct {
    uint32_t w, h;          // the scene's size (the mask's and the scene depth's)
    SsfxCamera cam;
    int minus_w;            // clip depth runs -w..w
    float reproj[16];       // rows: this frame's clip space to last frame's
    int have_reproj;        // 0 on the first frame, after a cut the camera read missed, or a method change
    VkImageView zview;      // the scene depth
    VkImageView normal_view;   // RGBA16F at the scene's size: xyz the view-space normal (smoothed), w the distance (0 sky)
    VkSampler near_clamp, lin_clamp, near_border;
    uint32_t seed;          // a new random seed each frame
    uint64_t frame;         // the present it is made for (gfx_counters.frames + 1); a present without the mask skips one
    VkExecTarget mask;      // the sun-shadow mask
    const SsfxSettings *set;
} SsfxFrame;

// CORTAO (vk_cortao.c). _mask makes the frame's term (1) or not (0; in traced it returns 1 after only CORTAO's prepass, the term is made at the composite's moment); _composite darkens the lit picture with it.
int vk_cortao_mask(VkExec *ex, const SsfxFrame *f);
void vk_cortao_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit);
void vk_cortao_drop(void);      // its images, once the GPU is past them (another method was chosen)
void vk_cortao_drop_bounce(void);   // its traced bounce light's images, once the GPU is past them (the bounce left traced)
void vk_cortao_release(void);   // everything, at once (the device goes away)

// The visibility bitmask (vk_vbgi.c): _mask makes the half-size geometry, _composite traces against this frame's lit
// picture and puts the occlusion and the bounce light into it.
int vk_vbgi_mask(VkExec *ex, const SsfxFrame *f);
void vk_vbgi_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit);
void vk_vbgi_drop(void);
void vk_vbgi_release(void);

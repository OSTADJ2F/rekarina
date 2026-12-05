// The visibility bitmask's ambient occlusion and bounce light for OoT (runtime/vk_ssfx.c chooses it with
// REKARINA_AO_METHOD=vbgi). Not made yet: the method makes no term, so the picture stays as the game drew it.
#include "vk_ssfx.h"

int vk_vbgi_mask(VkExec *ex, const SsfxFrame *f) { (void)ex, (void)f; return 0; }
void vk_vbgi_composite(VkExec *ex, const SsfxFrame *f, const VkExecTarget *lit) { (void)ex, (void)f, (void)lit; }
void vk_vbgi_drop(void) {}
void vk_vbgi_release(void) {}

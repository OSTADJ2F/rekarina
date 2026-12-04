// DLSS Multi Frame Generation (3X to 6X) on RTX 40 (Ada) cards, inside rekarina_dlssg.dll (runtime/dlssg/nx2_sl.cpp).
// NVIDIA's DLSS-G provider and Streamline's DLSS-G plugin offer more than one generated frame only on RTX 50; the code
// in mfg_unlock.cpp opens that on Ada by patching the provider and the plugin in this process's memory as they load
// (nothing on disk changes, NGX verifies the files' signatures) and fixes the provider's interpolation kernel, which on
// Ada puts every generated frame at the midpoint between the two real ones.
#pragma once
#include <windows.h>

#include "nx2_sl.h"

namespace mfg {

// A GPU's generation as the unlock sees it, from its PCI vendor and device ids: an RTX 40 (Ada) card, which the unlock
// is for; an RTX 50 (Blackwell) or later card, which runs DLSS-G's multi frame generation on its own; anything else.
enum Gen { kOther, kAda, kNewer };
Gen generation(unsigned vendor, unsigned device);

// What DXGI's adapter list holds. kAdaOnly: an RTX 40 card and no newer NVIDIA card, the one case the unlock arms in.
// kNewerPresent: an RTX 50 or later card, with or without an RTX 40 one: the patches are process-wide (the provider and
// the plugin serve every device) and would take DLSS-G's own path from the newer card, so they stay out. name: the
// deciding adapter's description (UTF-8), for the log.
enum Machine { kNoAda, kAdaOnly, kNewerPresent };
Machine ada_present(char *name, unsigned size);

// Watches for the DLSS-G provider and plugin to load (LdrRegisterDllNotification) and patches each as it is mapped,
// before its code runs. Called before slInit, which loads the plugin; NGX loads the provider with the device. 1 when
// armed. soft_pacing: the plugin spaces the frames with its software pacer instead of leaving it to the display's flip
// metering, which the RTX 40 driver accepts but does not apply (mfg_unlock.cpp, patch 4).
int arm(Nx2SlLog log, int soft_pacing);

// What the load notification does with one mapped image: patches it when its path names the DLSS-G provider or plugin.
// arm runs it over the modules already loaded; the offline test runs it on images mapped without their code.
void observe(HMODULE base, const wchar_t *path);

// After the device exists: patches what the load notification could not (a provider whose data was not relocated yet).
void settle(void);

// The most generated frames the unlock admits: 5 (6X) or 3 (4X) with every loaded provider and plugin patched, else 1.
// Only meaningful while armed.
int generated_max(void);

int armed(void);

void disarm(void);

}  // namespace mfg

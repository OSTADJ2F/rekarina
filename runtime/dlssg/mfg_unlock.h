// DLSS Multi Frame Generation (3X to 6X) on RTX 40 (Ada) cards, inside rekarina_dlssg.dll (runtime/dlssg/nx2_sl.cpp).
// NVIDIA's DLSS-G provider and Streamline's DLSS-G plugin offer more than one generated frame only on RTX 50; the code
// in mfg_unlock.cpp opens that on Ada by patching the provider and the plugin in this process's memory as they load
// (nothing on disk changes, NGX verifies the files' signatures) and fixes the provider's interpolation kernel, which on
// Ada puts every generated frame at the midpoint between the two real ones.
#pragma once
#include <windows.h>

#include "nx2_sl.h"

namespace mfg {

// 1 when the machine has an NVIDIA RTX 40 (Ada) GPU and no newer NVIDIA GPU, through DXGI's adapter list; name: the
// Ada adapter's description (UTF-8), for the log.
int ada_present(char *name, unsigned size);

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

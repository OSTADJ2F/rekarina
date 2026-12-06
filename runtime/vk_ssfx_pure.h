// The parts of OoT's screen-space ambient occlusion (runtime/vk_ssfx.c) that need no GPU: the settings as they apply,
// and the camera's projection taken apart into the terms the passes use. tests/ssfx_check.c checks them.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

// The two methods; REKARINA_AO_METHOD picks one, and only that one runs (vk_ssfx.c vk_ssfx_mask).
typedef enum { SSFX_CORTAO, SSFX_VBGI } SsfxMethod;

// The bounce light CORTAO can add (REKARINA_AO_BOUNCE): none, a fit of the surface's colour kept in creases, or the
// colour of nearby lit surfaces traced from the screen. The visibility bitmask has its own bounce light and takes none.
typedef enum { SSFX_BOUNCE_OFF, SSFX_BOUNCE_FIT, SSFX_BOUNCE_TRACED } SsfxBounce;

// The settings as read: REKARINA_AO, REKARINA_AO_METHOD, REKARINA_AO_STRENGTH, REKARINA_AO_RADIUS,
// REKARINA_GI_STRENGTH, REKARINA_AO_DEBUG (0 off, 1 the occlusion alone, 2 the bounce light alone) and
// REKARINA_AO_BOUNCE (last, so a positional initialiser without it leaves it NULL: off).
typedef struct {
    int on;
    const char *method;
    int strength, radius_cm, gi_strength, debug;
    const char *bounce;
} SsfxCfgIn;

typedef struct {
    int on;   // a method runs: switched on, and something to show (a strength above 0 or a debug view)
    SsfxMethod method;
    int strength, radius_cm, gi_strength, debug;
    int bad_method;   // the method named is neither: CORTAO runs
    SsfxBounce bounce;   // CORTAO's bounce light; off for the visibility bitmask and when gi_strength leaves nothing
    int bad_bounce;      // the bounce named is none of off, fit, traced: off
} SsfxSettings;

static inline int ssfx_clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline void ssfx_resolve(const SsfxCfgIn *in, SsfxSettings *o) {
    o->method = SSFX_CORTAO, o->bad_method = 0;
    if (in->method && *in->method) {
        if (!strcmp(in->method, "vbgi")) o->method = SSFX_VBGI;
        else if (strcmp(in->method, "cortao")) o->bad_method = 1;
    }
    o->strength = ssfx_clampi(in->strength, 0, 100);
    o->radius_cm = ssfx_clampi(in->radius_cm, 25, 400);
    o->gi_strength = ssfx_clampi(in->gi_strength, 0, 200);
    o->debug = ssfx_clampi(in->debug, 0, 2);
    o->bounce = SSFX_BOUNCE_OFF, o->bad_bounce = 0;
    if (in->bounce && *in->bounce) {
        if (!strcmp(in->bounce, "fit")) o->bounce = SSFX_BOUNCE_FIT;
        else if (!strcmp(in->bounce, "traced")) o->bounce = SSFX_BOUNCE_TRACED;
        else if (strcmp(in->bounce, "off")) o->bad_bounce = 1;
    }
    if (o->method == SSFX_VBGI) o->bounce = SSFX_BOUNCE_OFF;
    // CORTAO shows the bounce light alone only when it traces one
    if (o->debug == 2 && o->method != SSFX_VBGI && o->bounce != SSFX_BOUNCE_TRACED) o->debug = 1;
    // no strength, no bounce; the traced one stays for its debug view
    if (o->gi_strength == 0 && (o->bounce == SSFX_BOUNCE_FIT || (o->bounce == SSFX_BOUNCE_TRACED && o->debug != 2)))
        o->bounce = SSFX_BOUNCE_OFF;
    int shows = o->strength > 0 || ((o->method == SSFX_VBGI || o->bounce == SSFX_BOUNCE_TRACED) && o->gi_strength > 0) ||
                o->debug;
    o->on = in->on && shows;
}

// The camera's projection as CORTAO models it: a scale and an off-centre term (the jitter) per axis, and the stored
// depth turned into the inverse of the view distance.
typedef struct {
    float unproject[4];   // CORTAO's unprojectParams: texture coordinates to the view direction at distance 1
    float project[4];     // CORTAO's projectParams: uv = -(pos.xy * project.xy / pos.z + project.zw)
    float proj_x, proj_y, off_x, off_y;
    float depth_scale, depth_offset;   // the stored depth d: 1 / distance = d * depth_scale + depth_offset
    float sky;                         // the depth the sky keeps (CORTAO's rule: 1 for standard depth, 0 reversed)
} SsfxCamera;

// rows: the scene context block (rows 7-10 the projection, row-major, column vectors, the camera down -z); minus_w: 1
// when clip depth runs -w..w (nvn_depth_minus_w). 0 when the projection is not of CORTAO's shape: rows 0 and 1 may
// carry z, rows 2 and 3 z and w only, and row 3 is -z up to a scale.
static inline int ssfx_camera(const float *rows, int minus_w, SsfxCamera *o) {
    const float *P = rows + 28;
    float s = -P[14];
    if (fabsf(P[1]) > 1e-4f || fabsf(P[3]) > 1e-4f || fabsf(P[4]) > 1e-4f || fabsf(P[7]) > 1e-4f ||
        fabsf(P[8]) > 1e-4f || fabsf(P[9]) > 1e-4f || fabsf(P[12]) > 1e-4f || fabsf(P[13]) > 1e-4f ||
        fabsf(P[15]) > 1e-4f || !(s > 1e-6f) || !(fabsf(P[0]) > 1e-4f) || !(fabsf(P[5]) > 1e-4f) ||
        !(fabsf(P[11]) > 1e-9f))
        return 0;
    o->proj_x = P[0] / s, o->off_x = P[2] / s, o->proj_y = P[5] / s, o->off_y = P[6] / s;
    // The stored depth d to clip depth n = a d + b, then to the inverse of the view distance: n w = P10 z + P11 with
    // w = -z (scaled), so 1 / distance = (P10 / s - n * P14 / s) / (P11 / s).
    const float a = minus_w ? 2.0f : 1.0f, b = minus_w ? -1.0f : 0.0f;
    const float p10 = P[10] / s, p11 = P[11] / s, p14 = -1.0f;
    o->depth_scale = -a * p14 / p11, o->depth_offset = (p10 - b * p14) / p11;
    o->sky = o->depth_scale < 0 ? 1.0f : 0.0f;
    // CORTAO's CORTAOParameters.h populateMainPassParameters with flipY (window y grows downwards from ndc y = +1)
    const float invX = 1.0f / o->proj_x, invY = 1.0f / o->proj_y;
    o->unproject[0] = 2.0f * invX, o->unproject[1] = -2.0f * invY;
    o->unproject[2] = -invX + o->off_x * invX, o->unproject[3] = invY + o->off_y * invY;
    o->project[0] = 0.5f * o->proj_x, o->project[1] = -0.5f * o->proj_y;
    o->project[2] = -0.5f + 0.5f * o->off_x, o->project[3] = -0.5f - 0.5f * o->off_y;
    return 1;
}

// The visibility bitmask's images are half the scene's size, rounded up (runtime/vk_vbgi.c).
static inline uint32_t vbgi_half(uint32_t n) { return (n + 1) / 2; }

// A history holds last frame's term only when it was made on the present before: a frame that made the mask but found
// no lit picture moves the reprojection on but not the history, and a present without the mask at all (a load, a
// full-screen menu, the ambient occlusion off) moves neither. frame and hist_frame number the presents
// (SsfxFrame.frame), so either leaves a gap. Every history uses it: the visibility bitmask's (runtime/vk_vbgi.c
// vk_vbgi_composite), CORTAO's occlusion and its traced bounce light (runtime/vk_cortao.c filter_apply, bounce_filter).
static inline int vbgi_history_ok(int have_reproj, int hist_ok, uint64_t hist_frame, uint64_t frame) {
    return have_reproj && hist_ok && hist_frame + 1 == frame;
}

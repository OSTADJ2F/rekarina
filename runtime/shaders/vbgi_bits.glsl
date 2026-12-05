// The visibility bitmask (runtime/vk_vbgi.c, vbgi_trace.comp), after Therrien, Levesque and Gilet, "Screen Space
// Indirect Lighting with Visibility Bitmask" (arXiv 2301.11376): the hemisphere of a slice, from one side of the
// surface's normal to the other, is cut into 32 sectors of equal angle, one bit each. A sample marks the sectors
// between its front face and its back face (the front pushed away from the camera by a thickness) as occluded, rather
// than raising a single horizon: so a thin thing hides only what is behind it, and light reaches a pixel through the
// sectors still clear. The ambient occlusion is the share of clear sectors; the bounce light of a sample is weighted by
// the sectors it newly hides.
//
// tests/vbgi_bits_check.c compiles this file as C: keep to float, uint, vec3, dot, acos, clamp, floor, ceil, isnan,
// isinf and bitCount, and cast through VB_U and VB_F.
#ifndef VB_U
#define VB_U(x) uint(x)
#define VB_F(x) float(x)
#endif

const uint VB_SECTORS = 32u;
const float VB_PI = 3.14159265;

// The sectors from lo to hi (0..1 across the hemisphere, lo <= hi): the first is floor(lo * 32), the count
// ceil((hi - lo) * 32), so that any sample hides at least one sector; nothing past the last sector.
uint vbgi_sector_mask(float lo, float hi) {
    float s = clamp(floor(lo * 32.0), 0.0, 32.0);
    float n = clamp(ceil((hi - lo) * 32.0), 0.0, 32.0 - s);
    if (n <= 0.0) return 0u;
    uint count = VB_U(n);
    uint bits = count >= 32u ? 0xFFFFFFFFu : (1u << count) - 1u;
    return bits << VB_U(s);
}

// The share of the hemisphere's sectors left clear.
float vbgi_visible(uint bits) { return 1.0 - VB_F(bitCount(bits)) / 32.0; }

// Where a direction dir (unit, from the pixel) falls across the slice's hemisphere, 0..1: its angle from the view
// vector V, signed by the side of the slice it was sampled on (side +1 or -1), taken from the angle n_angle of the
// projected normal (signed the same way), so that 0 and 1 are the hemisphere's edges and 0.5 the normal.
float vbgi_horizon01(vec3 dir, vec3 V, float n_angle, float side) {
    return clamp(0.5 + (side * acos(clamp(dot(dir, V), -1.0, 1.0)) - n_angle) / VB_PI, 0.0, 1.0);
}

// A denoise tap's weight against its neighbourhood: a tap brighter than four times the neighbourhood's mean luminance
// counts by 4 mean / its own, so that a sample that met a torch or a glint (the lit picture runs to tens of thousands)
// does not light up a patch for one frame and another the next. Scale-free: the picture's exposure does not matter.
float vbgi_outlier_weight(float lum, float mean) { return lum <= 4.0 * mean ? 1.0 : 4.0 * mean / lum; }

// 0 for a value that is not a finite number (an infinite or NaN texel of the lit picture), so that it cannot spread
// through the denoise and the history.
float vbgi_finite(float v) { return isnan(v) || isinf(v) ? 0.0 : v; }

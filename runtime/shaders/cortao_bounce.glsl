// CORTAO's bounce light (runtime/vk_cortao.c, AO_BOUNCE).
//
// Mode 1, "fit" (cortao_composite.comp): the multi-bounce fit of Jimenez, Wu, Pesce and Jarabo, "Practical Real-Time
// Strategies for Accurate Indirect Occlusion" (SIGGRAPH 2016, the fit of GTAO). Light that bounces between the
// surfaces around a crease lifts the occlusion the more, the brighter those surfaces are; the paper fits that lift as
// a cubic in the occlusion whose coefficients are linear in the surface's albedo rho.
//
// Mode 2, "traced" (cortao_gi_main.comp): the steps that turn one of CORTAO's occluders into light sent back to the
// pixel, after Ritschel, Grosch and Seidel, "Approximating Dynamic Global Illumination in Image Space" (I3D 2009):
// where the occluder's light is read (its sample's coordinates and mip), and how much of it arrives.
//
// tests/cortao_bounce_check.c compiles this file as C: keep to float, uint, vec3, dot, clamp, max, pow, log2 and
// bitCount, and cast through CB_U and CB_F.
#ifndef CB_U
#define CB_U(x) uint(x)
#define CB_F(x) float(x)
#endif

// The occlusion ao (0 closed .. 1 open) after the bounces between surfaces of albedo rho (0..1): never below ao.
float cb_fit(float ao, float rho) {
    float a = 2.0404 * rho - 0.3324;
    float b = -4.7951 * rho + 0.6417;
    float c = 2.7552 * rho + 0.6903;
    return max(ao, ((ao * a + b) * ao + c) * ao);
}

// ao taken gi (0 none .. 1 the paper's fit, above 1 more) of the way to the fit, kept from ao to 1.
float cb_lift(float ao, float rho, float gi) { return clamp(ao + gi * (cb_fit(ao, rho) - ao), ao, 1.0); }

// The mip CORTAO reads sample i of n at, relative to the pixel's base mip: log2 of the sample's outer radius on its
// spiral, (i + 1) / n raised to half the skew of 3.5 (CORTAOMainPass.h cortao_computeRayOcclusion, sampleMipmap).
// The last sample reads the base mip; each inner one a finer mip.
float cb_sample_mip(uint i, uint n) { return log2(pow((CB_F(i) + 1.0) * (1.0 / CB_F(n)), 3.5 * 0.5)); }

// One axis of the projection CORTAO samples with (CORTAOMainPassParameters.projectionParams, vk_ssfx_pure.h
// SsfxCamera.project): a view-space coordinate c at depth z (negative: the camera looks down -z) to the screen's
// texture coordinate, uv = -(c * scale / z + off).
float cb_project1(float c, float z, float scale, float off) { return -(c * scale / z + off); }

// The weight of an occluder's light: the rays it is the first to block (fresh, one bit a ray: a ray already blocked
// by a nearer sample brings that sample's light, not this one's, as the visibility bitmask of Therrien, Levesque and
// Gilet, arXiv 2301.11376, counts sectors), times how much its face (n_occ) turns towards the pixel along dir, the
// unit direction from the pixel to it: a back face sends nothing. CORTAO's rays are spread by the cosine
// (cortao_rayDirection lifts a uniform disc onto the hemisphere), so each carries the same share of the light the
// pixel receives and no cosine of the pixel's own is taken; the bounce is the sum over 16 rays divided by 16.
float cb_weight(uint fresh, vec3 n_occ, vec3 dir) { return CB_F(bitCount(fresh)) * max(-dot(n_occ, dir), 0.0); }

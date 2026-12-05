// CORTAO's approximate bounce light (runtime/vk_cortao.c, cortao_composite.comp, mode 1 "fit"): the multi-bounce fit of
// Jimenez, Wu, Pesce and Jarabo, "Practical Real-Time Strategies for Accurate Indirect Occlusion" (SIGGRAPH 2016, the
// fit of GTAO). Light that bounces between the surfaces around a crease lifts the occlusion the more, the brighter
// those surfaces are; the paper fits that lift as a cubic in the occlusion whose coefficients are linear in the
// surface's albedo rho.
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

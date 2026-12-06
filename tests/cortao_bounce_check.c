// runtime/shaders/cortao_bounce.glsl: CORTAO's multi-bounce fit and the steps of its traced bounce, the shader's own
// code compiled as C through a few shims. Prints each failed check and exits 1 on any.
//   clang -O1 -Iruntime tests/cortao_bounce_check.c -o build/cortao_bounce_check.exe && build/cortao_bounce_check.exe
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "vk_ssfx_pure.h"   // the camera the traced bounce projects its occluders with (before the shims below)

typedef uint32_t uint;
typedef struct { float x, y, z; } vec3;
static float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static float clamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
static float max_(float a, float b) { return a > b ? a : b; }
#define max max_
#define pow powf
#define log2 log2f
#define bitCount(x) ((float)__builtin_popcount(x))
#define CB_U(x) ((uint32_t)(x))
#define CB_F(x) ((float)(x))
#define const static const

#include "shaders/cortao_bounce.glsl"

#undef const
static int fails;
#define CHECK(c) ((c) ? (void)0 : (void)(printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c), fails++))
#define NEAR(a, b) CHECK(fabsf((float)(a) - (float)(b)) < 1e-4f)

int main(void) {
    NEAR(cb_fit(0.5f, 0.0f), 0.5f);
    NEAR(cb_fit(0.5f, 0.4f), 0.63758f);   // occlusion 0.5 on grey: about 0.64 (spec, checks in the game)
    NEAR(cb_lift(1.0f, 1.0f, 1.0f), 1.0f);
    NEAR(cb_lift(0.5f, 0.4f, 0.0f), 0.5f);
    NEAR(cb_lift(0.5f, 0.4f, 2.0f), fminf(0.5f + 2.0f * (0.63758f - 0.5f), 1.0f));
    for (float ao = 0.1f; ao < 0.95f; ao += 0.2f)        // never below ao, never falling as rho rises
        for (float r = 0.0f; r < 1.0f; r += 0.1f)
            CHECK(cb_fit(ao, r) >= ao), CHECK(cb_fit(ao, r + 0.1f) >= cb_fit(ao, r) - 1e-6f);

    // The traced bounce (cortao_gi_main.comp). CORTAO's mip for sample i of 12: the outermost reads the base mip.
    NEAR(cb_sample_mip(11u, 12u), 0.0f);
    NEAR(cb_sample_mip(5u, 12u), -1.75f);
    // An occluder's place projected back to the sample's coordinates, with the forest's camera (tests/ssfx_check.c):
    // uv (0.3, 0.7) at distance 5, unprojected as CORTAO does (dir = uv * unproject.xy + unproject.zw, pos = (dir, -1)
    // times the distance), comes back to (0.3, 0.7).
    float rows[44] = {0};
    float *P = rows + 28;
    P[0] = 1.2063f, P[5] = 2.1445f, P[10] = -1.0f, P[11] = -0.1f, P[14] = -1.0f;
    SsfxCamera cam;
    CHECK(ssfx_camera(rows, 0, &cam));
    vec3 pos = {(0.3f * cam.unproject[0] + cam.unproject[2]) * 5.0f,
                (0.7f * cam.unproject[1] + cam.unproject[3]) * 5.0f, -5.0f};
    NEAR(cb_project1(pos.x, pos.z, cam.project[0], cam.project[2]), 0.3f);
    NEAR(cb_project1(pos.y, pos.z, cam.project[1], cam.project[3]), 0.7f);
    // An occluder's weight: the rays it is the first to block, times how much its face turns to the pixel.
    vec3 d = {0, 0, 1}, facing = {0, 0, -1}, away = {0, 0, 1};
    NEAR(cb_weight(0xFFFFu, facing, d) / 16.0f, 1.0f);   // 16 rays blocked by facing occluders of radiance L: bounce L
    NEAR(cb_weight(0xFFFFu, away, d), 0.0f);             // a back face sends nothing
    uint seen = 0x00FFu;
    NEAR(cb_weight(0x0FF0u & ~seen, facing, d), 4.0f);   // a ray blocked twice counts once, for the first occluder
    if (!fails) printf("cortao_bounce_check: all passed\n");
    return fails != 0;
}

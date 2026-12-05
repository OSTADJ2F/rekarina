// runtime/shaders/vbgi_bits.glsl: the visibility bitmask's sectors and horizon angles, the shader's own code compiled
// as C through a few shims. Prints each failed check and exits 1 on any.
//   clang -O1 -Iruntime tests/vbgi_bits_check.c -o build/vbgi_bits_check.exe && build/vbgi_bits_check.exe
#include <math.h>
#include <stdint.h>
#include <stdio.h>

typedef uint32_t uint;
typedef struct { float x, y, z; } vec3;
static float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static float clamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
static float acos_(float v) { return acosf(v); }
#define acos acos_
#define bitCount(x) ((float)__builtin_popcount(x))
#define VB_U(x) ((uint32_t)(x))
#define VB_F(x) ((float)(x))
#define const static const

#include "shaders/vbgi_bits.glsl"

#undef const
static int fails;
#define CHECK(c) ((c) ? (void)0 : (void)(printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c), fails++))
#define NEAR(a, b) CHECK(fabsf((float)(a) - (float)(b)) < 1e-5f)

int main(void) {
    CHECK(vbgi_sector_mask(0.0f, 1.0f) == 0xFFFFFFFFu);
    CHECK(vbgi_sector_mask(0.0f, 0.0f) == 0u);
    CHECK(vbgi_sector_mask(0.0f, 0.5f) == 0x0000FFFFu);
    CHECK(vbgi_sector_mask(0.5f, 0.51f) == 1u << 16);
    CHECK(vbgi_sector_mask(0.9f, 1.0f) == 0xF0000000u);
    CHECK(vbgi_sector_mask(0.99f, 1.0f) == 0x80000000u);
    CHECK(vbgi_sector_mask(1.0f, 1.0f) == 0u);
    NEAR(vbgi_visible(0u), 1.0f);
    NEAR(vbgi_visible(0x0000FFFFu), 0.5f);
    NEAR(vbgi_visible(0xFFFFFFFFu), 0.0f);
    vec3 V = {0, 0, 1}, side = {1, 0, 0};
    const float PI_ = 3.14159265f;
    NEAR(vbgi_horizon01(V, V, 0.0f, 1.0f), 0.5f);
    NEAR(vbgi_horizon01(side, V, 0.0f, 1.0f), 1.0f);
    NEAR(vbgi_horizon01(side, V, 0.0f, -1.0f), 0.0f);
    NEAR(vbgi_horizon01(V, V, PI_ / 4, 1.0f), 0.25f);
    // a tap far brighter than its neighbourhood (a torch, a glint) counts for less: no sparkle in the bounce
    NEAR(vbgi_outlier_weight(1.0f, 1.0f), 1.0f);
    NEAR(vbgi_outlier_weight(4.0f, 1.0f), 1.0f);
    NEAR(vbgi_outlier_weight(40.0f, 1.0f), 0.1f);
    NEAR(vbgi_outlier_weight(0.0f, 0.0f), 1.0f);
    NEAR(vbgi_finite(2.0f), 2.0f);
    NEAR(vbgi_finite(INFINITY), 0.0f);
    NEAR(vbgi_finite(NAN), 0.0f);
    if (!fails) printf("vbgi_bits_check: all passed\n");
    return fails != 0;
}

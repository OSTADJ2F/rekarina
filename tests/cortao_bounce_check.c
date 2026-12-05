// runtime/shaders/cortao_bounce.glsl: CORTAO's multi-bounce fit, the shader's own code compiled as C through a few
// shims. Prints each failed check and exits 1 on any.
//   clang -O1 -Iruntime tests/cortao_bounce_check.c -o build/cortao_bounce_check.exe && build/cortao_bounce_check.exe
#include <math.h>
#include <stdint.h>
#include <stdio.h>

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
    if (!fails) printf("cortao_bounce_check: all passed\n");
    return fails != 0;
}

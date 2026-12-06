// runtime/vk_ssfx_pure.h: the ambient occlusion settings as they apply, the camera's projection taken apart, the half
// size of the visibility bitmask's images, and when a history is last frame's. Prints each failed check and exits 1 on
// any.
//   clang -O1 -Iruntime tests/ssfx_check.c -o build/ssfx_check.exe && build/ssfx_check.exe
#include <stdio.h>

#include "vk_ssfx_pure.h"

static int fails;
#define CHECK(c) ((c) ? (void)0 : (void)(printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c), fails++))
#define NEAR(a, b) CHECK(fabsf((float)(a) - (float)(b)) < 1e-4f)

// The forest's projection of 2026-12-04 (docs/oot-notes.md): 1 / distance = 10 - 10 d, no jitter.
static void forest(float rows[44]) {
    memset(rows, 0, 44 * sizeof *rows);
    float *P = rows + 28;
    P[0] = 1.2063f, P[5] = 2.1445f, P[10] = -1.0f, P[11] = -0.1f, P[14] = -1.0f;
}

static void camera_logged(void) {
    float rows[44];
    forest(rows);
    SsfxCamera c;
    CHECK(ssfx_camera(rows, 0, &c));
    NEAR(c.proj_x, 1.2063f), NEAR(c.proj_y, 2.1445f), NEAR(c.off_x, 0), NEAR(c.off_y, 0);
    NEAR(c.depth_scale, -10.0f), NEAR(c.depth_offset, 10.0f), NEAR(c.sky, 1.0f);
    NEAR(c.unproject[0], 2 / 1.2063f), NEAR(c.unproject[1], -2 / 2.1445f);
    NEAR(c.unproject[2], -1 / 1.2063f), NEAR(c.unproject[3], 1 / 2.1445f);
    NEAR(c.project[0], 0.5f * 1.2063f), NEAR(c.project[1], -0.5f * 2.1445f), NEAR(c.project[2], -0.5f),
        NEAR(c.project[3], -0.5f);
}

static void camera_refuses_shear(void) {
    float rows[44];
    forest(rows);
    rows[28 + 1] = 0.01f;
    SsfxCamera c;
    CHECK(!ssfx_camera(rows, 0, &c));
}

static SsfxSettings resolve(int on, const char *m, int s, int r, int gi, int dbg) {
    SsfxCfgIn in = {on, m, s, r, gi, dbg};
    SsfxSettings o;
    ssfx_resolve(&in, &o);
    return o;
}

static SsfxSettings resolve_b(int on, const char *m, int s, int r, int gi, int dbg, const char *bounce) {
    SsfxCfgIn in = {on, m, s, r, gi, dbg, bounce};
    SsfxSettings o;
    ssfx_resolve(&in, &o);
    return o;
}

static void resolve_unknown_method(void) {
    SsfxSettings o = resolve(1, "ssgi", 100, 100, 100, 0);
    CHECK(o.method == SSFX_CORTAO), CHECK(o.bad_method == 1), CHECK(o.on);
    o = resolve(1, "", 100, 100, 100, 0);
    CHECK(o.method == SSFX_CORTAO), CHECK(o.bad_method == 0);
    o = resolve(1, "vbgi", 100, 100, 100, 0);
    CHECK(o.method == SSFX_VBGI), CHECK(o.bad_method == 0);
}

static void resolve_vbgi_ao_only(void) {
    CHECK(resolve(1, "vbgi", 0, 100, 50, 0).on);
    CHECK(!resolve(1, "vbgi", 0, 100, 0, 0).on);
    CHECK(!resolve(1, "cortao", 0, 100, 50, 0).on);
    CHECK(resolve(1, "cortao", 0, 100, 0, 1).on);
    CHECK(!resolve(0, "vbgi", 100, 100, 100, 0).on);
    CHECK(resolve(1, "cortao", 100, 100, 100, 2).debug == 1);
}

static void resolve_bounce(void) {
    CHECK(resolve_b(1, "cortao", 100, 100, 100, 0, "traced").bounce == SSFX_BOUNCE_TRACED);
    CHECK(resolve_b(1, "cortao", 100, 100, 100, 0, "fit").bounce == SSFX_BOUNCE_FIT);
    CHECK(resolve_b(1, "cortao", 100, 100, 100, 0, NULL).bounce == SSFX_BOUNCE_OFF);
    SsfxSettings o = resolve_b(1, "cortao", 100, 100, 100, 0, "rtgi");
    CHECK(o.bounce == SSFX_BOUNCE_OFF), CHECK(o.bad_bounce == 1);
    CHECK(resolve_b(1, "vbgi", 100, 100, 100, 0, "traced").bounce == SSFX_BOUNCE_OFF);
    CHECK(resolve_b(1, "cortao", 0, 100, 50, 0, "traced").on);    // the bounce alone
    CHECK(!resolve_b(1, "cortao", 0, 100, 50, 0, "fit").on);      // fit acts only through the occlusion
    CHECK(resolve_b(1, "cortao", 100, 100, 0, 0, "traced").bounce == SSFX_BOUNCE_OFF);
    CHECK(resolve_b(1, "cortao", 100, 100, 0, 0, "fit").bounce == SSFX_BOUNCE_OFF);
    o = resolve_b(1, "cortao", 100, 100, 0, 2, "traced");
    CHECK(o.bounce == SSFX_BOUNCE_TRACED), CHECK(o.debug == 2);
    o = resolve_b(1, "cortao", 100, 100, 100, 0, "off");
    CHECK(o.bounce == SSFX_BOUNCE_OFF), CHECK(o.bad_bounce == 0);
    o = resolve_b(1, "cortao", 100, 100, 100, 0, "");
    CHECK(o.bounce == SSFX_BOUNCE_OFF), CHECK(o.bad_bounce == 0);
    o = resolve_b(1, "cortao", 100, 100, 100, 2, "traced");
    CHECK(o.bounce == SSFX_BOUNCE_TRACED), CHECK(o.debug == 2);
    CHECK(resolve_b(1, "vbgi", 100, 100, 100, 0, "rtgi").bounce == SSFX_BOUNCE_OFF);
    CHECK(resolve_b(1, "cortao", 100, 100, 100, 2, "fit").debug == 1);
    CHECK(resolve_b(1, "cortao", 100, 100, 100, 2, NULL).debug == 1);
}

static void resolve_clamps(void) {
    SsfxSettings o = resolve(1, "vbgi", 150, 10, 500, 0);
    CHECK(o.strength == 100), CHECK(o.radius_cm == 25), CHECK(o.gi_strength == 200);
    CHECK(resolve(1, "vbgi", 50, 1000, -5, 0).gi_strength == 0);
    CHECK(resolve(1, "vbgi", 50, 1000, -5, 0).radius_cm == 400);
}

// The history is last frame's only when the composite ran on the frame before (the reprojection spans one frame)
static void history_fresh(void) {
    CHECK(vbgi_history_ok(1, 1, 41, 42));
    CHECK(!vbgi_history_ok(1, 1, 40, 42));   // a frame made the mask but had no composite
    CHECK(!vbgi_history_ok(0, 1, 41, 42));
    CHECK(!vbgi_history_ok(1, 0, 41, 42));
}

// The frames number the presents (runtime/vk_ssfx.c vk_ssfx_mask), and a present without the mask (a load, a
// full-screen menu, the ambient occlusion off) leaves the reprojection as it was: the gap in the numbers alone keeps
// the history from before it out. Presents 1-3 make the mask, 4-6 do not, 7 and 8 do.
static void history_gap(void) {
    static const int masked[9] = {0, 1, 1, 1, 0, 0, 0, 1, 1};
    static const int blended[9] = {0, 0, 1, 1, 0, 0, 0, 0, 1};
    int have_reproj = 0, hist_ok = 0;
    uint64_t hist_frame = 0;
    for (uint64_t p = 1; p < 9; p++) {
        if (!masked[p]) continue;
        CHECK(vbgi_history_ok(have_reproj, hist_ok, hist_frame, p) == blended[p]);
        have_reproj = 1, hist_ok = 1, hist_frame = p;
    }
}

static void half_sizes(void) {
    CHECK(vbgi_half(1494) == 747), CHECK(vbgi_half(963) == 482), CHECK(vbgi_half(1) == 1);
}

int main(void) {
    camera_logged();
    camera_refuses_shear();
    resolve_unknown_method();
    resolve_vbgi_ao_only();
    resolve_bounce();
    resolve_clamps();
    half_sizes();
    history_fresh();
    history_gap();
    if (!fails) printf("ssfx_check: all passed\n");
    return fails != 0;
}

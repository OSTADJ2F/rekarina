// Shared by the CORTAO ambient occlusion passes (runtime/vk_cortao.c): the scene depth as linear view distance and the
// view-space surface normal, rebuilt from that depth. OoT draws forward and keeps no normal buffer, and CORTAO wants one
// both in its prepass (packed beside the depth, for the occluders) and in its main pass (the centre pixel's hemisphere).
// View space as CORTAO takes it: the camera looks down -z, a normal facing the camera has a positive z.

// The linear view distance at pixel p, 0 for the sky or outside the image. L: x and y turn the stored depth into the
// inverse of the distance (1 / (d * x + y), CORTAO's depthScale and depthOffset), z is the depth the sky keeps.
float rk_linear_depth(sampler2D depth_tex, ivec2 p, ivec2 size, vec3 L) {
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size))) return 0.0;
    float d = texelFetch(depth_tex, p, 0).r;
    return d == L.z ? 0.0 : 1.0 / fma(d, L.x, L.y);
}

// The view-space position of the pixel centre p at distance lin. U: CORTAO's unprojectParams (texture coordinates to the
// direction at distance 1).
vec3 rk_view_pos(vec4 U, ivec2 p, ivec2 size, float lin) {
    vec2 uv = (vec2(p) + 0.5) / vec2(size);
    return vec3(fma(uv, U.xy, U.zw), -1.0) * lin;
}

// The surface normal at p from the depth of its four neighbours. On each axis the neighbour nearer in depth is taken, so
// a silhouette edge does not bend the normal of the surface in front of it toward the one behind; the normal is turned
// to face the camera. A pixel with no neighbour on either side of an axis (a lone pixel against the sky) faces the eye.
vec3 rk_normal(sampler2D depth_tex, ivec2 p, ivec2 size, vec4 U, vec3 L) {
    float c = rk_linear_depth(depth_tex, p, size, L);
    vec3 pc = rk_view_pos(U, p, size, c);
    float l = rk_linear_depth(depth_tex, p - ivec2(1, 0), size, L), r = rk_linear_depth(depth_tex, p + ivec2(1, 0), size, L);
    float u = rk_linear_depth(depth_tex, p - ivec2(0, 1), size, L), d = rk_linear_depth(depth_tex, p + ivec2(0, 1), size, L);
    bool right = r > 0.0 && (l <= 0.0 || abs(r - c) < abs(c - l));
    bool down = d > 0.0 && (u <= 0.0 || abs(d - c) < abs(c - u));
    vec3 dx = right ? rk_view_pos(U, p + ivec2(1, 0), size, r) - pc
                    : (l > 0.0 ? pc - rk_view_pos(U, p - ivec2(1, 0), size, l) : vec3(0.0));
    vec3 dy = down ? rk_view_pos(U, p + ivec2(0, 1), size, d) - pc
                   : (u > 0.0 ? pc - rk_view_pos(U, p - ivec2(0, 1), size, u) : vec3(0.0));
    vec3 n = cross(dx, dy);
    if (!(dot(n, n) > 1e-24)) return normalize(-pc);
    n = normalize(n);
    return dot(n, pc) > 0.0 ? -n : n;   // pc runs from the eye to the surface: a facing normal points against it
}

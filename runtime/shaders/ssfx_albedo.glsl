// The surface's colour as the screen-space effects guess it (vbgi_composite.comp, cortao_composite.comp). A forward
// renderer keeps no albedo apart from its light, so it is taken from the lit pixel's hue at a mean albedo of 0.4: too
// strong on very dark surfaces and too weak on bright ones.
vec3 ssfx_albedo(vec3 lit) {
    float lum = dot(lit, vec3(0.2126, 0.7152, 0.0722));
    return clamp(min(lit / max(lum, 1e-4), vec3(4.0)) * 0.4, 0.0, 1.0);
}

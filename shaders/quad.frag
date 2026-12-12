#version 450

layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_local;
layout(location = 2) flat in vec4 v_shape;
layout(location = 3) in vec2 v_uv;
layout(set = 0, binding = 1) uniform sampler2D atlas;  // glyph coverage (R8)
layout(set = 1, binding = 0) uniform sampler2D image;  // mode 2: the drawn image (sRGB)
layout(location = 0) out vec4 out_color;

void main() {
    vec4 color = v_color;
    float radius = v_shape.z;
    // The mode is constant per draw, so sampling inside these branches is uniform control flow.
    int mode = int(v_shape.w + 0.5);
    if (mode == 1) {
        color.a *= texture(atlas, v_uv).r;
        radius = 0.0;
    } else if (mode == 2) {
        color *= texture(image, v_uv);
    } else if (mode == 3) {
        // Soft round particle: alpha falls smoothly to zero at the rim.
        float r2 = clamp(dot(v_local, v_local) * 4.0, 0.0, 1.0);
        float k = 1.0 - r2;
        color.a *= k * k;
        radius = 0.0;
    }
    if (radius > 0.0) {
        // Signed distance to a rounded box, antialiased over one pixel.
        vec2 half_size = v_shape.xy;
        vec2 p = abs(v_local * 2.0 * half_size) - (half_size - vec2(radius));
        float d = length(max(p, 0.0)) + min(max(p.x, p.y), 0.0) - radius;
        color.a *= clamp(0.5 - d / max(fwidth(d), 1e-6), 0.0, 1.0);
    }
    out_color = color;
}

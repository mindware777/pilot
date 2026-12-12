#version 450
#extension GL_EXT_multiview : require

// Both eyes' view-projection, indexed by the multiview view index.
layout(set = 0, binding = 0) uniform Views {
    mat4 view_proj[2];
};

layout(push_constant) uniform Quad {
    mat4 model;  // maps the unit quad (x,y in -0.5..0.5, z = 0, facing +Z) into the world
    vec4 color;  // linear RGBA
    vec4 shape;  // half_width, half_height, corner_radius (meters), mode (0 solid, 1 glyph, 2 image, 3 soft particle)
    vec4 uv;     // glyph atlas rect: u0, v0 (top-left), u1, v1
} quad;

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_local;  // -0.5..0.5 across the quad
layout(location = 2) flat out vec4 v_shape;
layout(location = 3) out vec2 v_uv;

const vec2 CORNERS[6] = vec2[](
    vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(0.5, 0.5),
    vec2(-0.5, -0.5), vec2(0.5, 0.5), vec2(-0.5, 0.5)
);

void main() {
    vec2 c = CORNERS[gl_VertexIndex];
    gl_Position = view_proj[gl_ViewIndex] * quad.model * vec4(c, 0.0, 1.0);
    v_color = quad.color;
    v_local = c;
    v_shape = quad.shape;
    // Local +y is up while atlas v grows downward.
    v_uv = mix(quad.uv.xw, quad.uv.zy, c + 0.5);
}

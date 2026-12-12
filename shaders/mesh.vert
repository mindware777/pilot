#version 450
#extension GL_EXT_multiview : require

layout(set = 0, binding = 0) uniform Views {
    mat4 view_proj[2];
    vec4 eye[2];  // world-space eye positions (xyz)
};

layout(push_constant) uniform Draw {
    mat4 model;
    vec4 base_color;  // material factor * tint (linear)
    vec4 emissive;    // rgb; w = 1 if the material has a base color texture
} draw;

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec4 v_color;
layout(location = 4) flat out vec3 v_eye;

void main() {
    vec4 world = draw.model * vec4(a_position, 1.0);
    gl_Position = view_proj[gl_ViewIndex] * world;
    v_world = world.xyz;
    // Fine for rotations and uniform scale (what exported props use).
    v_normal = mat3(draw.model) * a_normal;
    v_uv = a_uv;
    v_color = a_color;
    v_eye = eye[gl_ViewIndex].xyz;
}

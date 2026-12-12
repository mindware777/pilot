#version 450

layout(push_constant) uniform Draw {
    mat4 model;
    vec4 base_color;
    vec4 emissive;
} draw;

layout(set = 1, binding = 0) uniform sampler2D base_texture;

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec4 v_color;
layout(location = 4) flat in vec3 v_eye;
layout(location = 0) out vec4 out_color;

// One fixed sun plus sky/ground ambient: readable shapes, no light setup needed.
const vec3 SUN_DIR = normalize(vec3(0.4, 1.0, 0.3));
const vec3 SUN = vec3(0.85, 0.8, 0.75);
const vec3 SKY = vec3(0.35, 0.38, 0.45);
const vec3 GROUND = vec3(0.15, 0.13, 0.12);

void main() {
    vec3 n = normalize(v_normal);
    // Two-sided: light the face that points at the viewer.
    if (dot(n, v_eye - v_world) < 0.0) {
        n = -n;
    }
    vec4 albedo = draw.base_color * v_color;
    if (draw.emissive.w > 0.5) {
        albedo *= texture(base_texture, v_uv);
    }
    vec3 ambient = mix(GROUND, SKY, n.y * 0.5 + 0.5);
    vec3 light = ambient + SUN * max(dot(n, SUN_DIR), 0.0);
    out_color = vec4(albedo.rgb * light + draw.emissive.rgb, albedo.a);
}

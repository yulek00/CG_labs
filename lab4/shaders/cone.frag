#version 450

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec4 in_light_space_pos;

layout(location = 0) out vec4 out_color;

struct PointLight {
    vec3 position;
    vec3 color;
};

struct SpotLight {
    vec3 position;
    vec3 color;
    vec3 direction;
    float inner_angle;
    float outer_angle;
};

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 light_space_matrix;
    vec3 camera_position;
    vec3 directional_light_direction;
    vec3 directional_light_color;
    vec3 ambient_light;
    uint point_light_count;
    uint spot_light_count;
} scene_uniforms;

layout(std430, set = 0, binding = 1) buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) buffer SpotLights {
    SpotLight spot_lights[];
};

layout(set = 0, binding = 3) uniform sampler2DShadow shadow_map;

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec3 albedo;
    vec3 specular;
    float alpha;
} model_uniforms;

layout(set = 1, binding = 1) uniform sampler2D albedo_tex;
layout(set = 1, binding = 2) uniform sampler2D specular_tex;
layout(set = 1, binding = 3) uniform sampler2D emissive_tex;

layout(push_constant) uniform PushConstants {
    float time;
    uint nontrivial_sampling;
} pc;

vec3 calcBlinnPhong(vec3 n, vec3 l, vec3 v, vec3 light_color, vec3 kd, vec3 ks) {
    float cos_theta = max(dot(n, l), 0.0);
    vec3 h = normalize(l + v);
    float cos_phi = max(dot(n, h), 0.0);
    float spec = (cos_theta > 0.0) ? pow(cos_phi, max(model_uniforms.alpha, 1.0)) : 0.0;
    return light_color * (cos_theta * kd + spec * ks);
}

float calculateShadow(vec4 light_space_pos) {
    vec3 proj_coords = light_space_pos.xyz / light_space_pos.w;
    proj_coords.xy = proj_coords.xy * 0.5 + 0.5;

    if (proj_coords.z > 1.0 || proj_coords.x < 0.0 || proj_coords.x > 1.0 || 
        proj_coords.y < 0.0 || proj_coords.y > 1.0) {
        return 1.0;
    }

    float shadow = 0.0;
    vec2 texel_size = 1.0 / textureSize(shadow_map, 0);
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            shadow += texture(shadow_map, vec3(proj_coords.xy + vec2(x, y) * texel_size, proj_coords.z));
        }
    }
    return shadow / 9.0;
}

void main() {
    if (model_uniforms.alpha < 0.0) {
        out_color = vec4(model_uniforms.albedo, 1.0);
        return;
    }

    vec3 sampled_albedo;
    vec3 sampled_spec;
    vec3 sampled_emissive;

    if (pc.nontrivial_sampling != 0u) {
        vec2 uv1 = in_uv * 2.0 + vec2(0.15 * sin(pc.time + in_uv.y * 6.2831), 0.15 * cos(pc.time + in_uv.x * 6.2831));
        vec2 uv2 = in_uv * 2.0 - vec2(0.2 * pc.time, -0.15 * pc.time);

        vec3 tex1 = texture(albedo_tex, uv1).rgb;
        vec3 tex2 = texture(albedo_tex, uv2).rgb;
        vec3 color_mod = 0.75 + 0.25 * cos(pc.time * 2.0 + vec3(0.0, 2.0, 4.0) + in_uv.xyx * 3.1415);

        sampled_albedo = mix(tex1, tex2, 0.5) * color_mod;
        sampled_spec = mix(texture(specular_tex, uv1).rgb, texture(specular_tex, uv2).rgb, 0.5);
        sampled_emissive = mix(texture(emissive_tex, uv1).rgb, texture(emissive_tex, uv2).rgb, 0.5);
    } else {
        sampled_albedo = texture(albedo_tex, in_uv).rgb;
        sampled_spec = texture(specular_tex, in_uv).rgb;
        sampled_emissive = texture(emissive_tex, in_uv).rgb;
    }

    vec3 kd = sampled_albedo * model_uniforms.albedo;
    vec3 ks = sampled_spec * model_uniforms.specular;

    vec3 n = normalize(in_normal);
    vec3 v = normalize(scene_uniforms.camera_position - in_world_pos);

    vec3 color = scene_uniforms.ambient_light * kd;

    vec3 dir_l = normalize(-scene_uniforms.directional_light_direction);
    float shadow_factor = calculateShadow(in_light_space_pos);
    color += shadow_factor * calcBlinnPhong(n, dir_l, v, scene_uniforms.directional_light_color, kd, ks);

    for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
        vec3 to_light = point_lights[i].position - in_world_pos;
        float d = length(to_light);
        vec3 l = to_light / max(d, 0.0001);
        float falloff = 1.0 / max(d * d, 0.0001);
        color += calcBlinnPhong(n, l, v, point_lights[i].color * falloff, kd, ks);
    }

    for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
        vec3 to_light = spot_lights[i].position - in_world_pos;
        float d = length(to_light);
        vec3 l = to_light / max(d, 0.0001);
        float falloff = 1.0 / max(d * d, 0.0001);

        float theta = dot(-l, normalize(spot_lights[i].direction));
        float soft_edge = smoothstep(spot_lights[i].outer_angle, spot_lights[i].inner_angle, theta);
        color += calcBlinnPhong(n, l, v, spot_lights[i].color * falloff * soft_edge, kd, ks);
    }

    color += sampled_emissive;

    out_color = vec4(color, 1.0);
}
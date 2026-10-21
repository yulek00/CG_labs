#version 450

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_normal;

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

layout(std140, set = 1, binding = 0) uniform ModelUniform {
	mat4 model;
	vec3 albedo;
	vec3 specular;
	float alpha;
} model_uniforms;

vec3 calcBlinnPhong(vec3 n, vec3 l, vec3 v, vec3 light_color) {
	float cos_theta = max(dot(n, l), 0.0);
	vec3 h = normalize(l + v);
	float cos_phi = max(dot(n, h), 0.0);
	float spec = (cos_theta > 0.0) ? pow(cos_phi, model_uniforms.alpha) : 0.0;
	return light_color * (cos_theta * model_uniforms.albedo + spec * model_uniforms.specular);
}

void main() {
	if (model_uniforms.alpha < 0.0) {
		out_color = vec4(model_uniforms.albedo, 1.0);
		return;
	}

	vec3 n = normalize(in_normal);
	vec3 v = normalize(scene_uniforms.camera_position - in_world_pos);

	vec3 color = scene_uniforms.ambient_light * model_uniforms.albedo;
	vec3 dir_l = normalize(-scene_uniforms.directional_light_direction);
	color += calcBlinnPhong(n, dir_l, v, scene_uniforms.directional_light_color);

	for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
		vec3 to_light = point_lights[i].position - in_world_pos;
		float d = length(to_light);
		vec3 l = to_light / max(d, 0.0001);
		float falloff = 1.0 / max(d * d, 0.0001);
		color += calcBlinnPhong(n, l, v, point_lights[i].color * falloff);
	}

	for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
		vec3 to_light = spot_lights[i].position - in_world_pos;
		float d = length(to_light);
		vec3 l = to_light / max(d, 0.0001);
		float falloff = 1.0 / max(d * d, 0.0001);

		float theta = dot(-l, normalize(spot_lights[i].direction));
		float soft_edge = smoothstep(spot_lights[i].outer_angle, spot_lights[i].inner_angle, theta);
		color += calcBlinnPhong(n, l, v, spot_lights[i].color * falloff * soft_edge);
	}

	out_color = vec4(color, 1.0);
}
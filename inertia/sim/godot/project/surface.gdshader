// Flat track surfaces: a base colour with world-space noise (Godot's mottled
// tarmac look) and optional stripes along the lap (kerbs). Colours are sRGB.
shader_type spatial;
render_mode unshaded, cull_disabled;

uniform vec3 albedo = vec3(0.5);
uniform vec3 stripe_albedo = vec3(0.5);
uniform float stripe_m = 0.0;  // stripe length along the lap; 0 disables stripes
uniform sampler2D noise : filter_linear_mipmap_anisotropic, repeat_enable;
uniform float noise_m = 1.0;  // world metres per noise tile
uniform float noise_strength = 0.0;  // peak deviation, sRGB units of 1

varying vec3 world;

void vertex() {
	world = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec3 colour = albedo;
	if (stripe_m > 0.0 && mod(floor(UV.x / stripe_m), 2.0) > 0.5) {
		colour = stripe_albedo;
	}
	colour += (texture(noise, world.xz / noise_m).r - 0.5) * 2.0 * noise_strength;
	// The compatibility renderer writes unshaded albedo to the frame as is (sRGB).
	ALBEDO = clamp(colour, 0.0, 1.0);
}

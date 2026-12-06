// Flat track surfaces: a base colour with world-space noise (Godot's mottled
// tarmac look). Colours are sRGB.
shader_type spatial;
render_mode unshaded, cull_disabled;

uniform vec3 albedo = vec3(0.5);
uniform sampler2D noise : filter_linear_mipmap_anisotropic, repeat_enable;
uniform float noise_m = 1.0;  // world metres per noise tile
uniform float noise_strength = 0.0;  // peak deviation, sRGB units of 1

varying vec3 world;

void vertex() {
	world = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec3 colour = albedo;
	colour += (texture(noise, world.xz / noise_m).r - 0.5) * 2.0 * noise_strength;
	// The compatibility renderer writes unshaded albedo to the frame as is (sRGB).
	ALBEDO = clamp(colour, 0.0, 1.0);
}

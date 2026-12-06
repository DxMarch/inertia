shader_type sky;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fbm(vec2 p) { float v = 0.0; float a = 0.5; for (int i = 0; i < 5; i++) { v += a * noise(p); p *= 2.1; a *= 0.5; } return v; }
void sky() {
	float up = clamp(EYEDIR.y, 0.0, 1.0);
	vec3 col = mix(vec3(0.78, 0.84, 0.90), vec3(0.32, 0.53, 0.82), pow(up, 0.6));
	vec2 uv = EYEDIR.xz / max(EYEDIR.y + 0.08, 0.02) * 1.5;
	float c = smoothstep(0.48, 0.75, fbm(uv));
	col = mix(col, vec3(0.97), c * smoothstep(0.0, 0.12, up));
	if (EYEDIR.y < 0.0) { col = vec3(0.36, 0.48, 0.28); }
	COLOR = col;
}

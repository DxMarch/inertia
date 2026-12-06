shader_type sky;
void sky() {
	float up = clamp(EYEDIR.y, 0.0, 1.0);
	// plain gradient like the dataset's onboard frames: no clouds
	vec3 col = mix(vec3(0.65, 0.72, 0.82), vec3(0.20, 0.43, 0.71), pow(up, 0.3));
	if (EYEDIR.y < 0.0) { col = vec3(0.29, 0.40, 0.25); }
	COLOR = col;
}

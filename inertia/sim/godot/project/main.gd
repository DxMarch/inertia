# Renders onboard camera frames for inertia's race-server recreation.
#
# Python (inertia/sim/godot/camera.py) listens on a local port and starts this
# project with `-- --port N`. Every message either way is a JSON header and a
# binary payload, each prefixed by its byte length (u32, little endian).
#
#   setup   builds the scene: sky, sun, track surfaces, cars
#   render  places the camera and cars, renders one frame per view, returns RGB
#   quit    exits
#
# Map coordinates (x, y, yaw) become Godot's (x, height, -y); a yaw turns a
# model about +Y, so models are built facing +X with their left towards -Z.
extends Node

const SURFACE_SHADER := preload("res://surface.gdshader")

var peer := StreamPeerTCP.new()
var viewport: SubViewport
var camera: Camera3D
var sun: DirectionalLight3D
var world_env: WorldEnvironment
var track_root: Node3D
var cars: Array[Node3D] = []
var camera_height := 0.2
var camera_pitch_deg := 8.0
var camera_forward_m := 0.0


func _ready() -> void:
	var args := OS.get_cmdline_user_args()
	var port := int(args[args.find("--port") + 1])
	if peer.connect_to_host("127.0.0.1", port) != OK:
		push_error("cannot connect to port %d" % port)
		get_tree().quit(2)
		return
	while peer.get_status() == StreamPeerTCP.STATUS_CONNECTING:
		peer.poll()
		OS.delay_msec(1)
	if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		push_error("connection to port %d failed" % port)
		get_tree().quit(2)
		return
	peer.set_no_delay(true)
	_serve()


func _serve() -> void:
	while true:
		var message := _receive()
		if message.is_empty():
			get_tree().quit(1)
			return
		var header: Dictionary = message[0]
		var payload: PackedByteArray = message[1]
		match header.get("op", ""):
			"setup":
				_setup(header, payload)
				# Two frames let Godot compile shaders and upload meshes.
				await RenderingServer.frame_post_draw
				await RenderingServer.frame_post_draw
				_send({"ok": true, "adapter": RenderingServer.get_video_adapter_name()})
			"render":
				var frames := PackedByteArray()
				for view in header["views"]:
					_place(view)
					await RenderingServer.frame_post_draw
					var image := viewport.get_texture().get_image()
					image.convert(Image.FORMAT_RGB8)
					frames.append_array(image.get_data())
				_send({"ok": true, "count": header["views"].size()}, frames)
			"quit":
				_send({"ok": true})
				get_tree().quit(0)
				return
			_:
				_send({"ok": false, "error": "unknown op"})


# --- transport -------------------------------------------------------------

func _read_exact(count: int) -> PackedByteArray:
	if count == 0:
		return PackedByteArray()
	var result := peer.get_data(count)
	if result[0] != OK:
		return PackedByteArray()
	return result[1]


func _receive() -> Array:
	var size_bytes := _read_exact(4)
	if size_bytes.size() != 4:
		return []
	var header_bytes := _read_exact(size_bytes.decode_u32(0))
	var payload_size := _read_exact(4)
	if payload_size.size() != 4:
		return []
	var payload := _read_exact(payload_size.decode_u32(0))
	var header = JSON.parse_string(header_bytes.get_string_from_utf8())
	if typeof(header) != TYPE_DICTIONARY:
		return []
	return [header, payload]


func _send(header: Dictionary, payload := PackedByteArray()) -> void:
	var header_bytes := JSON.stringify(header).to_utf8_buffer()
	var sizes := PackedByteArray()
	sizes.resize(4)
	sizes.encode_u32(0, header_bytes.size())
	peer.put_data(sizes)
	peer.put_data(header_bytes)
	sizes.encode_u32(0, payload.size())
	peer.put_data(sizes)
	if payload.size():
		peer.put_data(payload)


# --- scene -------------------------------------------------------------------

func _colour(rgb: Array) -> Color:
	return Color8(int(rgb[0]), int(rgb[1]), int(rgb[2]))


func _srgb(rgb: Array) -> Vector3:
	return Vector3(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


func _setup(header: Dictionary, payload: PackedByteArray) -> void:
	if viewport:
		viewport.queue_free()
	cars.clear()
	var size: Array = header["size"]
	viewport = SubViewport.new()
	viewport.size = Vector2i(int(size[0]), int(size[1]))
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	viewport.msaa_3d = int(header.get("msaa", 0))
	viewport.own_world_3d = true
	add_child(viewport)

	var cam: Dictionary = header["camera"]
	camera = Camera3D.new()
	camera.keep_aspect = Camera3D.KEEP_WIDTH
	camera.fov = float(cam["hfov_deg"])
	camera.near = float(cam.get("near_m", 0.02))
	camera.far = float(cam.get("far_m", 600.0))
	camera.cull_mask = 1
	camera_height = float(cam["height_m"])
	camera_pitch_deg = float(cam["pitch_deg"])
	camera_forward_m = float(cam.get("forward_m", 0.0))
	viewport.add_child(camera)

	_setup_environment(header["environment"])
	track_root = Node3D.new()
	viewport.add_child(track_root)
	var offset := 0
	for surface in header["surfaces"]:
		offset = _add_surface(surface, payload, offset)
	var model: Dictionary = header.get("car_model", {})
	for index in header.get("cars", []).size():
		var car := _build_car(model, _colour(header["cars"][index]))
		car.visible = false
		viewport.add_child(car)
		cars.append(car)


func _setup_environment(spec: Dictionary) -> void:
	var sky_material := ProceduralSkyMaterial.new()
	sky_material.sky_top_color = _colour(spec["sky_top"])
	sky_material.sky_horizon_color = _colour(spec["sky_horizon"])
	sky_material.sky_curve = float(spec.get("sky_curve", 0.15))
	sky_material.ground_horizon_color = _colour(spec["ground_horizon"])
	sky_material.ground_bottom_color = _colour(spec["ground_horizon"])
	sky_material.sun_angle_max = float(spec.get("sun_angle_max_deg", 30.0))
	sky_material.sun_curve = float(spec.get("sun_curve", 0.15))
	sky_material.sky_energy_multiplier = float(spec.get("sky_energy", 1.0))
	var sky := Sky.new()
	sky.sky_material = sky_material
	var environment := Environment.new()
	environment.background_mode = Environment.BG_SKY
	environment.sky = sky
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	environment.ambient_light_energy = float(spec.get("ambient_energy", 1.0))
	environment.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	world_env = WorldEnvironment.new()
	world_env.environment = environment
	viewport.add_child(world_env)

	sun = DirectionalLight3D.new()
	sun.light_color = _colour(spec["sun_colour"])
	sun.light_energy = float(spec.get("sun_energy", 1.0))
	sun.shadow_enabled = bool(spec.get("shadows", false))
	var elevation := deg_to_rad(float(spec["sun_elevation_deg"]))
	var azimuth := deg_to_rad(float(spec["sun_azimuth_deg"]))
	# Direction towards the sun in Godot coordinates; the light shines the other way.
	var towards := Vector3(cos(elevation) * cos(azimuth), sin(elevation), -cos(elevation) * sin(azimuth))
	viewport.add_child(sun)
	sun.basis = Basis.looking_at(-towards, Vector3.UP if absf(towards.y) < 0.999 else Vector3.FORWARD)


func _noise_texture(spec: Dictionary) -> NoiseTexture2D:
	var noise := FastNoiseLite.new()
	noise.seed = int(spec.get("seed", 0))
	noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	noise.frequency = float(spec.get("frequency", 0.01))
	noise.fractal_octaves = int(spec.get("octaves", 5))
	var texture := NoiseTexture2D.new()
	texture.width = int(spec.get("texels", 512))
	texture.height = int(spec.get("texels", 512))
	texture.seamless = true
	texture.generate_mipmaps = true
	texture.noise = noise
	return texture


func _add_surface(spec: Dictionary, payload: PackedByteArray, offset: int) -> int:
	var count := int(spec["vertices"])
	var positions := payload.slice(offset, offset + count * 12).to_float32_array()
	offset += count * 12
	var uvs := payload.slice(offset, offset + count * 8).to_float32_array()
	offset += count * 8
	var vertices := PackedVector3Array()
	vertices.resize(count)
	var uv := PackedVector2Array()
	uv.resize(count)
	for i in count:
		vertices[i] = Vector3(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2])
		uv[i] = Vector2(uvs[2 * i], uvs[2 * i + 1])
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_TEX_UV] = uv
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)

	var material := ShaderMaterial.new()
	material.shader = SURFACE_SHADER
	material.set_shader_parameter("albedo", _srgb(spec["colour"]))
	material.set_shader_parameter("stripe_albedo", _srgb(spec.get("stripe_colour", spec["colour"])))
	material.set_shader_parameter("stripe_m", float(spec.get("stripe_m", 0.0)))
	material.render_priority = int(spec.get("priority", 0))
	if spec.has("noise"):
		material.set_shader_parameter("noise", _noise_texture(spec["noise"]))
		material.set_shader_parameter("noise_m", float(spec["noise"].get("tile_m", 4.0)))
		material.set_shader_parameter("noise_strength", float(spec["noise"].get("strength", 0.0)))
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.material_override = material
	instance.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	track_root.add_child(instance)
	return offset


func _shaded(colour: Color) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = colour
	material.roughness = 0.9
	return material


# --- cars --------------------------------------------------------------------

func _box(parent: Node3D, size: Vector3, position: Vector3, colour: Color) -> void:
	var mesh := BoxMesh.new()
	mesh.size = size
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.position = position
	instance.material_override = _shaded(colour)
	parent.add_child(instance)


# An open-wheel car facing +X, its origin at the physics reference point.
func _build_car(model: Dictionary, colour: Color) -> Node3D:
	var car := Node3D.new()
	var length := float(model.get("length_m", 0.58))
	var width := float(model.get("width_m", 0.31))
	var front := float(model.get("front_axle_m", 0.15875))
	var rear := float(model.get("rear_axle_m", 0.17145))
	var radius := float(model.get("wheel_radius_m", 0.05))
	var tyre := float(model.get("wheel_width_m", 0.045))
	var dark := Color8(25, 25, 28)
	var centre := (front - rear) / 2.0
	for axle in [front, -rear]:
		for side in [-1.0, 1.0]:
			var wheel := CylinderMesh.new()
			wheel.top_radius = radius
			wheel.bottom_radius = radius
			wheel.height = tyre
			wheel.radial_segments = 12
			var instance := MeshInstance3D.new()
			instance.mesh = wheel
			instance.rotation = Vector3(PI / 2, 0, 0)
			instance.position = Vector3(axle, radius, side * (width - tyre) / 2.0)
			instance.material_override = _shaded(dark)
			car.add_child(instance)
	var body := width - 2.0 * tyre - 0.03
	_box(car, Vector3(length * 0.62, 0.05, body * 0.45), Vector3(centre + 0.02, 0.055, 0), colour)  # tub
	_box(car, Vector3(length * 0.22, 0.03, body * 0.3), Vector3(centre + length * 0.38, 0.045, 0), colour)  # nose
	_box(car, Vector3(length * 0.3, 0.04, body), Vector3(centre - 0.03, 0.045, 0), colour)  # sidepods
	_box(car, Vector3(length * 0.28, 0.05, body * 0.35), Vector3(centre - 0.12, 0.095, 0), colour)  # engine cover
	_box(car, Vector3(0.05, 0.008, width * 0.92), Vector3(length / 2.0 - 0.03, 0.018, 0), colour.darkened(0.3))  # front wing
	_box(car, Vector3(0.05, 0.008, width * 0.7), Vector3(-length / 2.0 + 0.04, 0.13, 0), dark)  # rear wing
	for side in [-1.0, 1.0]:
		_box(car, Vector3(0.07, 0.07, 0.006), Vector3(-length / 2.0 + 0.04, 0.1, side * width * 0.35), colour)
	_box(car, Vector3(length * 0.92, 0.01, body * 0.8), Vector3(centre, 0.022, 0), dark)  # floor
	var helmet := SphereMesh.new()
	helmet.radius = 0.022
	helmet.height = 0.044
	var head := MeshInstance3D.new()
	head.mesh = helmet
	head.position = Vector3(centre + 0.01, 0.095, 0)
	head.material_override = _shaded(Color8(240, 240, 240))
	car.add_child(head)
	return car


# --- per frame ---------------------------------------------------------------

func _place(view: Dictionary) -> void:
	var pose: Array = view["camera"]
	var yaw := float(pose[2])
	var forward := Vector3(cos(yaw), 0.0, -sin(yaw))
	camera.position = Vector3(float(pose[0]), camera_height, -float(pose[1])) + forward * camera_forward_m
	camera.rotation = Vector3(deg_to_rad(-camera_pitch_deg), yaw - PI / 2.0, 0.0)
	var poses: Array = view.get("cars", [])
	for index in cars.size():
		var car := cars[index]
		var car_pose = poses[index] if index < poses.size() else null
		car.visible = car_pose != null
		if car_pose != null:
			car.position = Vector3(float(car_pose[0]), 0.0, -float(car_pose[1]))
			car.rotation = Vector3(0.0, float(car_pose[2]), 0.0)

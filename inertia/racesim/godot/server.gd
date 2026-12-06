# Render server for inertia.racesim: builds the circuit from a scene JSON written by
# inertia/racesim/godot_camera.py, then renders one frame per request over TCP.
# Request: one JSON line {"cam": [x, y, z, yaw, pitch_down_deg], "cars": [[x, y, yaw, paint_r, paint_g, paint_b, trim_r, trim_g, trim_b], ...]}.
# Reply: width*height*3 bytes of RGB. Sim coordinates (x, y, z up) map to Godot (x, z, -y).
extends SceneTree

const OpenWheelCar = preload("res://open_wheel_car.gd")
# The GP1 replay's car looks ~15% bigger than the 0.58 x 0.31 m physics footprint at the
# replay-fitted chase rig, so only the drawn model is scaled; collisions keep the footprint.
const CAR_VISUAL_SCALE := 1.15

var viewport: SubViewport
var camera: Camera3D
var cars: Array[OpenWheelCar] = []
var world: Node3D

func _init():
	var args := OS.get_cmdline_user_args()
	var scene_path: String = args[0]
	var port := int(args[1])
	var scene = JSON.parse_string(FileAccess.get_file_as_string(scene_path))
	viewport = SubViewport.new()
	viewport.size = Vector2i(int(scene["width"]), int(scene["height"]))
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	viewport.msaa_3d = Viewport.MSAA_2X
	get_root().add_child(viewport)
	world = Node3D.new()
	viewport.add_child(world)
	_environment(scene)
	for part in scene["meshes"]:
		await _mesh(part)
	camera = Camera3D.new()
	camera.keep_aspect = Camera3D.KEEP_WIDTH
	camera.fov = float(scene["hfov_deg"])
	camera.near = 0.03
	camera.far = 200.0
	world.add_child(camera)
	var server := TCPServer.new()
	server.listen(port, "127.0.0.1")
	print("READY ", port)
	while not server.is_connection_available():
		await create_timer(0.01).timeout
	var peer := server.take_connection()
	peer.set_no_delay(true)
	var buffer := ""
	while peer.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		peer.poll()
		var available := peer.get_available_bytes()
		if available == 0:
			await process_frame
			continue
		buffer += peer.get_utf8_string(available)
		while buffer.find("\n") >= 0:
			var line := buffer.substr(0, buffer.find("\n"))
			buffer = buffer.substr(buffer.find("\n") + 1)
			var request = JSON.parse_string(line)
			if request == null or request.has("quit"):
				quit()
				return
			_pose(request)
			await RenderingServer.frame_post_draw
			var image := viewport.get_texture().get_image()
			image.convert(Image.FORMAT_RGB8)
			peer.put_data(image.get_data())
	quit()

func _to_godot(x: float, y: float, z: float) -> Vector3:
	return Vector3(x, z, -y)

func _environment(scene):
	var env := Environment.new()
	var sky_material := ShaderMaterial.new()
	var shader: Shader = load("res://sky.gdshader")
	sky_material.shader = shader
	var sky := Sky.new()
	sky.sky_material = sky_material
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_energy = 0.5
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.85, 0.85, 0.85)
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	var holder := WorldEnvironment.new()
	holder.environment = env
	world.add_child(holder)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-55, 35, 0)
	sun.light_energy = 0.9
	sun.shadow_enabled = true
	world.add_child(sun)

func _mesh(part):
	var vertices := PackedVector3Array()
	var colours := PackedColorArray()
	var flat: Array = part["vertices"]
	var cols: Array = part["colours"]
	for i in range(0, flat.size(), 3):
		vertices.append(_to_godot(flat[i], flat[i + 1], flat[i + 2]))
	for i in range(0, cols.size(), 3):
		colours.append(Color(cols[i] / 255.0, cols[i + 1] / 255.0, cols[i + 2] / 255.0))
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_COLOR] = colours
	var speckle = part.get("speckle")
	if speckle != null:
		# ground-plane UVs, one 256-texel noise tile per speckle[0] metres
		var uvs := PackedVector2Array()
		for v in vertices:
			uvs.append(Vector2(v.x, v.z) / float(speckle[0]))
		arrays[Mesh.ARRAY_TEX_UV] = uvs
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var material := StandardMaterial3D.new()
	material.vertex_color_use_as_albedo = true
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	material.roughness = float(part.get("roughness", 0.9))
	# no sun glints: the dataset's ground keeps one shade whichever way the car faces
	material.metallic_specular = 0.0
	if speckle != null:
		# value noise shading the vertex colour from speckle[1] up to 1.0
		var noise := FastNoiseLite.new()
		noise.noise_type = FastNoiseLite.TYPE_VALUE
		noise.frequency = float(speckle[2])
		var low := float(speckle[1])
		var ramp := Gradient.new()
		ramp.set_color(0, Color(low, low, low))
		ramp.set_color(1, Color(1.0, 1.0, 1.0))
		var texture := NoiseTexture2D.new()
		texture.noise = noise
		texture.color_ramp = ramp
		texture.seamless = true
		texture.generate_mipmaps = true
		texture.width = 256
		texture.height = 256
		await texture.changed
		material.albedo_texture = texture
		material.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	var node := MeshInstance3D.new()
	node.mesh = mesh
	node.material_override = material
	# flat ground casting onto itself gives shadow-acne stripes; only cars cast shadows
	node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	world.add_child(node)

func _pose(request):
	var cam: Array = request["cam"]
	camera.position = _to_godot(cam[0], cam[1], cam[2])
	camera.rotation = Vector3(deg_to_rad(-cam[4]), cam[3] - PI / 2, 0)
	var wanted: Array = request["cars"]
	while cars.size() < wanted.size():
		var car := OpenWheelCar.new()
		car.scale = Vector3.ONE * CAR_VISUAL_SCALE
		world.add_child(car)
		cars.append(car)
	for i in range(cars.size()):
		var node := cars[i]
		node.visible = i < wanted.size()
		if node.visible:
			var c: Array = wanted[i]
			node.position = _to_godot(c[0], c[1], 0.0)
			node.rotation = Vector3(0, c[2], 0)
			node.set_livery(Color8(int(c[3]), int(c[4]), int(c[5])), Color8(int(c[6]), int(c[7]), int(c[8])))

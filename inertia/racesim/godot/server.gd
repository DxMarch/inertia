# Render server for inertia.racesim: builds the circuit from a scene JSON written by
# inertia/racesim/godot_camera.py, then renders one onboard frame per request over TCP.
# Request: one JSON line {"cam": [x, y, yaw], "cars": [[x, y, yaw, r, g, b], ...]}.
# Reply: width*height*3 bytes of RGB. Sim coordinates (x, y, z up) map to Godot (x, z, -y).
extends SceneTree

var viewport: SubViewport
var camera: Camera3D
var cars: Array = []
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
		_mesh(part)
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
			_pose(request, float(scene["cam_height"]), float(scene["pitch_deg"]))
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
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var material := StandardMaterial3D.new()
	material.vertex_color_use_as_albedo = true
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	material.roughness = float(part.get("roughness", 0.9))
	var node := MeshInstance3D.new()
	node.mesh = mesh
	node.material_override = material
	world.add_child(node)

func _car(colour: Color) -> Node3D:
	var car := Node3D.new()
	var body := StandardMaterial3D.new()
	body.albedo_color = colour
	body.metallic = 0.3
	body.roughness = 0.4
	var black := StandardMaterial3D.new()
	black.albedo_color = Color(0.06, 0.06, 0.06)
	# sim car frame: x forward, y left, z up; boxes as (centre, size)
	var parts = [
		[Vector3(0, 0, 0.045), Vector3(0.50, 0.12, 0.06), body],
		[Vector3(0.05, 0, 0.075), Vector3(0.16, 0.09, 0.05), body],
		[Vector3(0.27, 0, 0.02), Vector3(0.05, 0.30, 0.012), body],
		[Vector3(-0.27, 0, 0.11), Vector3(0.06, 0.26, 0.015), black],
		[Vector3(-0.26, 0, 0.075), Vector3(0.03, 0.02, 0.07), black],
	]
	for p in parts:
		var box := MeshInstance3D.new()
		var mesh := BoxMesh.new()
		mesh.size = Vector3(p[1].x, p[1].z, p[1].y)
		box.mesh = mesh
		box.material_override = p[2]
		box.position = Vector3(p[0].x, p[0].z, -p[0].y)
		car.add_child(box)
	for wx in [0.17, -0.17]:
		for wy in [0.13, -0.13]:
			var wheel := MeshInstance3D.new()
			var cyl := CylinderMesh.new()
			cyl.top_radius = 0.05
			cyl.bottom_radius = 0.05
			cyl.height = 0.06
			wheel.mesh = cyl
			wheel.material_override = black
			wheel.position = Vector3(wx, 0.05, -wy)
			wheel.rotation_degrees = Vector3(90, 0, 0)
			car.add_child(wheel)
	world.add_child(car)
	return car

func _pose(request, cam_height: float, pitch_deg: float):
	var cam: Array = request["cam"]
	camera.position = _to_godot(cam[0], cam[1], cam_height)
	camera.rotation = Vector3(deg_to_rad(-pitch_deg), cam[2] - PI / 2, 0)
	var wanted: Array = request["cars"]
	while cars.size() < wanted.size():
		var c: Array = wanted[cars.size()]
		cars.append(_car(Color(c[3] / 255.0, c[4] / 255.0, c[5] / 255.0)))
	for i in range(cars.size()):
		var node: Node3D = cars[i]
		node.visible = i < wanted.size()
		if node.visible:
			var c: Array = wanted[i]
			node.position = _to_godot(c[0], c[1], 0.0)
			node.rotation = Vector3(0, c[2], 0)

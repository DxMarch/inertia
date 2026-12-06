extends Node3D

# Race simulator car footprint (0.58 m long, 0.31 m wide) and axle offsets.
# Model coordinates are Godot local axes: +X forward, +Y up, Z across the car.
const HALF_LENGTH := 0.29
const HALF_WIDTH := 0.155
const FRONT_AXLE := 0.15875
const REAR_AXLE := -0.17145

var _paint := StandardMaterial3D.new()
var _trim := StandardMaterial3D.new()
var _carbon := _material(Color("#252932"), 0.62)
var _rubber := _material(Color("#19181a"), 0.95)
var _rim := _material(Color("#141518"), 0.36)

func _init() -> void:
	_paint.roughness = 0.38
	_trim.roughness = 0.45

	# Sculpted floor, body and engine cover; sections run from tail to nose.
	_loft([Vector4(-0.252, 0.086, 0.020, 0.014), Vector4(-0.11, 0.096, 0.031, 0.014),
		Vector4(0.045, 0.093, 0.031, 0.014), Vector4(0.122, 0.038, 0.035, 0.019)], 0, _carbon)
	_loft([Vector4(-0.239, 0.019, 0.050, 0.024), Vector4(-0.12, 0.038, 0.072, 0.024),
		Vector4(0.025, 0.044, 0.073, 0.024), Vector4(0.102, 0.032, 0.064, 0.030),
		Vector4(0.185, 0.020, 0.053, 0.029), Vector4(0.263, 0.013, 0.035, 0.020)], 0, _paint)
	_loft([Vector4(-0.218, 0.015, 0.046, 0.030), Vector4(-0.112, 0.029, 0.080, 0.037),
		Vector4(-0.062, 0.027, 0.100, 0.052), Vector4(-0.035, 0.021, 0.091, 0.059)], 0, _paint)
	_oval(Vector3(0.005, 0.072, 0), Vector3(0.088, 0.023, 0.062), _carbon)
	_oval(Vector3(-0.017, 0.088, 0), Vector3(0.025, 0.024, 0.024), _trim)
	_strut(Vector3(0.049, 0.061, 0), Vector3(0.034, 0.093, 0), 0.003, _carbon)
	for side in [-1, 1]:
		_loft([Vector4(-0.165, 0.014, 0.045, 0.023), Vector4(-0.098, 0.025, 0.061, 0.023),
			Vector4(0.007, 0.028, 0.064, 0.025), Vector4(0.052, 0.022, 0.054, 0.034)],
			side * 0.064, _paint)
		_loft([Vector4(-0.120, 0.001, 0.039, 0.035), Vector4(-0.092, 0.003, 0.042, 0.036),
			Vector4(-0.041, 0.003, 0.041, 0.037)], side * 0.087, _trim)
		_oval(Vector3(0.052, 0.046, side * 0.064), Vector3(0.008, 0.019, 0.034), _carbon)
		_strut(Vector3(0.034, 0.093, 0), Vector3(0.012, 0.094, side * 0.030), 0.003, _carbon)
		_strut(Vector3(0.012, 0.094, side * 0.030), Vector3(-0.038, 0.084, side * 0.028), 0.003, _carbon)
		_wheel(FRONT_AXLE, side, 0.041, 0.043)
		_wheel(REAR_AXLE, side, 0.046, 0.054)

		_box(Vector3(0.265, 0.029, side * 0.139), Vector3(0.046, 0.027, 0.009), _paint)
		_loft([Vector4(-0.287, 0.004, 0.085, 0.064), Vector4(-0.271, 0.006, 0.099, 0.053),
			Vector4(-0.246, 0.005, 0.100, 0.053), Vector4(-0.232, 0.004, 0.092, 0.064)],
			side * 0.106, _paint)
		_box(Vector3(-0.253, 0.055, side * 0.028), Vector3(0.013, 0.065, 0.009), _carbon)

	_box(Vector3(HALF_LENGTH - 0.027, 0.020, 0), Vector3(0.054, 0.008, 0.288), _carbon)
	_box(Vector3(0.251, 0.033, 0), Vector3(0.020, 0.006, 0.269), _paint)
	_box(Vector3(0.252, 0.037, 0), Vector3(0.010, 0.002, 0.260), _trim)
	_box(Vector3(-HALF_LENGTH + 0.022, 0.089, 0), Vector3(0.044, 0.008, 0.215), _carbon)
	_box(Vector3(-0.269, 0.095, 0), Vector3(0.032, 0.006, 0.212), _carbon)
	_box(Vector3(-0.268, 0.099, 0), Vector3(0.016, 0.002, 0.205), _trim)
	_box(Vector3(-0.246, 0.030, 0), Vector3(0.012, 0.013, 0.024), _material(Color("#db2527"), 0.45))

func set_livery(colour: Color, trim: Color) -> void:
	if _paint.albedo_color == colour and _trim.albedo_color == trim:
		return
	_paint.albedo_color = colour
	_trim.albedo_color = trim

func _wheel(axle: float, side: float, radius: float, width: float) -> void:
	var offset := side * (HALF_WIDTH - width / 2)
	var hub := Vector3(axle, radius, offset)
	_strut(hub, Vector3(axle + 0.032, 0.037, side * 0.024), 0.004, _carbon)
	_strut(hub, Vector3(axle - 0.032, 0.033, side * 0.024), 0.004, _carbon)
	var tyre := CylinderMesh.new()
	tyre.top_radius = radius
	tyre.bottom_radius = radius
	tyre.height = width - 0.004
	tyre.radial_segments = 24
	var node := _part(tyre, hub, _rubber)
	node.rotation.x = PI / 2
	var rim := tyre.duplicate() as CylinderMesh
	rim.top_radius = radius * 0.585
	rim.bottom_radius = rim.top_radius
	rim.height = 0.004
	var face := Vector3(axle, radius, side * (HALF_WIDTH - 0.002))
	_part(rim, face, _rim).rotation.x = PI / 2
	var hub_cap := rim.duplicate() as CylinderMesh
	hub_cap.top_radius = radius * 0.16
	hub_cap.bottom_radius = hub_cap.top_radius
	hub_cap.height = 0.002
	_part(hub_cap, Vector3(axle, radius, side * (HALF_WIDTH - 0.001)), _trim).rotation.x = PI / 2
	var rim_stripe := TorusMesh.new()
	rim_stripe.inner_radius = radius * 0.80
	rim_stripe.outer_radius = radius * 0.86
	rim_stripe.rings = 24
	rim_stripe.ring_segments = 8
	var stripe := _part(rim_stripe, face + Vector3(0, 0, side * 0.001), _trim)
	stripe.rotation.x = PI / 2
	stripe.scale.y = 0.5

func _loft(sections: Array[Vector4], offset: float, material: Material) -> void:
	var rings: Array[PackedVector3Array] = []
	for section in sections:
		var x := section.x
		var width := section.y
		var top := section.z
		var bottom := section.w
		var shoulder := lerpf(bottom, top, 0.55)
		rings.append(PackedVector3Array([
			Vector3(x, bottom, offset - width * 0.72), Vector3(x, bottom, offset + width * 0.72),
			Vector3(x, shoulder, offset + width), Vector3(x, top, offset + width * 0.62),
			Vector3(x, top, offset - width * 0.62), Vector3(x, shoulder, offset - width),
		]))
	var surface := SurfaceTool.new()
	surface.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in range(rings.size() - 1):
		for j in range(6):
			var k := (j + 1) % 6
			surface.add_triangle_fan(PackedVector3Array([rings[i][j], rings[i][k], rings[i + 1][k], rings[i + 1][j]]))
	var tail := rings[0].duplicate()
	tail.reverse()
	surface.add_triangle_fan(tail)
	surface.add_triangle_fan(rings[-1])
	surface.generate_normals()
	_part(surface.commit(), Vector3.ZERO, material)

func _strut(a: Vector3, b: Vector3, radius: float, material: Material) -> void:
	var mesh := CylinderMesh.new()
	mesh.top_radius = radius
	mesh.bottom_radius = radius
	mesh.height = a.distance_to(b)
	mesh.radial_segments = 8
	var node := _part(mesh, (a + b) / 2, material)
	node.quaternion = Quaternion(Vector3.UP, (b - a).normalized())

func _oval(centre: Vector3, size: Vector3, material: Material) -> void:
	var mesh := SphereMesh.new()
	mesh.radius = 0.5
	mesh.height = 1.0
	mesh.radial_segments = 16
	mesh.rings = 8
	_part(mesh, centre, material).scale = size

func _box(centre: Vector3, size: Vector3, material: Material) -> void:
	var mesh := BoxMesh.new()
	mesh.size = size
	_part(mesh, centre, material)

func _part(mesh: Mesh, centre: Vector3, material: Material) -> MeshInstance3D:
	var node := MeshInstance3D.new()
	node.mesh = mesh
	node.material_override = material
	node.position = centre
	add_child(node)
	return node

func _material(colour: Color, roughness: float) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = colour
	material.roughness = roughness
	return material

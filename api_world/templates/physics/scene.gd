extends Node3D
## Replay solver snapshots; all integration happens in simulate.py.
var saved: Dictionary = {}
var camera: Camera3D
var labels: Dictionary = {}

func build(_action: Dictionary) -> void:
	var palette: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://palette.json"))
	for key in palette:
		labels[palette[key]["label"]] = int(key)
	camera = Camera3D.new()
	camera.name = "Camera"
	camera.current = true
	camera.near = 0.0001
	camera.far = 1000.0
	camera.fov = 45.0
	add_child(camera)
	var environment := WorldEnvironment.new()
	environment.name = "Environment"
	environment.environment = Environment.new()
	environment.environment.background_mode = Environment.BG_COLOR
	environment.environment.background_color = Color(0.035, 0.045, 0.06)
	environment.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.environment.ambient_light_color = Color.WHITE
	environment.environment.ambient_light_energy = 0.3
	add_child(environment)
	var light := DirectionalLight3D.new()
	light.name = "KeyLight"
	light.rotation_degrees = Vector3(-45, -30, 0)
	add_child(light)

func step(_delta: float) -> void:
	push_error("External solver scenes must be replayed from their trajectory.")
	get_tree().quit(1)

func vector(values: Array) -> Vector3:
	return Vector3(values[0], values[1], values[2])

func restore_state(state: Dictionary) -> void:
	saved = state.duplicate(true)
	if not state.has("snapshot"):
		return
	var data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(state["snapshot"]))
	var wanted: Array = []
	for item in data["objects"]:
		var identity: String = item["id"]
		wanted.append(identity)
		var body := get_node_or_null(NodePath(identity)) as CollisionObject3D
		if body == null:
			body = Area3D.new() if item.get("field", false) else StaticBody3D.new()
			body.name = identity
			body.set_meta("instance_id", identity)
			add_child(body)
			var mesh_node := MeshInstance3D.new()
			mesh_node.name = "Mesh"
			body.add_child(mesh_node)
			var collision := CollisionShape3D.new()
			collision.name = "Collision"
			body.add_child(collision)
		body.set_meta("entity_label", item["label"])
		body.set_meta("entity_kind", "dynamic" if item.get("dynamic", false) else "static")
		body.set_meta("appearance", item.get("appearance", ""))
		body.set_meta("appearance_version", item.get("appearance_version", "0"))
		body.position = vector(item.get("position", [0, 0, 0]))
		body.quaternion = Quaternion.IDENTITY
		if item.has("quaternion"):
			var q: Array = item["quaternion"]
			body.quaternion = Quaternion(q[0], q[1], q[2], q[3])
		var mesh_node := body.get_node("Mesh") as MeshInstance3D
		mesh_node.set_meta("semantic_id", labels[item["label"]])
		var collision := body.get_node("Collision") as CollisionShape3D
		collision.position = Vector3.ZERO
		collision.shape = null
		if item["shape"] == "box":
			var mesh := BoxMesh.new()
			mesh.size = vector(item["size"])
			mesh_node.mesh = mesh
			var shape := BoxShape3D.new()
			shape.size = mesh.size
			collision.shape = shape
		else:
			var file := FileAccess.open(item["vertices"], FileAccess.READ)
			var values := file.get_buffer(file.get_length()).to_float32_array()
			mesh_node.mesh = null
			if not values.is_empty():
				var surface := SurfaceTool.new()
				surface.begin(Mesh.PRIMITIVE_TRIANGLES)
				for i in range(0, values.size(), 3):
					surface.add_vertex(Vector3(values[i], values[i + 1], values[i + 2]))
				surface.generate_normals()
				mesh_node.mesh = surface.commit()
			if item.get("field", false):
				var shape := BoxShape3D.new()
				shape.size = vector(item.get("size", [1, 1, 1]))
				collision.position = shape.size * 0.5
				collision.shape = shape
				# Gas/liquid envelopes have no rigid collision response.
				body.collision_layer = 0
				body.collision_mask = 0
			elif mesh_node.mesh != null:
				var shape := ConcavePolygonShape3D.new()
				shape.set_faces(mesh_node.mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX])
				collision.shape = shape
		body.visible = mesh_node.mesh != null
	for child in get_children():
		if child is CollisionObject3D and child.name not in wanted:
			child.free()
	camera.position = vector(data["camera"]["position"])
	camera.look_at(vector(data["camera"]["target"]))

func export_state() -> Dictionary:
	return saved.duplicate(true)

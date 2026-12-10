extends Node3D
## The coding agent builds semantic geometry from the normalized original, guided by depth.
## Third-person people, including NPCs in first-person shots, use only a sphere head and box torso.
## Only the viewpoint character's visible first-person limbs use limbs.gd and capped reach.
## Move the body toward unreachable targets; override proportions only on explicit user request.
var npc: CharacterBody3D
var heading := Vector3(0.0, 0.0, -1.0)
var elapsed := 0.0
var action: Dictionary = {}
var semantic_ids: Dictionary = {}

func mesh_part(parent: Node3D, label: String, mesh: Mesh, position_: Vector3, semantic_id: int) -> void:
	var part := MeshInstance3D.new()
	part.name = label
	part.mesh = mesh
	part.position = position_
	part.set_meta("semantic_id", semantic_id)
	parent.add_child(part)

func box(label: String, position_: Vector3, size_: Vector3, semantic_id: int, entity_label: String) -> void:
	var body := StaticBody3D.new()
	body.name = label
	body.set_meta("instance_id", label)
	body.set_meta("entity_label", entity_label)
	body.set_meta("entity_kind", "static")
	body.position = position_
	add_child(body)
	var shape := BoxShape3D.new()
	shape.size = size_
	var collision := CollisionShape3D.new()
	collision.shape = shape
	body.add_child(collision)
	var mesh := BoxMesh.new()
	mesh.size = size_
	mesh_part(body, "Mesh", mesh, Vector3.ZERO, semantic_id)

func build(command: Dictionary) -> void:
	action = command
	var palette: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://palette.json"))
	for id in palette:
		semantic_ids[palette[id]["label"]] = int(id)
	box("Ground", Vector3(0, -0.2, 0), Vector3(14, 0.4, 14), semantic_ids["floor"], "floor")
	box("Obstacle", Vector3(0, 0.6, -1), Vector3(1.6, 1.2, 1.6), semantic_ids["box"], "box")
	npc = CharacterBody3D.new()
	npc.name = "NPC01"
	npc.set_meta("instance_id", "NPC01")
	npc.set_meta("entity_label", "person")
	npc.set_meta("entity_kind", "dynamic")
	npc.position = Vector3(0, 0.9, 2)
	add_child(npc)
	var collision := CollisionShape3D.new()
	var capsule := CapsuleShape3D.new()
	capsule.radius = 0.3
	capsule.height = 1.8
	collision.shape = capsule
	npc.add_child(collision)
	var body := BoxMesh.new()
	body.size = Vector3(0.5, 1.0, 0.35)
	mesh_part(npc, "Body", body, Vector3(0, -0.15, 0), semantic_ids["person"])
	var head := SphereMesh.new()
	head.radius = 0.24
	head.height = 0.48
	mesh_part(npc, "Head", head, Vector3(0, 0.65, 0), semantic_ids["person"])
	var camera := Camera3D.new()
	camera.name = "Camera"
	add_child(camera)
	camera.position = Vector3(6, 4, 7)
	camera.look_at(Vector3(0, 0.7, 0))
	camera.fov = 55
	camera.current = true
	var light := DirectionalLight3D.new()
	light.name = "Sun"
	light.rotation_degrees = Vector3(-50, -30, 0)
	light.shadow_enabled = true
	add_child(light)
	var world := WorldEnvironment.new()
	world.name = "Environment"
	world.environment = Environment.new()
	world.environment.background_mode = Environment.BG_COLOR
	world.environment.background_color = Color(0.45, 0.65, 0.85)
	world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	world.environment.ambient_light_color = Color.WHITE
	world.environment.ambient_light_energy = 0.5
	add_child(world)

func step(delta: float) -> void:
	elapsed += delta
	# Deliberate start/stop holds; explicit motion plans can replace this default wander.
	if fmod(elapsed, 5.0) < 0.5 or fmod(elapsed, 5.0) > 4.5:
		return
	var speed: float = action.get("npc_speed", 0.45)
	var collision := npc.move_and_collide(heading * speed * delta)
	if collision != null:
		heading = heading.rotated(Vector3.UP, PI * 0.5)

func export_state() -> Dictionary:
	return {"elapsed": elapsed, "heading": [heading.x, heading.y, heading.z]}

func restore_state(state: Dictionary) -> void:
	elapsed = state.get("elapsed", 0.0)
	var vector: Array = state.get("heading", [0, 0, -1])
	heading = Vector3(vector[0], vector[1], vector[2])

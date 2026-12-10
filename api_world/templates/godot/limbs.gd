extends RefCounted
## Default human proportions, in scene units. Choose height once per person.
## Keep mesh/collision segment dimensions fixed while rotating joints.

static func dimensions(height: float = 1.75) -> Dictionary:
	return {"upper_arm": 0.19 * height, "forearm": 0.15 * height, "hand": 0.10 * height,
		"thigh": 0.25 * height, "shin": 0.25 * height, "foot_height": 0.05 * height,
		"arm_max": 0.44 * height, "leg_max": 0.55 * height}

static func solve(root: Vector3, target: Vector3, bend_direction: Vector3,
		upper_length: float, lower_length: float) -> Dictionary:
	assert(upper_length > 0.0 and lower_length > 0.0)
	var offset := target - root
	var direction := offset.normalized() if offset.length() > 0.000001 else Vector3.FORWARD
	var minimum := maxf(absf(upper_length - lower_length), 0.000001)
	var distance := clampf(offset.length(), minimum, upper_length + lower_length)
	var end := root + direction * distance
	var bend := bend_direction - direction * bend_direction.dot(direction)
	if bend.length_squared() < 0.000001:
		var axis := Vector3.UP if absf(direction.dot(Vector3.UP)) < 0.9 else Vector3.RIGHT
		bend = axis - direction * axis.dot(direction)
	bend = bend.normalized()
	var along := (upper_length * upper_length - lower_length * lower_length + distance * distance) / (2.0 * distance)
	var perpendicular := sqrt(maxf(upper_length * upper_length - along * along, 0.0))
	return {"joint": root + direction * along + bend * perpendicular, "end": end,
		"reachable": offset.length() >= minimum and offset.length() <= upper_length + lower_length}


extends Node3D

@export var target_path: NodePath

@export var follow_speed: float = 5.0
@export var horizontal_offset: float = 2.2
@export var camera_height: float = 4.5
@export var camera_depth: float = -26.0

var target: Node3D


func _ready() -> void:

	target = get_node_or_null(target_path) as Node3D

	if target == null:

		push_warning("CameraRig 没有找到 Player。")
		return

	$Camera3D.current = true

	global_position = Vector3(
		target.global_position.x + horizontal_offset,
		camera_height,
		camera_depth
	)


func _process(delta: float) -> void:

	if target == null:
		return

	var target_x := target.global_position.x + horizontal_offset

	var weight := 1.0 - exp(-follow_speed * delta)

	global_position.x = lerp(
		global_position.x,
		target_x,
		weight
	)

	# 摄像机高度和纵深固定，只跟随 X 轴
	global_position.y = camera_height
	global_position.z = camera_depth

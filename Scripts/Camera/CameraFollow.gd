
extends Node3D

@export var target_path: NodePath

@export var follow_speed: float = 5.0
@export var horizontal_offset: float = 2.2
@export var camera_height: float = 4.5
@export var camera_depth: float = -26.0

# =========================================================
# 方向键漫游（场景查看）
# =========================================================

@export_group("方向键漫游")

# 漫游移动速度，单位：世界单位 / 秒
@export var roam_speed: float = 10.0

# 按下此 Action 退出漫游，回到跟随 Player 的状态（project.godot 中的 cam_reset）
@export var reset_roam_action: StringName = &"cam_reset"

var target: Node3D

# 是否处于漫游模式
var is_roaming: bool = false


func _ready() -> void:

	target = get_node_or_null(target_path) as Node3D

	if target == null:

		push_warning("CameraRig 没有找到 Player。")
		return

	$Camera3D.current = true

	_reset_roam()


func _reset_roam() -> void:
	is_roaming = false
	global_position = Vector3(
		target.global_position.x + horizontal_offset,
		camera_height,
		camera_depth
	)


func _process(delta: float) -> void:

	if target == null:
		return

	# R 键：退出漫游，重新贴合跟随位置
	if Input.is_action_just_pressed(reset_roam_action):
		_reset_roam()
		return

	# 方向键输入：x = 左/右，y = 下/上
	var roam_input := Input.get_vector(
		"cam_left", "cam_right",
		"cam_down", "cam_up"
	)

	if roam_input.length_squared() > 0.0001:
		is_roaming = true

	# 漫游模式：沿世界 XY 平面移动，Z 保持固定
	# 本场景相机朝向使「屏幕右 = 世界 -X」（见 Player.gd 人物朝向注释），
	# 所以 X 取反才符合按右往右走的直觉；Y 无需取反（屏幕上 = 世界 +Y）
	if is_roaming:
		var step := roam_input * roam_speed * delta
		global_position.x -= step.x
		global_position.y += step.y
		global_position.z = camera_depth
		return

	# 正常模式：只跟随 X 轴，Y/Z 固定
	var target_x := target.global_position.x + horizontal_offset

	var weight := 1.0 - exp(-follow_speed * delta)

	global_position.x = lerp(
		global_position.x,
		target_x,
		weight
	)

	global_position.y = camera_height
	global_position.z = camera_depth

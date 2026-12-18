
extends CharacterBody3D
class_name InsideBoyPlayer

# =========================================================
# 01. 移动参数
# =========================================================

@export_group("移动参数")

@export var move_speed: float = 4.2
@export var sprint_speed: float = 5.8
@export var acceleration: float = 20.0
@export var jump_velocity: float = 5.3
@export var gravity: float = 18.0

# 固定横版游戏的 Z 深度
@export var lock_depth: bool = true

# =========================================================
# 02. 人物朝向
# =========================================================

@export_group("人物朝向")

# 假设 GLB 的默认前方向是局部 -Z
@export var face_right_yaw_degrees: float = -90.0
@export var face_left_yaw_degrees: float = 90.0

# =========================================================
# 03. 动画配置
# =========================================================

@export_group("动画名称")

@export var animation_player_path: NodePath

@export var anim_idle: String = "Idle"
@export var anim_run: String = "Run"

@export var anim_jump_start: String = "JumpStart"
@export var anim_jump_loop: String = "JumpLoop"
@export var anim_fall: String = "Fall"
@export var anim_land: String = "Land"

@export var anim_run_jump_start: String = "RunJumpStart"
@export var anim_run_jump_loop: String = "RunJumpLoop"
@export var anim_run_land: String = "RunLand"

@export var anim_interact: String = "Interact"

@export var animation_blend: float = 0.12

# =========================================================
# 04. 节点引用
# =========================================================

@onready var visual_root: Node3D = $VisualRoot

var animation_player: AnimationPlayer

# =========================================================
# 05. 状态变量
# =========================================================

var fixed_depth: float = 0.0

var is_airborne: bool = false
var is_jump_starting: bool = false
var is_landing: bool = false

var jump_was_running: bool = false

var warned_missing_animations: Dictionary = {}

# =========================================================
# 13. 拉把手机关交互（解析式两骨 IK）
# =========================================================

@export_group("拉把手机关")

@export var skeleton_path: NodePath = ^"VisualRoot/InsideBoyModel/InsideBoy_Armature/Skeleton3D"
@export var grip_socket_path: NodePath
@export var lever_pivot_path: NodePath
@export var stand_point_path: NodePath

@export var grab_range: float = 2.5
@export var lever_open_angle_degrees: float = 12.0
@export var lever_speed: float = 0.8

var skeleton: Skeleton3D
var grip_socket: Node3D
var lever_pivot: Node3D
var stand_point: Node3D

var is_grabbing: bool = false
var lever_t: float = 0.0
var lever_base_rotation_z: float = 0.0

var bone_upper: int = -1
var bone_fore: int = -1
var bone_hand: int = -1
var rest_upper: Transform3D
var rest_fore: Transform3D
var rest_hand: Transform3D
var len_upper: float = 0.2033
var len_fore: float = 0.1973

# =========================================================
# 06. 初始化
# =========================================================

func _ready() -> void:

	fixed_depth = global_position.z

	# 优先使用手动指定的 AnimationPlayer 路径
	if not animation_player_path.is_empty():
		animation_player = get_node_or_null(
			animation_player_path
		) as AnimationPlayer

	# 如果没有指定路径，则自动搜索 GLB 内部的 AnimationPlayer
	if animation_player == null:
		animation_player = find_animation_player(visual_root)

	if animation_player == null:
		push_warning(
            "没有找到 AnimationPlayer，请检查 InsideBoy GLB 是否包含动画。"
		)
		return

	if not animation_player.animation_finished.is_connected(
		_on_animation_finished
	):
		animation_player.animation_finished.connect(
			_on_animation_finished
		)

	_resolve_lever_nodes()

	play_animation(anim_idle)


func _resolve_lever_nodes() -> void:
	skeleton = get_node_or_null(skeleton_path) as Skeleton3D
	grip_socket = get_node_or_null(grip_socket_path) as Node3D
	lever_pivot = get_node_or_null(lever_pivot_path) as Node3D
	stand_point = get_node_or_null(stand_point_path) as Node3D

	if lever_pivot != null:
		lever_base_rotation_z = lever_pivot.rotation.z

	if skeleton == null:
		return

	bone_upper = skeleton.find_bone("UpperArm.R")
	bone_fore = skeleton.find_bone("Forearm.R")
	bone_hand = skeleton.find_bone("Hand.R")

	if bone_upper < 0 or bone_fore < 0 or bone_hand < 0:
		push_warning("骨架缺少 UpperArm.R / Forearm.R / Hand.R，拉把手 IK 不可用。")
		return

	# 取无动画、无 override 的静止姿态作为 IK 基准
	skeleton.reset_bone_poses()
	skeleton.force_update_all_bone_transforms()
	rest_upper = skeleton.get_bone_global_pose(bone_upper)
	rest_fore = skeleton.get_bone_global_pose(bone_fore)
	rest_hand = skeleton.get_bone_global_pose(bone_hand)
	len_upper = rest_fore.origin.distance_to(rest_upper.origin)
	len_fore = rest_hand.origin.distance_to(rest_fore.origin)


# =========================================================
# 07. 递归查找 AnimationPlayer
# =========================================================

func find_animation_player(node: Node) -> AnimationPlayer:

	if node is AnimationPlayer:
		return node as AnimationPlayer

	for child in node.get_children():

		var result := find_animation_player(child)

		if result != null:
			return result

	return null


# =========================================================
# 08. 安全播放动画
# =========================================================

func play_animation(animation_name: String) -> bool:

	if animation_player == null:
		return false

	if animation_name.is_empty():
		return false

	var available_animations: PackedStringArray = \
		animation_player.get_animation_list()

	if not available_animations.has(animation_name):

		if not warned_missing_animations.has(animation_name):
			push_warning(
				"GLB 中不存在动画：" + animation_name
				+ "，请检查 AnimationPlayer 动画名称。"
			)
			warned_missing_animations[animation_name] = true

		return false

	# 如果当前已经播放相同动画，不要反复重新开始
	if animation_player.current_animation == animation_name \
	and animation_player.is_playing():
		return true

	animation_player.play(
		animation_name,
		animation_blend
	)

	return true


# =========================================================
# 09. 物理移动
# =========================================================

func _physics_process(delta: float) -> void:

	_update_grab(delta)

	if is_grabbing:
		# 抓住把手时位置锁定在站位，手臂由 IK 接管
		velocity.x = 0.0
		velocity.z = 0.0
		move_and_slide()
		apply_grab_ik()
		return

	# 获取左右方向
	var direction := Input.get_axis(
		"move_right",
		"move_left",
	)

	var floor_before := is_on_floor()

	# -----------------------------------------------------
	# 重力
	# -----------------------------------------------------

	if not floor_before:

		velocity.y -= gravity * delta

	elif velocity.y < 0.0:

		velocity.y = 0.0

	# -----------------------------------------------------
	# 跳跃
	# -----------------------------------------------------

	var jump_started := false

	if floor_before \
	and Input.is_action_just_pressed("jump") \
	and not is_landing:

		jump_was_running = abs(direction) > 0.1

		velocity.y = jump_velocity

		is_airborne = true
		is_jump_starting = true

		jump_started = true

		if jump_was_running:

			is_jump_starting = play_animation(
				anim_run_jump_start
			)

		else:

			is_jump_starting = play_animation(
				anim_jump_start
			)

	# -----------------------------------------------------
	# 水平速度
	# -----------------------------------------------------

	var current_speed := move_speed

	if Input.is_action_pressed("run"):
		current_speed = sprint_speed

	var target_speed := direction * current_speed

	velocity.x = move_toward(
		velocity.x,
		target_speed,
		acceleration * delta
	)

	# 横版游戏禁止前后移动
	velocity.z = 0.0

	# -----------------------------------------------------
	# 调整人物朝向
	# -----------------------------------------------------

	if abs(direction) > 0.1:

		if direction > 0.0:
			# A：向屏幕左边移动，人物朝世界 +X
			visual_root.rotation_degrees.y = 0.0

		else:
			# D：向屏幕右边移动，人物朝世界 -X
			visual_root.rotation_degrees.y = 180.0

	# -----------------------------------------------------
	# 执行物理移动
	# -----------------------------------------------------

	move_and_slide()

	# 锁定人物所在的 Z 平面
	if lock_depth:
		global_position.z = fixed_depth

	var floor_after := is_on_floor()

	# -----------------------------------------------------
	# 离开地面：正常下落
	# -----------------------------------------------------

	if floor_before and not floor_after and not jump_started:

		is_airborne = true
		is_jump_starting = false

		jump_was_running = abs(direction) > 0.1

		play_animation(anim_fall)

	# -----------------------------------------------------
	# 落地
	# -----------------------------------------------------

	elif is_airborne and floor_after:

		is_airborne = false
		is_jump_starting = false

		var land_animation := anim_land

		if jump_was_running:
			land_animation = anim_run_land

		is_landing = play_animation(land_animation)

		if not is_landing:
			update_ground_animation(direction)

	# -----------------------------------------------------
	# 空中状态
	# -----------------------------------------------------

	elif is_airborne and not floor_after \
	and not is_jump_starting:

		play_air_animation()

	# -----------------------------------------------------
	# 地面状态
	# -----------------------------------------------------

	elif floor_after and not is_landing:

		update_ground_animation(direction)


# =========================================================
# 14. 机关状态机（按住 Ctrl 靠近握住，A 开机关，松开 Ctrl 复位）
# =========================================================

func _update_grab(delta: float) -> void:
	var ctrl_pressed := Input.is_key_pressed(KEY_CTRL)

	if not is_grabbing:
		if ctrl_pressed and grip_socket != null and stand_point != null:
			grip_socket.force_update_transform()
			if global_position.distance_to(grip_socket.global_position) <= grab_range:
				_enter_grab()
		return

	if not ctrl_pressed:
		_exit_grab()
		return

	var opening := Input.is_action_pressed("move_left")
	var closing := Input.is_action_pressed("move_right")
	if opening:
		lever_t = clampf(lever_t + lever_speed * delta, 0.0, 1.0)
	elif closing:
		lever_t = clampf(lever_t - lever_speed * delta, 0.0, 1.0)
	else:
		# 松开后机关缓慢回弹
		lever_t = clampf(lever_t - lever_speed * delta * 0.5, 0.0, 1.0)

	_apply_lever_rotation()


func _apply_lever_rotation() -> void:
	if lever_pivot == null:
		return
	# 屏幕左侧为世界 +X，负 Z 旋转才让把手朝男孩摆来
	lever_pivot.rotation.z = lever_base_rotation_z - lever_t * deg_to_rad(lever_open_angle_degrees)


func _enter_grab() -> void:
	is_grabbing = true
	lever_t = 0.0
	if stand_point != null:
		global_position = stand_point.global_position
	fixed_depth = global_position.z
	play_animation(anim_interact)


func _exit_grab() -> void:
	is_grabbing = false
	lever_t = 0.0
	_apply_lever_rotation()
	clear_grab_ik()
	if stand_point != null:
		fixed_depth = stand_point.global_position.z
	play_animation(anim_idle)


# =========================================================
# 15. 解析式两骨 IK（余弦定理，直接写骨骼 global pose override）
# =========================================================

func apply_grab_ik() -> void:
	if skeleton == null or grip_socket == null:
		return
	if bone_upper < 0 or bone_fore < 0 or bone_hand < 0:
		return

	grip_socket.force_update_transform()
	skeleton.force_update_all_bone_transforms()

	var target_local: Vector3 = skeleton.global_transform.affine_inverse() * grip_socket.global_position
	var shoulder: Vector3 = rest_upper.origin
	var to_target: Vector3 = target_local - shoulder
	var dist: float = to_target.length()
	if dist < 0.001:
		return

	var axis: Vector3 = to_target / dist
	var d: float = clampf(dist, 0.001, len_upper + len_fore - 0.0001)
	var cos_alpha: float = clampf(
		(len_upper * len_upper + d * d - len_fore * len_fore) / (2.0 * len_upper * d),
		-1.0, 1.0
	)
	var alpha: float = acos(cos_alpha)

	# 极向用骨架局部 FORWARD，接近平行时切 DOWN，避免肘部翻转
	var pole: Vector3 = Vector3.FORWARD
	if absf(axis.dot(pole)) > 0.95:
		pole = Vector3.DOWN
	var pole_perp: Vector3 = pole - axis * pole.dot(axis)
	if pole_perp.length_squared() < 0.0001:
		pole_perp = Vector3.DOWN - axis * axis.dot(Vector3.DOWN)
	pole_perp = pole_perp.normalized()

	var elbow: Vector3 = shoulder \
		+ axis * (len_upper * cos(alpha)) \
		+ pole_perp * (len_upper * sin(alpha))

	var v1_target: Vector3 = elbow - shoulder
	var v2_target: Vector3 = target_local - elbow
	var v1_rest: Vector3 = rest_fore.origin - rest_upper.origin
	var v2_rest: Vector3 = rest_hand.origin - rest_fore.origin
	if v1_target.length_squared() < 0.0001 or v2_target.length_squared() < 0.0001:
		return

	var q1 := Quaternion(v1_rest.normalized(), v1_target.normalized())
	var q2 := Quaternion((q1 * v2_rest).normalized(), v2_target.normalized())
	var upper_pose := Transform3D(Basis(q1) * rest_upper.basis, shoulder)
	var fore_pose := Transform3D(Basis(q2) * (Basis(q1) * rest_fore.basis), elbow)

	skeleton.set_bone_global_pose_override(bone_upper, upper_pose, 1.0, true)
	skeleton.set_bone_global_pose_override(bone_fore, fore_pose, 1.0, true)


func clear_grab_ik() -> void:
	if skeleton == null:
		return
	for bone in [bone_upper, bone_fore]:
		if bone >= 0:
			skeleton.set_bone_global_pose_override(bone, Transform3D.IDENTITY, 0.0, false)


# =========================================================
# 16. 自检用调试入口（无头诊断脚本调用）
# =========================================================

func debug_set_grab(value: bool) -> void:
	if value:
		_enter_grab()
	else:
		_exit_grab()


func debug_set_lever_t(value: float) -> void:
	lever_t = clampf(value, 0.0, 1.0)
	_apply_lever_rotation()


# =========================================================
# 10. 空中动画
# =========================================================

func play_air_animation() -> void:

	if velocity.y < -0.15:

		play_animation(anim_fall)

	else:

		if jump_was_running:

			play_animation(anim_run_jump_loop)

		else:

			play_animation(anim_jump_loop)


# =========================================================
# 11. 地面动画
# =========================================================

func update_ground_animation(direction: float) -> void:

	if abs(direction) > 0.1 or abs(velocity.x) > 0.15:

		play_animation(anim_run)

	else:

		play_animation(anim_idle)


# =========================================================
# 12. 动画播放结束
# =========================================================

func _on_animation_finished(animation_name: StringName) -> void:

	var finished_name := String(animation_name)

	# 起跳动画结束
	if finished_name == anim_jump_start \
	or finished_name == anim_run_jump_start:

		is_jump_starting = false

		if is_airborne and not is_on_floor():
			play_air_animation()

	# 落地动画结束
	elif finished_name == anim_land \
	or finished_name == anim_run_land:

		is_landing = false

		if is_on_floor():

			var direction := Input.get_axis(
				"move_right",
			    "move_left"
			)

			update_ground_animation(direction)

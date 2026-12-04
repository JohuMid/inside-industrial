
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

	play_animation(anim_idle)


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

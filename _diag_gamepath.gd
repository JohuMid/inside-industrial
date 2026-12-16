extends SceneTree

func _init() -> void:
	call_deferred("_run")

func key(code: Key, pressed: bool) -> void:
	var e := InputEventKey.new()
	e.keycode = code
	e.pressed = pressed
	Input.parse_input_event(e)

func _run() -> void:
	var packed: PackedScene = load("res://Scenes/Environment/IndustrialHall.tscn") as PackedScene
	var scene: Node = packed.instantiate()
	root.add_child(scene)
	await process_frame
	var player: Node = scene.get_node("Gameplay/Player")
	var grip: Node3D = player.get_node_or_null(player.grip_socket_path) as Node3D
	var sk: Skeleton3D = player.get_node_or_null(player.skeleton_path) as Skeleton3D
	var wr := sk.find_bone("Hand.R")

	print("BEFORE is_grabbing=", player.is_grabbing, " skeleton=", player.skeleton)
	key(KEY_CTRL, true)
	await process_frame
	# 走真实 _physics_process 路径
	player._physics_process(0.016)
	await process_frame
	player._physics_process(0.016)
	print("AFTER CTRL is_grabbing=", player.is_grabbing, " anim=", player.animation_player.current_animation)

	Input.action_press("move_left")
	player._physics_process(0.016)
	await process_frame
	player._physics_process(0.016)
	var hand: Vector3 = sk.global_transform * sk.get_bone_global_pose(wr).origin
	var ov: Transform3D = sk.get_bone_global_pose_override(sk.find_bone("Forearm.R"))
	print("AFTER A lever_t=", player.lever_t, " lever_rot=", player.lever_pivot.rotation.z)
	print("hand=", hand.snapped(Vector3.ONE*0.001), " grip=", grip.global_position.snapped(Vector3.ONE*0.001), " err=", hand.distance_to(grip.global_position))
	print("fore_override.origin=", ov.origin.snapped(Vector3.ONE*0.001))
	quit()

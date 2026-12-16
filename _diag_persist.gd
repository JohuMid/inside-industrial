extends SceneTree

func _init() -> void:
	call_deferred("_run")

func _run() -> void:
	var packed: PackedScene = load("res://Scenes/Environment/IndustrialHall.tscn") as PackedScene
	var scene: Node = packed.instantiate()
	root.add_child(scene)
	await process_frame
	var player: Node = scene.get_node("Gameplay/Player")
	var grip: Node3D = player.get_node_or_null(player.grip_socket_path) as Node3D
	var sk: Skeleton3D = player.get_node_or_null(player.skeleton_path) as Skeleton3D

	player.debug_set_grab(true)
	await process_frame
	await process_frame
	sk.force_update_all_bone_transforms()
	player.debug_set_lever_t(0.5)
	player.apply_grab_ik()
	grip.force_update_transform()

	var wr := sk.find_bone("Hand.R")
	var fa := sk.find_bone("Forearm.R")
	var ov_hand: Transform3D = sk.get_bone_global_pose_override(wr)
	var ov_fore: Transform3D = sk.get_bone_global_pose_override(fa)
	var hand0: Vector3 = sk.global_transform * sk.get_bone_global_pose(wr).origin
	print("IMMEDIATE hand=", hand0.snapped(Vector3.ONE*0.001), " err=", hand0.distance_to(grip.global_position))
	print("IMMEDIATE override fore.origin=", ov_fore.origin.snapped(Vector3.ONE*0.001), " hand.origin=", ov_hand.origin.snapped(Vector3.ONE*0.001))

	for i in range(5):
		await process_frame
		var hand: Vector3 = sk.global_transform * sk.get_bone_global_pose(wr).origin
		var ovf: Transform3D = sk.get_bone_global_pose_override(fa)
		print("frame+", i+1, " hand=", hand.snapped(Vector3.ONE*0.001), " err=", hand.distance_to(grip.global_position), " fore_override.origin=", ovf.origin.snapped(Vector3.ONE*0.001))
	quit()

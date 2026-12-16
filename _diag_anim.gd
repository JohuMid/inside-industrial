extends SceneTree
func _init() -> void:
	call_deferred("_run")
func _run() -> void:
	var packed: PackedScene = load("res://Scenes/Environment/IndustrialHall.tscn") as PackedScene
	var scene: Node = packed.instantiate(); root.add_child(scene); await process_frame
	var p: Node = scene.get_node("Gameplay/Player")
	var ap: AnimationPlayer = p.animation_player
	for name in ["Interact", "Pull", "Idle"]:
		if not ap.has_animation(name): continue
		var a: Animation = ap.get_animation(name)
		var arm_tracks := []
		for i in range(a.get_track_count()):
			var path := String(a.track_get_path(i))
			if "Arm" in path or "Hand" in path or "Skeleton" in path:
				arm_tracks.append(path.split(":")[-1])
		print("ANIM ", name, " len=", a.length, " arm_tracks=", arm_tracks)
	print("ap.process_callback=", ap.process_callback)
	quit()

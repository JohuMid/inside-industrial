extends SceneTree

func _init() -> void:
	call_deferred("_run")

func _run() -> void:
	print("KEY_CTRL=", KEY_CTRL)
	var e := InputEventKey.new()
	e.keycode = KEY_CTRL
	e.pressed = true
	Input.parse_input_event(e)
	print("immediately after parse: is_key_pressed(KEY_CTRL)=", Input.is_key_pressed(KEY_CTRL))
	await process_frame
	print("after 1 frame: is_key_pressed(KEY_CTRL)=", Input.is_key_pressed(KEY_CTRL))
	quit()

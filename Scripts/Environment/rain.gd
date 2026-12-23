extends GPUParticles3D

@export var area := Vector2(60, 80)  # 宽、纵深
@export var height := 32.0           # 离地高度：需高于屋顶与建筑最高点，雨才会从上方落下
@export var count := 5000           # 长雨丝单根覆盖面积大，数量不宜过多
@export var ground_y := 0.0          # 地面高度
@export var camera_clearance := 16.0 # 相机上方至少留出的雨层高度
@export var near_offset := 10.0      # 发射区离相机最近距离，避免镜头前出现粗亮雨丝

func _ready() -> void:
	var p := ParticleProcessMaterial.new()
	p.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
	p.emission_box_extents = Vector3(area.x / 2, 0.5, area.y / 2)
	p.direction = Vector3.DOWN
	p.spread = 0.05
	p.initial_velocity_min = 18.0
	p.initial_velocity_max = 22.0
	p.gravity = Vector3.ZERO
	p.collision_mode = ParticleProcessMaterial.COLLISION_HIDE_ON_CONTACT

	# 柔和细雨丝：两端渐隐的 alpha 贴图 + 低不透明度，融入雾气
	var mat := StandardMaterial3D.new()
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.billboard_mode = BaseMaterial3D.BILLBOARD_FIXED_Y
	mat.albedo_color = Color(0.475, 0.561, 0.612, 0.043)
	mat.albedo_texture = _make_streak_texture()

	var quad := QuadMesh.new()
	quad.size = Vector2(0.005, 3.0)  # 慢门质感：极细极长的雨丝
	quad.material = mat

	process_material = p
	draw_pass_1 = quad
	amount = count
	lifetime = height / p.initial_velocity_min
	preprocess = lifetime            # 开场时雨已经在下
	local_coords = false
	collision_base_size = 0.05
	# 可见 AABB 覆盖整段下落距离，并与高度场碰撞体的 AABB 重叠
	visibility_aabb = AABB(
		Vector3(-area.x / 2 - 2, -(height * 1.5 + 2), -area.y / 2 - 2),
		Vector3(area.x + 4, height * 1.5 + 4, area.y + 4))

func _make_streak_texture() -> ImageTexture:
	var img := Image.create(4, 32, false, Image.FORMAT_RGBA8)
	for y in range(32):
		var t := float(y) / 31.0
		var a := _ramp(t / 0.12) * _ramp((1.0 - t) / 0.12)
		for x in range(4):
			img.set_pixel(x, y, Color(1.0, 1.0, 1.0, a))
	return ImageTexture.create_from_image(img)

func _ramp(t: float) -> float:
	var v := clampf(t, 0.0, 1.0)
	return v * v * (3.0 - 2.0 * v)

func _process(_delta: float) -> void:
	var cam := get_viewport().get_camera_3d()
	if cam == null:
		return
	var forward := -cam.global_basis.z
	forward.y = 0.0
	forward = forward.normalized()
	# 发射区从相机前方 near_offset 处向画面深处铺开，不覆盖镜头与厂房之间
	var pos := cam.global_position + forward * (area.y / 2.0 + near_offset)
	# 发射面始终高于屋顶和相机，避免向上漫游后相机越过雨层
	pos.y = max(ground_y + height, cam.global_position.y + camera_clearance)
	global_position = pos

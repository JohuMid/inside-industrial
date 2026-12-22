@tool
extends Node3D

@export var fog_color := Color("697e8aff")
@export var fog_begin := 22.0
@export var fog_end := 50.0
@export var fog_amount := 0.2
# 物理光照单位下以流明(lm)为准，light_energy 会被忽略；这里 exported 值即流明
@export var lamp_energy := 2500.0
@export var window_light := 1200.0

func _ready() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = fog_color
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("798F9C")
	env.ambient_light_energy = 0.35
	env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	env.fog_enabled = true
	env.fog_mode = Environment.FOG_MODE_DEPTH
	env.fog_light_color = fog_color
	env.fog_depth_begin = fog_begin
	env.fog_depth_end = fog_end
	env.fog_density = fog_amount
	env.glow_enabled = true
	env.glow_intensity = 0.3
	env.volumetric_fog_enabled = true
	env.volumetric_fog_density = 0.004
	env.volumetric_fog_length = 80.0
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	for l: Light3D in find_children("*", "Light3D", true, false):
		var n := String(l.name)
		l.shadow_enabled = true
		l.light_volumetric_fog_energy = 0.0
		if l is SpotLight3D:
			l.spot_range = 45.0
			l.spot_attenuation = 2.0
		if n.begins_with("Area_Window"):
			l.light_energy = window_light
			l.light_intensity_lumens = window_light
		elif n.begins_with("Area_Lamp"):
			l.light_energy = lamp_energy
			l.light_intensity_lumens = lamp_energy
			l.light_volumetric_fog_energy = 1.0
		else:
			l.light_energy = 3.0
			l.light_intensity_lumens = 300.0

	for g: MeshInstance3D in find_children("Window_Glass*", "MeshInstance3D", true, false):
		var glass := StandardMaterial3D.new()
		glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		glass.albedo_color = Color(0.55, 0.65, 0.7, 0.15)
		glass.roughness = 0.16
		glass.cull_mode = BaseMaterial3D.CULL_DISABLED
		g.material_override = glass
		g.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	# 已移除"窗外天空"纯色面片：它是不透明单面 QuadMesh，紧贴玻璃外侧，
	# 导致从厂房内看玻璃像不透明，而从背看被背面剔除又显得透明。
	# 移除后玻璃两面一致透明，直接看到窗外真实场景。

	# 吊灯周围的暖色光晕
	var o := OmniLight3D.new()
	o.position = Vector3(-2.0, 7.4, -8.9)
	o.light_color = Color("ffd4a0")
	o.light_energy = 1.5
	o.omni_range = 9.0
	o.light_volumetric_fog_energy = 2.0
	add_child(o)

	# 底部压黑
	#var sh := Shader.new()
	#sh.code = "shader_type canvas_item;\nvoid fragment(){ COLOR = vec4(0.0, 0.0, 0.0, smoothstep(0.76, 1.0, UV.y) * 0.85); }"
	#var mat := ShaderMaterial.new()
	#mat.shader = sh
	#var r := ColorRect.new()
	#r.material = mat
	#r.mouse_filter = Control.MOUSE_FILTER_IGNORE
	#var layer := CanvasLayer.new()
	#layer.add_child(r)
	#add_child(layer)
	#r.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)

	# 灯光点在灯泡/灯罩内部：关掉包住它的小模型的投影，否则光被挡住。
	# glTF 不导出 mesh 的阴影开关，重导 glb 后灯罩 cast_shadow 会恢复 ON，
	# 因此必须在运行时按「光源到包围盒的距离」重新关掉。
	# 不能用 has_point：光源常位于灯罩 AABB 下沿之外（如 Area_Lamp_01
	# 光源 z=7.65、灯罩底 z=7.76），会漏判导致灯被闷住。
	var meshes := find_children("*", "MeshInstance3D", true, false)
	for l: SpotLight3D in find_children("Area_Lamp*", "SpotLight3D", true, false):
		var lp := l.global_position
		for mi: MeshInstance3D in meshes:
			var box := mi.global_transform * mi.get_aabb()
			if box.get_longest_axis_size() > 1.2:
				continue
			if box.grow(0.6).has_point(lp):
				mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF

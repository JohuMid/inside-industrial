shader_type spatial;
render_mode depth_draw_always, blend_mix, depth_prepass_alpha;

// DEFINES
#define NEED_AABB
// GLOBAL
instance uniform vec3 bbox_min : instance_index(0);
instance uniform vec3 bbox_max : instance_index(1);
varying vec3 sv_object_normal;
struct EvalCtx {
			vec2 uv;
			vec3 generated;
			vec3 object;
			vec3 camera;
			vec2 screen_uv;
			vec3 world_pos;
			vec3 world_normal;
		};
varying vec3 v_generated;
// UNIFORMS
uniform int u_3cd7b39c_dimensions : hint_enum("1D","2D","3D","4D") = 2;
uniform int u_3cd7b39c_fractal_type : hint_enum("Multifractal","Ridged Multifractal","Hybrid Multifractal","fBm","Hetero Terrain") = 3;
uniform bool u_3cd7b39c_normalize = true;
uniform float u_3cd7b39c_w = 0.0;
uniform float u_3cd7b39c_scale = 12;
uniform float u_3cd7b39c_detail : hint_range(0.0,15.0,0.1) = 4;
uniform float u_3cd7b39c_roughness : hint_range(0.0,1.0,0.01) = 0.75;
uniform float u_3cd7b39c_lacunarity = 2;
uniform float u_3cd7b39c_offset = 0.0;
uniform float u_3cd7b39c_gain = 0.5;
uniform float u_3cd7b39c_distortion = 0;
uniform int u_ac79e572_opt_mode : hint_enum("CONST","LINEAR") = 1;
uniform sampler2D u_ac79e572_colormap;
uniform float u_77fd884d_metallic : hint_range(0.0,1.0,0.01) = 0.34999999403954;
uniform float u_77fd884d_roughness : hint_range(0.0,1.0,0.01) = 0.77999997138977;
uniform float u_77fd884d_ior : hint_range(1.0,100.0,0.01) = 1.5;
uniform float u_77fd884d_alpha : hint_range(0.0,1.0,0.01) = 1;
uniform vec3 u_77fd884d_normal = vec3(0.0, 0.0, 0.0);
uniform float u_77fd884d_weight = 1.0;
uniform float u_77fd884d_diffuse_roughness = 0;
uniform float u_77fd884d_subsurface_weight = 0;
uniform vec3 u_77fd884d_subsurface_radius = vec3(1.0, 0.20000000298023, 0.10000000149012);
uniform float u_77fd884d_subsurface_scale = 0.00499999988824;
uniform float u_77fd884d_subsurface_ior = 1.4;
uniform float u_77fd884d_subsurface_anisotropy = 0;
uniform float u_77fd884d_specular_ior_level : hint_range(0.0,1.0,0.01) = 0.5;
uniform vec4 u_77fd884d_specular_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform float u_77fd884d_anisotropic = 0;
uniform float u_77fd884d_anisotropic_rotation = 0;
uniform vec3 u_77fd884d_tangent = vec3(0.0, 0.0, 0.0);
uniform float u_77fd884d_transmission_weight : hint_range(0.0,1.0,0.01) = 0;
uniform float u_77fd884d_coat_weight : hint_range(0.0,1.0,0.01) = 0;
uniform float u_77fd884d_coat_roughness : hint_range(0.0,1.0,0.01) = 0.02999999932945;
uniform float u_77fd884d_coat_ior : hint_range(1.0,4.0,0.01) = 1.5;
uniform vec4 u_77fd884d_coat_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform vec3 u_77fd884d_coat_normal = vec3(0.0, 0.0, 0.0);
uniform float u_77fd884d_sheen_weight : hint_range(0.0,1.0,0.01) = 0;
uniform float u_77fd884d_sheen_roughness : hint_range(0.0,1.0,0.01) = 0.5;
uniform vec4 u_77fd884d_sheen_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform vec4 u_77fd884d_emission : source_color = vec4(0.0, 0.0, 0.0, 1.0);
uniform float u_77fd884d_emission_strength : hint_range(0.0,100.0,0.01) = 0;
uniform float u_77fd884d_thin_film_thickness = 0;
uniform float u_77fd884d_thin_film_ior = 1.33000004291534;
uniform sampler2D u_069b500f_image_texture;
uniform int u_069b500f_interpolation : hint_enum("Linear","Closest","Cubic") = 0;
uniform int u_069b500f_projection : hint_enum("Flat","Box","Sphere","Tube") = 0;
uniform float u_069b500f_box_blend : hint_range(0.0,1.0,0.01) = 0;
uniform int u_069b500f_extension : hint_enum("Repeat","Extend","Clip","Mirror") = 0;
uniform int u_069b500f_color_space : hint_enum("sRGB","Non-Color") = 0;
uniform int u_069b500f_alpha_mode : hint_enum("Straight","Premultiplied","ChannelPacked","None") = 0;
#define INCLUDE_WRAPPER

// INCLUDES
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/formulas/physical.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/formulas/math.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/formulas/struct_Material.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/BSDF_principled.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/Material_Output.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/formulas/coords.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/Tex_Cord.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/formulas/struct_noise_params.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/blender_hash.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/noise_base.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/fractal_noise.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/noise_texture.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/color_ramp.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/color_conversions.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/formulas/struct_Tex_img.gdshaderinc"
#include "res://addons/godot_shader_linker_(gsl)/Nodes/inc_shader/Tex_image.gdshaderinc"

// FUNCTIONS

// Noise Texture: 3cd7b39c (GEN)
void noise_texture_3cd7b39c(vec3 coord, NoiseParams params, out float value, out vec4 color) {

        vec3 p = coord * params.scale;
        if (params.distortion != 0.0) {
            p += vec3(
                snoise(p + _rand_vec3_offset(0.0)),
                snoise(p + _rand_vec3_offset(1.0)),
                snoise(p + _rand_vec3_offset(2.0))
            ) * params.distortion;
        }

        value = noise_fbm_np(p, params);

        vec3 p1 = p + _rand_vec3_offset(3.0);
        vec3 p2b = p + _rand_vec3_offset(4.0);
        vec3 c = vec3(
            noise_fbm_np(p1, params),
            noise_fbm_np(p2b, params),
            0.0);
        color = vec4(value, c.r, c.g, 1.0);
        
}

// Color Ramp: ac79e572 (GEN)
	vec4 color_ramp_ac79e572(float fac) {
		vec4 outcol; float outa;
	valtorgb_lut(fac, u_ac79e572_colormap, outcol, outa);
		return outcol;
	}
	float alpha_ramp_ac79e572(float fac) {
		vec4 outcol; float outa;
	valtorgb_lut(fac, u_ac79e572_colormap, outcol, outa);
		return outa;
	}

void vertex() {
	// SHARED VARYINGS (VERTEX)
	sv_object_normal = NORMAL;
	// Texture Coordinate
	v_generated = get_generated(VERTEX);
}

void fragment() {
	// Noise Texture: 3cd7b39c (FRAG)
	NoiseParams params_3cd7b39c;
	params_3cd7b39c.scale = u_3cd7b39c_scale;
	    params_3cd7b39c.detail = u_3cd7b39c_detail;
	    params_3cd7b39c.roughness = u_3cd7b39c_roughness;
	    params_3cd7b39c.lacunarity = u_3cd7b39c_lacunarity;
	    params_3cd7b39c.distortion = u_3cd7b39c_distortion;
	    params_3cd7b39c.normalize = u_3cd7b39c_normalize;
	float value_3cd7b39c;
	vec4 color_3cd7b39c;
	noise_texture_3cd7b39c(v_generated, params_3cd7b39c, value_3cd7b39c, color_3cd7b39c);
	vec4 output_3cd7b39c_color = color_3cd7b39c;
	float output_3cd7b39c_value = value_3cd7b39c;
	// Color Ramp: ac79e572 (FRAG)
		vec4 output_ac79e572_color = color_ramp_ac79e572(output_3cd7b39c_value);
		float output_ac79e572_alpha = alpha_ramp_ac79e572(output_3cd7b39c_value);
	// Principled BSDF: 77fd884d
	Material output_77fd884d_bsdf = bsdf_mini(
	output_ac79e572_color, 
	u_77fd884d_metallic, 
	u_77fd884d_roughness, 
	u_77fd884d_ior, 
	u_77fd884d_alpha, 
	NORMAL, 
	normalize(VIEW), 
	1.0, 
	u_77fd884d_specular_ior_level, 
	u_77fd884d_specular_tint, 
	u_77fd884d_transmission_weight, 
	u_77fd884d_coat_weight, 
	u_77fd884d_coat_roughness, 
	u_77fd884d_coat_ior, 
	u_77fd884d_coat_tint, 
	NORMAL, 
	u_77fd884d_sheen_weight, 
	u_77fd884d_sheen_roughness, 
	u_77fd884d_sheen_tint, 
	u_77fd884d_emission, 
	u_77fd884d_emission_strength, 
	true, 
	SCREEN_UV
	);
	// Material Output: 997a6072
	Material mat_997a6072 = output_77fd884d_bsdf;
	ALBEDO   = mat_997a6072.albedo;
	ROUGHNESS = mat_997a6072.roughness;
	METALLIC = mat_997a6072.metallic;
	#ifdef ALPHA_TRANSFER
		ALPHA = mat_997a6072.alpha;
	#endif
	NORMAL = mat_997a6072.normal;
	SPECULAR = mat_997a6072.specular_level;
	EMISSION = mat_997a6072.emission;
	CLEARCOAT = mat_997a6072.coat_weight;
	CLEARCOAT_ROUGHNESS = mat_997a6072.coat_roughness;
	// Texture Image: 069b500f
	Tex_img_params params_069b500f;
	params_069b500f.interpolation  = u_069b500f_interpolation;
	params_069b500f.projection     = u_069b500f_projection;
	params_069b500f.box_blend      = u_069b500f_box_blend;
	params_069b500f.extension      = u_069b500f_extension;
	params_069b500f.color_space    = u_069b500f_color_space;
	params_069b500f.alpha_mode     = u_069b500f_alpha_mode;
	vec4 tex_069b500f = _sample_image(vec3(vec3(UV, 0.0)), 
									sv_object_normal * ROT_X(-90.0),
									u_069b500f_image_texture,
									params_069b500f);
	vec4 output_069b500f_color = tex_069b500f;
}

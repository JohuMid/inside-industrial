"""Render a comparison contact sheet for retargeted INSIDE clips vs built-in Actions.

Run with Blender:
    "D:/software/Blender 5.2/blender.exe" --background \
        Tools/work/retarget_samples.blend --python Tools/render_compare.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Tools/work/compare"

PAIRS = [
    ("INSIDE_RunA_138", [0, 6, 12]),
    ("Run", [0, 6, 12]),
    ("INSIDE_IdleA_76", [0, 60]),
    ("INSIDE_WalkA_190", [0, 10, 20]),
    ("INSIDE_ClimbUpA_112", [0, 30, 60]),
]


def setup_scene(ortho_scale: float = 1.65, target_z: float = 0.6):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.show_cavity = True
    sc.display.shading.show_shadows = True
    # Workbench uses material.diffuse_color; sync it from Principled Base Color
    # so v2's palette (oxblood shirt, charcoal pants, black hair) shows up.
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf and "Base Color" in bsdf.inputs:
            c = bsdf.inputs["Base Color"].default_value
            mat.diffuse_color = (c[0], c[1], c[2], 1.0)
    sc.render.resolution_x = 320
    sc.render.resolution_y = 420
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.film_transparent = False
    sc.world.color = (0.85, 0.86, 0.88)

    cam_data = bpy.data.cameras.new("CompareCam")
    cam = bpy.data.objects.new("CompareCam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    return cam


def aim(cam, position, target):
    cam.location = Vector(position)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "Tools/work/compare")
    ap.add_argument("--ortho-scale", type=float, default=1.65)
    ap.add_argument("--target-z", type=float, default=0.6)
    args = ap.parse_args(argv)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    arm = bpy.data.objects["InsideBoy_Armature"]
    cam = setup_scene(args.ortho_scale)
    # 3/4 view: +X is character forward, +Y is character left.
    aim(cam, (2.4, -2.0, 1.1 + args.target_z - 0.6), (0.0, 0.0, args.target_z))

    for action_name, frames in PAIRS:
        action = bpy.data.actions.get(action_name)
        if not action:
            print("missing action", action_name)
            continue
        arm.animation_data.action = action
        if action.slots:
            arm.animation_data.action_slot = action.slots[0]
        for fr in frames:
            bpy.context.scene.frame_set(fr)
            bpy.context.view_layer.update()
            path = out / f"{action_name}_f{fr:03d}.png"
            bpy.context.scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            print("rendered", path.name)


if __name__ == "__main__":
    main()

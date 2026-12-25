"""Adapt the original inside_boy.blend meshes to the simplified 19-bone keypoint rig.

The original 5 meshes (Boy_Hair / Boy_Shirt / Boy_Body / Boy_Pants / Boy_Shoes)
are already aligned to InsideBoy_Armature in a neutral T-pose. This script keeps
their geometry, UVs and materials intact, simplifies the armature to the 19 bones
that match the editable 2D/3D keypoint skeleton (drops the 30 finger bones and
merges Foot.L/R into Toe.L/R), remaps the mesh vertex weights onto those 19
bones, scales both rig and meshes to the requested height, and places the soles
on world Z=0. All 15 built-in library Actions are kept with their F-curves
cleaned and root translations scaled.

Run with Blender:
    blender --background Assets/Characters/InsideBoy/inside_boy.blend \
        --python Tools/create_character_for_rig.py -- \
        --height 1.6 --out <folder>/inside_boy_1.6m.blend
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
from pose_common import BONE_TARGETS  # noqa: E402

ARMATURE_NAME = "InsideBoy_Armature"
PART_NAMES = ("Boy_Hair", "Boy_Shirt", "Boy_Body", "Boy_Pants", "Boy_Shoes")
KEEP_BONES = frozenset(BONE_TARGETS.keys())
BONE_PATH_RE = re.compile(r'pose\.bones\["([^"]+)"\]')


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--height", type=float, default=1.6, help="target character height in meters")
    ap.add_argument("--out", required=True, type=Path, help="output .blend path")
    return ap.parse_args(argv)


def iter_fcurve_collections(action):
    """Yield each mutable F-curve collection of an action (slotted or legacy)."""
    if getattr(action, "layers", None):
        for layer in action.layers:
            for strip in layer.strips:
                for slot in getattr(action, "slots", []):
                    cb = strip.channelbag(slot)
                    if cb:
                        yield cb.fcurves
    elif hasattr(action, "fcurves"):
        yield action.fcurves


def prune_extra_bones(arm_obj) -> list[str]:
    """Keep only keypoint-driven bones; merge Foot into Toe, drop fingers and F-curves."""
    removed = [b.name for b in arm_obj.data.bones if b.name not in KEEP_BONES]
    if not removed:
        return []
    removed_set = set(removed)
    for action in bpy.data.actions:
        for fcs in iter_fcurve_collections(action):
            for fc in list(fcs):
                m = BONE_PATH_RE.search(fc.data_path)
                if m and m.group(1) in removed_set:
                    fcs.remove(fc)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_obj.data.edit_bones
    # Foot.L/R are replaced by Toe.L/R spanning ankle -> toe (the only foot edge
    # in the editable skeleton), so re-parent Toe to Shin before deleting Foot.
    for side in ("L", "R"):
        foot = ebs.get(f"Foot.{side}")
        toe = ebs.get(f"Toe.{side}")
        shin = ebs.get(f"Shin.{side}")
        if foot is not None and toe is not None and shin is not None:
            ankle = foot.head.copy()
            toe_tip = foot.tail.copy()
            # A connected edit bone's head is locked to its parent's tail, so
            # disconnect first before moving head/tail and re-parenting to Shin.
            toe.use_connect = False
            toe.parent = shin
            toe.head = ankle
            toe.tail = toe_tip
            toe.use_connect = True
    for name in removed:
        eb = ebs.get(name)
        if eb is not None:
            ebs.remove(eb)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    return removed


def scale_armature_and_actions(arm_obj, scale: float) -> None:
    """Scale the armature rest pose and root-location F-curves; keep rotations identical."""
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.scale = (scale, scale, scale)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.context.view_layer.update()

    for action in bpy.data.actions:
        for fcs in iter_fcurve_collections(action):
            for fc in fcs:
                if fc.data_path.endswith("location"):
                    for kp in fc.keyframe_points:
                        kp.co.y *= scale
                        kp.handle_left.y *= scale
                        kp.handle_right.y *= scale


def remap_mesh_weights(obj) -> dict[str, int]:
    """Fold finger weights into Hand.L/R and Foot weights into Toe.L/R."""
    mesh = obj.data
    old_names = [vg.name for vg in obj.vertex_groups]
    remap: dict[str, str | None] = {}
    for name in old_names:
        if name in KEEP_BONES:
            remap[name] = name
        elif name.startswith("Foot.") and "Toe." + name.split(".")[1] in KEEP_BONES:
            remap[name] = "Toe." + name.split(".")[1]
        elif ".0" in name and name.endswith((".L", ".R")):
            remap[name] = "Hand." + name[-1]
        else:
            remap[name] = None

    acc_list: list[dict[str, float]] = []
    for v in mesh.vertices:
        acc: dict[str, float] = {}
        for g in v.groups:
            target = remap.get(old_names[g.group])
            if target is not None:
                acc[target] = acc.get(target, 0.0) + g.weight
        acc_list.append(acc)

    while obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[0])
    vg_map: dict[str, bpy.types.VertexGroup] = {}
    for idx, acc in enumerate(acc_list):
        for name, weight in acc.items():
            vg = vg_map.get(name)
            if vg is None:
                vg = obj.vertex_groups.new(name=name)
                vg_map[name] = vg
            vg.add([idx], weight, "REPLACE")
    return vg_map


def main() -> int:
    args = parse_args()
    height = float(args.height)
    if not (0.6 <= height <= 2.5):
        raise ValueError(f"人物身高需在 0.6..2.5 m 之间: {height}")

    arm_obj = bpy.data.objects.get(ARMATURE_NAME)
    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise RuntimeError(f"当前 .blend 中找不到骨架 '{ARMATURE_NAME}'")
    meshes = []
    for name in PART_NAMES:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH":
            raise RuntimeError(f"当前 .blend 中找不到原始网格 '{name}'")
        meshes.append(obj)

    # Capture each mesh's transform relative to the armature, then detach so
    # transform_apply(scale) on the armature cannot perturb child transforms.
    arm_old_inv = arm_obj.matrix_world.inverted()
    mesh_rel = {}
    for obj in meshes:
        world = obj.matrix_world.copy()
        mesh_rel[obj.name] = arm_old_inv @ world
        obj.parent = None
        obj.matrix_world = world

    removed = prune_extra_bones(arm_obj)
    if removed:
        print(f"Pruned {len(removed)} non-keypoint bones (fingers + Foot): "
              f"{', '.join(removed[:6])}...")
    remaining = set(arm_obj.data.bones.keys())
    if remaining != KEEP_BONES:
        raise RuntimeError(f"骨架精简后与关键点不一致: 多 {sorted(remaining - KEEP_BONES)}, "
                           f"少 {sorted(KEEP_BONES - remaining)}")
    print(f"Kept {len(remaining)} keypoint bones")

    # Use the actual mesh extent (not bone tails) so the finished character is
    # exactly `height` meters from sole to hair top and the soles sit on Z=0.
    z_min = min((mesh_rel[o.name] @ v.co).z for o in meshes for v in o.data.vertices)
    z_max = max((mesh_rel[o.name] @ v.co).z for o in meshes for v in o.data.vertices)
    mesh_height = z_max - z_min
    if mesh_height <= 1e-4:
        raise RuntimeError("网格高度异常")
    scale = height / mesh_height
    print(f"Base mesh height {mesh_height:.4f}m -> target {height:.4f}m (scale {scale:.5f})")

    scale_armature_and_actions(arm_obj, scale)
    arm_obj.location = (0.0, 0.0, -z_min * scale)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    total_verts = 0
    for obj in meshes:
        obj.parent = arm_obj
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = Matrix.Scale(scale, 4) @ mesh_rel[obj.name]
        vg_map = remap_mesh_weights(obj)
        for mod in obj.modifiers:
            if mod.type == "ARMATURE":
                mod.object = arm_obj
                mod.use_vertex_groups = True
        total_verts += len(obj.data.vertices)
        print(f"Adapted {obj.name}: {len(obj.data.vertices)} verts, "
              f"{len(obj.data.polygons)} faces, {len(vg_map)} vertex groups")
    bpy.context.view_layer.update()

    # Clear the active action and set a neutral rest pose so the saved file
    # opens in T-pose (the current animation is baked in by the next step).
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None  # Blender 5.2 clears action_slot together
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    print(f"Character blend saved -> {out_path} (height={height:.3f}m, verts={total_verts}, "
          f"scale={scale:.5f})")
    print(f"SCALE={scale:.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

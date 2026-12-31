"""Overlay a continuous bent-elbow sprint arm swing on a baked v2 Action.

INSIDE's AnimationClips do not author the sustained 90-deg elbow flexion and
raised-hands sprint swing seen in gameplay (they straighten the arm at the
forward swing peak).  This pass constrains, per frame:
  - upper-arm sagittal bias (raise the swing centre toward the chest),
  - a constant elbow flexion between upper arm and forearm, bending toward
    the character's forward/up direction,
while preserving the clip's cadence, alternating phase, torso lean and stride.
"""
from __future__ import annotations
import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import retarget_v2_harmonized as H

ARMS = (("UpperArm.L", "Forearm.L"), ("UpperArm.R", "Forearm.R"))
FORWARD_UP = Vector((0.60, 0.0, 0.80)).normalized()


def local_from_world(arm, bone_name: str, world_q: Quaternion) -> Quaternion:
    pb = arm.pose.bones[bone_name]
    par = pb.parent
    v_rest = arm.matrix_world @ pb.bone.matrix_local
    if par:
        pw = (arm.matrix_world @ par.matrix).to_quaternion().normalized()
        pre = (pw @ (arm.matrix_world @ par.bone.matrix_local).to_quaternion().inverted()
               @ v_rest.to_quaternion()).normalized()
    else:
        pre = v_rest.to_quaternion().normalized()
    return (pre.inverted() @ world_q).normalized()


def world_of(arm, bone_name: str) -> Quaternion:
    return (arm.matrix_world @ arm.pose.bones[bone_name].matrix).to_quaternion().normalized()


def apply(act_names: list[str], shift: float, bend: float, out: Path,
          frames: tuple[int, int] | None = None, bend_back: float | None = None):
    arm = bpy.data.objects[H.ARMATURE_NAME]
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"

    for act_name in act_names:
        act = bpy.data.actions[act_name]
        arm.animation_data.action = act
        arm.animation_data.action_slot = act.slots[0]
        f0, f1 = frames if frames else (int(act.frame_range[0]), int(act.frame_range[1]))
        _process_range(arm, act, f0, f1, shift, bend,
                       bend if bend_back is None else bend_back)
    arm.animation_data.action = bpy.data.actions[act_names[0]]
    if arm.animation_data.action.slots:
        arm.animation_data.action_slot = arm.animation_data.action.slots[0]
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = int(bpy.data.actions[act_names[0]].frame_range[1])
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(f"SPRINT ARMS applied shift={shift} bend={bend} actions={act_names} -> {out}")


def _process_range(arm, act, f0: int, f1: int, shift: float,
                   bend_front: float, bend_back: float):
    for fr in range(f0, f1 + 1):
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()
        shoulder_l = arm.matrix_world @ arm.pose.bones["UpperArm.L"].head
        shoulder_r = arm.matrix_world @ arm.pose.bones["UpperArm.R"].head
        side_axis = (shoulder_r - shoulder_l)
        if side_axis.length < 1e-6:
            continue
        side_axis.normalize()

        edits = {}
        for u_name, f_name in ARMS:
            up = arm.pose.bones[u_name]
            fo = arm.pose.bones[f_name]
            u_dir = (arm.matrix_world @ up.tail - arm.matrix_world @ up.head).normalized()
            f_dir = (arm.matrix_world @ fo.tail - arm.matrix_world @ fo.head).normalized()

            # Upper-arm sagittal shift about the shoulder line; pick sign that
            # moves the arm toward +X (forward) consistently for both sides.
            q_shift_p = Quaternion(side_axis, math.radians(shift))
            q_shift_n = Quaternion(side_axis, math.radians(-shift))
            u_t = (q_shift_p @ u_dir) if (q_shift_p @ u_dir).x >= (q_shift_n @ u_dir).x else (q_shift_n @ u_dir)
            u_t.normalize()
            w_u = (u_dir.rotation_difference(u_t) @ world_of(arm, u_name)).normalized()
            edits[u_name] = local_from_world(arm, u_name, w_u)

        # Re-evaluate with shifted upper arms before constraining elbows.
        for nm, q in edits.items():
            arm.pose.bones[nm].rotation_quaternion = q
        bpy.context.view_layer.update()

        for u_name, f_name in ARMS:
            up = arm.pose.bones[u_name]
            fo = arm.pose.bones[f_name]
            u_dir = (arm.matrix_world @ up.tail - arm.matrix_world @ up.head).normalized()
            f_dir = (arm.matrix_world @ fo.tail - arm.matrix_world @ fo.head).normalized()
            # Elbow hinge is the shoulder-line (left-right) axis projected
            # perpendicular to the upper arm: flexion stays in the sagittal
            # plane instead of splaying the forearm out to the side.
            hinge = side_axis - u_dir * side_axis.dot(u_dir)
            if hinge.length < 1e-6:
                continue
            hinge.normalize()
            # Deep elbow flexion on the forward swing, looser on the back swing
            # so the trailing hand stays near the hip instead of kicking up.
            sag_deg = math.degrees(math.atan2(u_dir.x, -u_dir.z))
            w = max(0.0, min(1.0, (sag_deg + 45.0) / 90.0))
            bend = bend_back + (bend_front - bend_back) * w
            qa = Quaternion(hinge, math.radians(bend))
            qb = Quaternion(hinge, math.radians(-bend))
            fa, fb = (qa @ u_dir).normalized(), (qb @ u_dir).normalized()
            f_t = fa if fa.dot(FORWARD_UP) >= fb.dot(FORWARD_UP) else fb
            w_f = (f_dir.rotation_difference(f_t) @ world_of(arm, f_name)).normalized()
            edits[f_name] = local_from_world(arm, f_name, w_f)

        for nm, q in edits.items():
            pb = arm.pose.bones[nm]
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=fr, group=nm)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", nargs="+", required=True)
    ap.add_argument("--shift", type=float, default=16.0)
    ap.add_argument("--bend", type=float, default=65.0)
    ap.add_argument("--bend-back", type=float, default=None)
    ap.add_argument("--frames", nargs=2, type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    apply(args.actions, args.shift, args.bend, args.out,
          tuple(args.frames) if args.frames else None, args.bend_back)


if __name__ == "__main__":
    main()

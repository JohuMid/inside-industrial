"""Build full motion sequences by chaining v2 IK Actions with cross-fades.

INSIDE's AnimationClips are short FSM poses/clips; chaining them with root
displacement accumulation and *world-space* pose blending yields a continuous
full motion (e.g. run -> jump -> land).  Blending in world space avoids the
large angular detours produced by interpolating local quaternions when two
clips have different pelvis orientations.

Run with Blender:
    "D:/Software/Blender 5.2/blender.exe" --background \
        Tools/work/retarget_spot_v2_ik_soft.blend \
        --python Tools/build_sequence_v2_ik.py -- \
        --out Tools/work/retarget_sequence_v2_ik.blend
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import retarget_v2_direction as dr

CORE = ["Pelvis", "Spine", "Chest", "Neck", "Head",
        "Clavicle.L", "UpperArm.L", "Forearm.L", "Hand.L",
        "Clavicle.R", "UpperArm.R", "Forearm.R", "Hand.R",
        "Thigh.L", "Shin.L", "Toe.L", "Thigh.R", "Shin.R", "Toe.R"]
PRE_FRAMES = 20  # rest->motion pre-roll baked by retarget_v2_ik.py

SEQUENCES = {
    "INSIDE_SEQ_RunJumpLand": dict(
        clips=[("INSIDE_RunB_345", 2), ("INSIDE_JumpUpA_216", 1),
               ("INSIDE_LandForwardA_556", 1)],
        blend=12),
    "INSIDE_SEQ_RunJumpForwardLand": dict(
        clips=[("INSIDE_RunC_353", 1), ("INSIDE_JumpForwardA_47", 1),
               ("INSIDE_LandRunA_164", 1)],
        blend=12),
}


def sample_action(arm, act, skip_pre: int = 0):
    arm.animation_data.action = act
    if act.slots:
        arm.animation_data.action_slot = act.slots[0]
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
    f0 += skip_pre
    out = []
    for fr in range(f0, f1 + 1):
        bpy.context.scene.frame_set(fr)
        out.append({
            "wrot": {b: (arm.matrix_world @ arm.pose.bones[b].matrix).to_quaternion()
                     for b in CORE},
            "wpos": (arm.matrix_world @ arm.pose.bones["Pelvis"].head).copy(),
        })
    return out


def build_sequence(arm, name: str, clips: list[tuple[str, int]], blend: int):
    """Lay out clips on one timeline with world-space overlap cross-fades."""
    rest_world = {pb.name: (arm.matrix_world @ pb.bone.matrix_local).to_quaternion()
                  for pb in arm.pose.bones}
    pelvis_rest = arm.matrix_world @ arm.pose.bones["Pelvis"].bone.head_local

    segments = []
    for act_name, reps in clips:
        for _ in range(reps):
            # Only the first segment keeps the 20-frame rest->motion pre-roll.
            skip = 0 if not segments else PRE_FRAMES
            segments.append(sample_action(arm, bpy.data.actions[act_name], skip))

    placements = []
    cursor = 0
    for i, seg in enumerate(segments):
        start = cursor - blend if i > 0 else 0
        placements.append((start, seg))
        cursor = start + len(seg)
    total = cursor

    # Accumulate world-space Pelvis displacement across cuts.
    offsets = [Vector((0, 0, 0))]
    for i in range(1, len(placements)):
        prev_start, prev_seg = placements[i - 1]
        cur_start, cur_seg = placements[i]
        prev_idx = min(len(prev_seg) - 1, max(0, cur_start - prev_start))
        offsets.append(offsets[i - 1] + prev_seg[prev_idx]["wpos"] - cur_seg[0]["wpos"])

    timeline = [None] * total
    for i, (start, seg) in enumerate(placements):
        off = offsets[i]
        for j, frame in enumerate(seg):
            t = start + j
            if 0 <= t < total:
                if timeline[t] is None:
                    timeline[t] = []
                timeline[t].append((frame, i, j, off))

    result = []
    for slot in timeline:
        if len(slot) == 1:
            frame, _, _, off = slot[0]
            result.append({"wrot": frame["wrot"], "wpos": frame["wpos"] + off})
            continue
        slot.sort(key=lambda x: x[1])
        a, _, _, _ = slot[0]
        b, _, jb, off_b = slot[-1]
        w = dr.smoothstep((jb + 1) / (blend + 1))
        result.append({
            "wrot": {bn: dr.q_slerp(a["wrot"][bn], b["wrot"][bn], w) for bn in CORE},
            "wpos": a["wpos"].lerp(b["wpos"] + off_b, w),
        })

    # Clips can be ~180 deg apart at a cut, where slerp passes through a
    # singularity.  Repair isolated flips and lightly smooth the blended pose.
    for bn in CORE:
        seq = dr.smooth_spikes([f["wrot"][bn] for f in result], 70.0)
        seq = dr.gaussian_smooth_quats(seq, 2, 2)
        for f, q in zip(result, seq):
            f["wrot"][bn] = q
    pos = dr.gaussian_smooth_vectors([f["wpos"] for f in result], 2, 1)
    for f, p in zip(result, pos):
        f["wpos"] = p

    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    arm.animation_data.action = act
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    for fr, frame in enumerate(result):
        # Convert blended world orientations back to local basis rotations.
        for bn in CORE:
            pb = arm.pose.bones[bn]
            if pb.parent:
                par = pb.parent.name
                pre = (frame["wrot"][par] @ rest_world[par].inverted()
                       @ rest_world[bn]).normalized()
            else:
                pre = rest_world[bn]
            pb.rotation_quaternion = (pre.inverted() @ frame["wrot"][bn]).normalized()
        arm.pose.bones["Pelvis"].location = (
            rest_world["Pelvis"].inverted() @ (frame["wpos"] - pelvis_rest))
        for bn in CORE:
            arm.pose.bones[bn].keyframe_insert(data_path="rotation_quaternion",
                                               frame=fr, group=bn)
        arm.pose.bones["Pelvis"].keyframe_insert(data_path="location",
                                                 frame=fr, group="Pelvis")
    print(f"built {name}: {len(result)} frames, clips={clips}, blend={blend}")
    return act


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "Tools/work/retarget_sequence_v2_ik.blend")
    args = ap.parse_args(argv)
    arm = bpy.data.objects["InsideBoy_Armature"]
    bpy.context.scene.render.fps = 30
    if arm.animation_data is None:
        arm.animation_data_create()
    for name, cfg in SEQUENCES.items():
        build_sequence(arm, name, cfg["clips"], cfg["blend"])
    act = bpy.data.actions["INSIDE_SEQ_RunJumpLand"]
    arm.animation_data.action = act
    if act.slots:
        arm.animation_data.action_slot = act.slots[0]
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = int(act.frame_range[1])
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

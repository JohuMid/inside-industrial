"""Retarget INSIDE (Unity 5.0.4) AnimationClip samples onto InsideBoy_Armature.

Uses the Unity rest hierarchy from extract_unity_rest.py plus decoded clip
keyframes from extract_unity_clips.py. Rotation deltas are computed in world
space on the Unity skeleton, converted from Unity LH Y-up to Blender RH Z-up,
and applied to InsideBoy's rest pose so rest-pose differences are preserved.

Run with Blender:
    "D:/software/Blender 5.2/blender.exe" --background \
        Assets/Characters/InsideBoy/inside_boy.blend \
        --python Tools/retarget_unity_clips.py -- \
        --clip-dir Tools/work/unity_clips \
        --out Tools/work/retarget_samples.blend

The generated INSIDE_* Actions can then be compared against the 15 built-in
Actions for facing direction and clothing intersection.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

ARMATURE_NAME = "InsideBoy_Armature"
FPS = 30.0

# Unity short bone name -> Blender pose bone name (19 core bones).
# SpineC has no direct Blender counterpart: its world delta is folded into Chest.
BONE_MAP = {
    "Root": "Pelvis",
    "SpineA": "Spine",
    "SpineC": "Chest",
    "Neck": "Neck",
    "Head": "Head",
    "LeftClavicle": "Clavicle.L",
    "LeftArm": "UpperArm.L",
    "LeftElbow": "Forearm.L",
    "LeftWrist": "Hand.L",
    "RightClavicle": "Clavicle.R",
    "RightArm": "UpperArm.R",
    "RightElbow": "Forearm.R",
    "RightWrist": "Hand.R",
    "LeftHip": "Thigh.L",
    "LeftKnee": "Shin.L",
    "LeftAnkle": "Foot.L",
    "LeftBall": "Toe.L",
    "RightHip": "Thigh.R",
    "RightKnee": "Shin.R",
    "RightAnkle": "Foot.R",
    "RightBall": "Toe.R",
}

# inside_boy_v2.blend: 27 bones (19 primary + 8 cloth secondary), no Foot.L/R.
# v2 Toe.L/R is the ankle-to-toe bone directly under Shin.L/R, so Unity's
# LeftAnkle/RightAnkle map there and LeftBall/RightBall have no counterpart.
BONE_MAP_V2 = {
    "Root": "Pelvis",
    "SpineA": "Spine",
    "SpineC": "Chest",
    "Neck": "Neck",
    "Head": "Head",
    "LeftClavicle": "Clavicle.L",
    "LeftArm": "UpperArm.L",
    "LeftElbow": "Forearm.L",
    "LeftWrist": "Hand.L",
    "RightClavicle": "Clavicle.R",
    "RightArm": "UpperArm.R",
    "RightElbow": "Forearm.R",
    "RightWrist": "Hand.R",
    "LeftHip": "Thigh.L",
    "LeftKnee": "Shin.L",
    "LeftAnkle": "Toe.L",
    "RightHip": "Thigh.R",
    "RightKnee": "Shin.R",
    "RightAnkle": "Toe.R",
}


def bone_map_for(arm_obj) -> dict[str, str]:
    """Select the 19-primary-bone mapping matching the loaded rig."""
    bones = arm_obj.pose.bones
    return BONE_MAP if ("Foot.L" in bones and "Foot.R" in bones) else BONE_MAP_V2

# Unity clip paths are "bones/Logic/Root/<short>" or deeper; last segment is short name.
# M = Q * diag(-1,1,1), with M(x,y,z) = (z,-x,y): Q(a,b,c) = (c,a,b).
Q_AXIS = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))).to_quaternion()


def q_from_unity(q: list[float]) -> Quaternion:
    """Unity LH quaternion [x,y,z,w] -> Blender RH quaternion."""
    x, y, z, w = q
    mirrored = Quaternion((w, x, -y, -z))
    return (Q_AXIS @ mirrored @ Q_AXIS.inverted()).normalized()


def v_from_unity(v: list[float], scale: float = 1.0) -> Vector:
    """Unity LH position [x,y,z] -> Blender RH position."""
    return Vector((v[2], -v[0], v[1])) * scale


def q_slerp(a: Quaternion, b: Quaternion, t: float) -> Quaternion:
    if a.dot(b) < 0:
        b = -b
    return a.slerp(b, t)


def eval_keys(keys: list[dict], t: float, components: int, is_quat: bool = False):
    if not keys:
        return [0.0] * components if not is_quat else [0.0, 0.0, 0.0, 1.0]
    if t <= keys[0]["t"]:
        return keys[0]["v"]
    if t >= keys[-1]["t"]:
        return keys[-1]["v"]
    lo, hi = 0, len(keys) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if keys[mid]["t"] <= t:
            lo = mid
        else:
            hi = mid
    span = keys[hi]["t"] - keys[lo]["t"]
    alpha = (t - keys[lo]["t"]) / span if span > 1e-8 else 0.0
    if is_quat:
        qa = q_slerp(Quaternion((keys[lo]["v"][3], *keys[lo]["v"][:3])),
                     Quaternion((keys[hi]["v"][3], *keys[hi]["v"][:3])), alpha)
        return [qa.x, qa.y, qa.z, qa.w]
    return [keys[lo]["v"][i] * (1 - alpha) + keys[hi]["v"][i] * alpha for i in range(components)]


def clip_rotations(clip: dict) -> dict[str, list[dict]]:
    out = {}
    for src in (clip.get("compressedRotations", {}), clip.get("rotations", {})):
        for path, data in src.items():
            out[path.split("/")[-1]] = data["keys"]
    return out


def clip_positions(clip: dict) -> dict[str, list[dict]]:
    return {p.split("/")[-1]: data["keys"] for p, data in clip.get("positions", {}).items()}


def unity_world(rest: dict, rot_keys: dict, pos_keys: dict, t: float,
                animated_root: bool, use_rest_rot: bool = False):
    """Return {short_name: (world_quat_blender, world_pos_blender)} at time t.

    Unity AnimationClip quaternion curves store the absolute local rotation
    (including the rest orientation), so animated poses must NOT multiply an
    extra rest rotation. The rest orientation is only needed for the reference
    pose against which world-space deltas are computed.
    """
    all_names = [nm for nm in ORDER if nm in rest or nm in rot_keys]

    world = {}
    for nm in all_names:
        p = PARENT_OF.get(nm)
        pq, pp = world[p] if p else (Quaternion(), Vector())
        local_q = Quaternion()
        if use_rest_rot:
            local_q = q_from_unity(rest.get(nm, {}).get("rot", [0, 0, 0, 1]))
        elif rot_keys:
            local_q = q_from_unity(eval_keys(rot_keys.get(nm, []), t, 4, is_quat=True))
        wq = (pq @ local_q).normalized()
        p_rest = pos_keys.get(nm, [{"t": 0, "v": [0, 0, 0]}])[0]["v"]
        if animated_root and nm == "Root":
            p_rest = eval_keys(pos_keys["Root"], t, 3)
        local_pos = v_from_unity(p_rest)
        wp = pp + (pq @ local_pos)
        world[nm] = (wq, wp)
    return world


# Parent map for the shared INSIDE humanoid skeleton.
PARENT_OF = {
    "Logic": None, "Root": "Logic",
    "SpineA": "Root", "SpineB": "SpineA", "SpineC": "SpineB",
    "Neck": "SpineC", "Head": "Neck",
    "LeftClavicle": "SpineC", "LeftArm": "LeftClavicle",
    "LeftElbow": "LeftArm", "LeftWrist": "LeftElbow",
    "LeftHand": "LeftWrist", "LeftThumb": "LeftWrist", "holdL": "LeftWrist",
    "RightClavicle": "SpineC", "RightArm": "RightClavicle",
    "RightElbow": "RightArm", "RightWrist": "RightElbow",
    "RightHand": "RightWrist", "RightThumb": "RightWrist", "holdR": "RightWrist",
    "LeftHip": "Root", "LeftKnee": "LeftHip", "LeftAnkle": "LeftKnee", "LeftBall": "LeftAnkle",
    "RightHip": "Root", "RightKnee": "RightHip", "RightAnkle": "RightKnee", "RightBall": "RightAnkle",
}
ORDER = ["Logic", "Root", "SpineA", "SpineB", "SpineC", "Neck", "Head",
         "LeftClavicle", "LeftArm", "LeftElbow", "LeftWrist", "LeftHand", "LeftThumb", "holdL",
         "RightClavicle", "RightArm", "RightElbow", "RightWrist", "RightHand", "RightThumb", "holdR",
         "LeftHip", "LeftKnee", "LeftAnkle", "LeftBall",
         "RightHip", "RightKnee", "RightAnkle", "RightBall"]


def compute_target_pose(arm_obj, rest: dict, rot_keys: dict, pos_keys: dict,
                        t: float, in_place: bool, bone_map: dict[str, str]):
    """Compute {blender_bone_name: Quaternion} in local basis + Pelvis location."""
    w_rest = unity_world(rest, {}, pos_keys, 0.0, False, use_rest_rot=True)
    w_pose = unity_world(rest, rot_keys, pos_keys, t, True, use_rest_rot=False)
    delta = {nm: (w_pose[nm][0] @ w_rest[nm][0].inverted()) for nm in ORDER if nm in w_pose}

    bones = arm_obj.pose.bones
    rest_world = {pb.name: (arm_obj.matrix_world @ pb.bone.matrix_local).to_quaternion()
                  for pb in bones}
    rest_world_inv = {k: v.inverted() for k, v in rest_world.items()}

    # Desired world orientation for each mapped Blender bone = delta * original rest.
    desired_world = {}
    for uname, bname in bone_map.items():
        if uname not in delta or bname not in rest_world:
            continue
        desired_world[bname] = (delta[uname] @ rest_world[bname]).normalized()

    # Solve local basis rotations top-down.
    local_rot = {}
    for pb in bones:
        if pb.name not in desired_world:
            local_rot[pb.name] = Quaternion()
            continue
        parent = pb.parent
        if parent and parent.name in rest_world and parent.name in desired_world:
            par_pose_world = desired_world[parent.name]
        elif parent:
            par_pose_world = rest_world[parent.name]
        else:
            par_pose_world = Quaternion()
        # pb.matrix_world_rot = par_pose_world * rest_world_inv[parent] * rest_world[pb] * pb.rotation_quaternion
        pre = (par_pose_world @ rest_world_inv.get(parent.name, Quaternion())
               @ rest_world[pb.name]).normalized() if parent else rest_world[pb.name]
        local_rot[pb.name] = (pre.inverted() @ desired_world[pb.name]).normalized()

    # Root translation delta (vertical retained, horizontal optional).
    pelvis = bones.get("Pelvis")
    root_loc = Vector((0, 0, 0))
    if pelvis and "Root" in w_pose and "Root" in w_rest:
        d = w_pose["Root"][1] - w_rest["Root"][1]
        if in_place:
            d = Vector((0, 0, 0))
        # Pelvis pose-bone location is expressed in its own rest local frame.
        root_rest = arm_obj.matrix_world @ pelvis.bone.matrix_local
        root_loc = root_rest.to_3x3().inverted() @ d
    return local_rot, root_loc


def build_action(arm_obj, clip: dict, rest: dict, action_name: str, in_place: bool,
                 bone_map: dict[str, str]):
    rot_keys = clip_rotations(clip)
    pos_keys = clip_positions(clip)
    duration = max((k["t"] for ks in rot_keys.values() for k in ks), default=0.0)
    frames = list(range(0, int(math.ceil(duration * FPS)) + 1))
    times = [f / FPS for f in frames]

    act = bpy.data.actions.new(action_name)
    act.use_fake_user = True
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    arm_obj.animation_data.action = act
    if act.slots:
        arm_obj.animation_data.action_slot = act.slots[0]

    bones = arm_obj.pose.bones
    for pb in bones:
        pb.rotation_mode = "QUATERNION"

    for frame, t in zip(frames, times):
        local_rot, root_loc = compute_target_pose(arm_obj, rest, rot_keys, pos_keys,
                                                  t, in_place, bone_map)
        for bname, q in local_rot.items():
            pb = bones[bname]
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bname)
        bones["Pelvis"].location = root_loc
        bones["Pelvis"].keyframe_insert(data_path="location", frame=frame, group="Pelvis")
    return act, frames


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip-dir", type=Path, default=ROOT / "Tools/work/unity_clips")
    ap.add_argument("--rest", type=Path, default=ROOT / "Tools/work/unity_clips/unity_rest.json")
    ap.add_argument("--out", type=Path, default=ROOT / "Tools/work/retarget_samples.blend")
    ap.add_argument("--in-place", action="store_true", default=True)
    ap.add_argument("--root-motion", dest="in_place", action="store_false")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    rest = json.loads(args.rest.read_text(encoding="utf8"))
    arm_obj = bpy.data.objects[ARMATURE_NAME]
    scene = bpy.context.scene
    scene.render.fps = int(FPS)
    bone_map = bone_map_for(arm_obj)
    print("rig:", bpy.data.filepath, "bones:", len(arm_obj.pose.bones),
          "mapped:", len(bone_map))

    # Clear existing action so keyframes land in our new Actions only.
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None

    clips = sorted(args.clip_dir.glob("*.json"))
    clips = [c for c in clips if c.stem != "unity_rest"]
    created = []
    for path in clips:
        clip = json.loads(path.read_text(encoding="utf8"))
        if "compressedRotations" not in clip:
            continue
        parts = path.stem.split("__")
        action_name = "INSIDE_" + clip["name"] + "_" + parts[2] if len(parts) > 2 else "INSIDE_" + clip["name"]
        act, frames = build_action(arm_obj, clip, rest, action_name, args.in_place, bone_map)
        created.append((action_name, len(frames)))
        print(f"baked {action_name}: {len(frames)} frames @ {FPS:.0f}fps")

    # Leave the RunA action active on the armature for immediate inspection.
    active = next((a for a, _ in created if "RunA" in a), created[0][0])
    act = bpy.data.actions[active]
    arm_obj.animation_data.action = act
    if act.slots:
        arm_obj.animation_data.action_slot = act.slots[0]
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    scene.frame_start = 0
    scene.frame_end = 30
    scene.frame_set(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out))
    print("saved", args.out, "actions:", [a for a, _ in created])


if __name__ == "__main__":
    main()

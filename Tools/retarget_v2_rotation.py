"""Strict local-rotation retargeting: Unity INSIDE -> inside_boy_v2.

THE key fact that broke every earlier attempt:
  Unity skeleton bones point along local +Z, while inside_boy_v2 bones point
  along local +Y.  Copying Unity world/local rotations directly therefore
  twists every bone by 90 degrees relative to its own axis, which is why
  every action looked distorted no matter how much smoothing or IK was added.

Correct formulation (per paired bone b <- u):
  q_u_local(t) = absolute local rotation from the AnimationClip curves
  q_u_rest     = absolute local rotation from rest.json
  Delta_u(t)   = q_u_rest^-1 @ q_u_local(t)      # rotation in Unity bone frame (+Z)
  C            = rotation_difference(+Z, +Y)      # Unity bone frame -> v2 bone frame
  q_v_local(t) = q_v_rest[b] @ (C @ Delta_u(t) @ C^-1)

Properties:
  - At rest (Delta_u = I) the v2 rig is exactly at rest.
  - Bone axes match the source exactly (C maps +Z to +Y).
  - Twist around the bone axis is preserved (conjugation), no IK guesswork,
    no positional drift, no smoothing distortion.

Pairing follows the parent-child hierarchy one-to-one:
  Pelvis<-Root, Spine<-SpineA, Chest<-SpineB, Neck<-SpineC, Head<-Neck,
  Clavicle.*<-*Clavicle, UpperArm.*<-*Arm, Forearm.*<-*Elbow, Hand.*<-*Wrist,
  Thigh.*<-*Hip, Shin.*<-*Knee, Toe.*<-*Ankle
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))
import retarget_unity_clips as base
import retarget_v2_direction as dr

FPS = 30.0
ARMATURE_NAME = "InsideBoy_Armature"

BONE_PAIR = {
    "Pelvis":      "Root",
    "Spine":       "SpineA",
    "Chest":       "SpineB",
    "Neck":        "SpineC",
    "Head":        "Neck",
    "Clavicle.L":  "LeftClavicle",
    "UpperArm.L":  "LeftArm",
    "Forearm.L":   "LeftElbow",
    "Hand.L":      "LeftWrist",
    "Clavicle.R":  "RightClavicle",
    "UpperArm.R":  "RightArm",
    "Forearm.R":   "RightElbow",
    "Hand.R":      "RightWrist",
    "Thigh.L":     "LeftHip",
    "Shin.L":      "LeftKnee",
    "Toe.L":       "LeftAnkle",
    "Thigh.R":     "RightHip",
    "Shin.R":      "RightKnee",
    "Toe.R":       "RightAnkle",
}

ORDER_V2 = [
    "Pelvis", "Spine", "Chest", "Neck", "Head",
    "Clavicle.L", "UpperArm.L", "Forearm.L", "Hand.L",
    "Clavicle.R", "UpperArm.R", "Forearm.R", "Hand.R",
    "Thigh.L", "Shin.L", "Toe.L",
    "Thigh.R", "Shin.R", "Toe.R",
]

# Unity bone local axis (+Z) -> v2 bone local axis (+Y).
C_AXIS = Vector((0, 0, 1)).rotation_difference(Vector((0, 1, 0)))


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class RotationRetargeter:
    def __init__(self, arm_obj, rest: dict, root_scale: float | None = None):
        self.arm = arm_obj
        self.bones = arm_obj.pose.bones
        self.rest = rest
        # v2 rest local rotation relative to parent bone (identity for all
        # connected bones here, but computed generically).
        self.q_v_rest = {}
        for b in ORDER_V2:
            m = self.bones[b].bone.matrix_local
            par = self.bones[b].parent
            if par:
                pm = par.bone.matrix_local
                self.q_v_rest[b] = (pm.to_quaternion().inverted()
                                    @ m.to_quaternion()).normalized()
            else:
                self.q_v_rest[b] = m.to_quaternion().normalized()
        self.q_u_rest = {
            u: base.q_from_unity(rest[u]["rot"]).normalized()
            for u in BONE_PAIR.values()
        }
        self.pelvis_rest = arm_obj.matrix_world @ self.bones["Pelvis"].bone.head_local
        self.root_scale = root_scale
        u_rest_world = dr.unity_world(rest, {}, {}, 0.0)
        self.u_rest_root = u_rest_world["Root"][1].copy()
        if self.root_scale is None:
            v2_leg = self.bones["Thigh.L"].bone.length + self.bones["Shin.L"].bone.length
            u_leg = ((u_rest_world["LeftKnee"][1] - u_rest_world["LeftHip"][1]).length
                     + (u_rest_world["LeftAnkle"][1] - u_rest_world["LeftKnee"][1]).length)
            self.root_scale = v2_leg / u_leg if u_leg > 1e-6 else 1.0

        print(f"rotation rig: global +Z->+Y C_AXIS, root_scale={self.root_scale:.3f}")

    def set_clip(self, rot_keys: dict):
        """Use the first frame of the clip as the root-position zero point."""
        u0 = base.unity_world(self.rest, rot_keys, {}, 0.0, False, use_rest_rot=False)
        self.clip_root0 = u0["Root"][1].copy() if "Root" in u0 else self.u_rest_root

    def frame_pose(self, rot_keys: dict, pos_keys: dict, t: float):
        """Return ({bone: local_quat}, pelvis_local_location) at time t."""
        local = {}
        for b, u in BONE_PAIR.items():
            q_u_pose = base.q_from_unity(
                base.eval_keys(rot_keys.get(u, []), t, 4, is_quat=True)).normalized()
            delta_u = (self.q_u_rest[u].inverted() @ q_u_pose).normalized()
            # q_v_rest[b] is already the rest local rotation; the animation
            # delta must be conjugated by the global +Z->+Y axis alignment.
            local[b] = (C_AXIS @ delta_u @ C_AXIS.inverted()).normalized()
        for pb in self.bones:
            if pb.name not in local:
                local[pb.name] = Quaternion()

        root_delta = Vector((0, 0, 0))
        if "Root" in pos_keys:
            pr = base.eval_keys(pos_keys["Root"], t, 3)
            root_delta = (base.v_from_unity(pr) - base.v_from_unity(
                pos_keys["Root"][0]["v"])) * self.root_scale
        pelvis_loc = self.q_v_rest["Pelvis"].inverted() @ root_delta
        return local, pelvis_loc


def build_action(rt: RotationRetargeter, clip: dict, action_name: str,
                 pre_frames: int, post_frames: int, root_motion: bool):
    rot_keys = base.clip_rotations(clip)
    pos_keys = base.clip_positions(clip)
    rt.set_clip(rot_keys)
    duration = max((k["t"] for ks in rot_keys.values() for k in ks), default=0.0)
    n = int(math.ceil(duration * FPS)) + 1
    times = [min(i / FPS, duration) for i in range(n)]

    rots = {b: [] for b in ORDER_V2}
    locs = []
    for t in times:
        local, pelvis_loc = rt.frame_pose(rot_keys, pos_keys, t)
        for b in ORDER_V2:
            rots[b].append(local[b])
        locs.append(pelvis_loc if root_motion else Vector((0, 0, 0)))

    w_pre = [smoothstep((i + 1) / pre_frames) for i in range(pre_frames)] if pre_frames else []
    w_post = [1.0 - smoothstep((i + 1) / post_frames) for i in range(post_frames)] if post_frames else []
    weights = w_pre + [1.0] * n + w_post
    arm = rt.arm
    act = bpy.data.actions.new(action_name)
    act.use_fake_user = True
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    for i, w in enumerate(weights):
        src = min(max(i - pre_frames, 0), n - 1)
        for b in ORDER_V2:
            q = rots[b][src]
            if w < 1.0:
                if q.dot(Quaternion()) < 0:
                    q = -q
                q = Quaternion().slerp(q, w)
            arm.pose.bones[b].rotation_quaternion = q
            arm.pose.bones[b].keyframe_insert(data_path="rotation_quaternion", frame=i, group=b)
        arm.pose.bones["Pelvis"].location = locs[src] * w
        arm.pose.bones["Pelvis"].keyframe_insert(data_path="location", frame=i, group="Pelvis")
    return act, len(weights)


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pre-frames", type=int, default=0)
    ap.add_argument("--post-frames", type=int, default=0)
    ap.add_argument("--root-scale", type=float, default=None)
    ap.add_argument("--in-place", action="store_true", default=False)
    args = ap.parse_args(argv)

    rest = json.loads((ROOT / "Tools/work/unity_clips/unity_rest.json").read_text(encoding="utf8"))
    arm = bpy.data.objects[ARMATURE_NAME]
    bpy.context.scene.render.fps = int(FPS)
    if arm.animation_data:
        arm.animation_data.action = None
    rt = RotationRetargeter(arm, rest, args.root_scale)

    clips = sorted(p for p in args.clip_dir.glob("*.json") if p.stem != "unity_rest")
    created = []
    for path in clips:
        clip = json.loads(path.read_text(encoding="utf8"))
        if "compressedRotations" not in clip:
            continue
        parts = path.stem.split("__")
        name = "INSIDE_" + clip["name"] + "_" + parts[2] if len(parts) > 2 else "INSIDE_" + clip["name"]
        act, total = build_action(rt, clip, name, args.pre_frames, args.post_frames, not args.in_place)
        created.append((name, total))
        print(f"baked {name}: {total} frames @ {FPS:.0f}fps")

    active = next((a for a, _ in created if "RunB" in a), created[0][0])
    act = bpy.data.actions[active]
    arm.animation_data.action = act
    if act.slots:
        arm.animation_data.action_slot = act.slots[0]
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = 60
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

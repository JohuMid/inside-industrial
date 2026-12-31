"""Direction-based INSIDE (Unity 5.0.4) -> inside_boy_v2.blend retargeter.

Why not delta-rotation retargeting (retarget_unity_clips.py)?
  inside_boy_v2 has different limb proportions (~0.71x torso, ~0.73x arms,
  ~0.87x legs vs the Unity protagonist) and merges Unity's LeftAnkle+LeftBall
  into one Toe.L bone.  Applying Unity world rotation deltas to v2's rest
  orientation therefore produces distorted hand/foot trajectories (20-40 cm
  per-frame jumps, foot sliding, start-of-clip snaps).

This retargeter instead transfers per-segment *directions*:
  1. Decode Unity world joint positions U[bone](t) from the AnimationClip curves.
  2. For each mapped segment (Unity p->c  <->  v2 bp->bc), compute the rest
     alignment A = rotation_difference(U_rest_dir, V_rest_dir).
  3. Desired v2 world orientation = A @ (U_rest_dir -> U_dir(t)) @ V_rest_world,
     i.e. v2 bones point along Unity's bone directions, but keep v2 bone lengths.
  4. Pelvis receives scaled Unity root motion; short clavicles use rotation delta.
  5. Pre-roll frames smoothly blend rest -> clip[0]; post-roll optionally blends
     back to rest.  Per-frame quaternion spikes (>90 deg) are smoothed.

Run with Blender:
    "D:/Software/Blender 5.2/blender.exe" --background \
        Assets/Characters/InsideBoy/inside_boy_v2.blend \
        --python Tools/retarget_v2_direction.py -- \
        --clip-dir Tools/work/unity_clips_spot \
        --out Tools/work/retarget_spot_v2_dir.blend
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

FPS = 30.0
ARMATURE_NAME = "InsideBoy_Armature"

# (Unity parent, Unity child) -> v2 pose bone.  Direction is taken from
# U[child] - U[parent] and mapped onto V[bone] - V[bone.parent].
# Clavicles are short and use rotation delta instead (see ROT_BONES).
SEGMENT_MAP = {
    "Spine":       ("SpineA", "SpineB"),
    "Chest":       ("SpineB", "SpineC"),
    "Neck":        ("SpineC", "Neck"),
    "Head":        ("Neck", "Head"),
    "UpperArm.L":  ("LeftArm", "LeftElbow"),
    "Forearm.L":   ("LeftElbow", "LeftWrist"),
    "Hand.L":      ("LeftWrist", "LeftHand"),
    "UpperArm.R":  ("RightArm", "RightElbow"),
    "Forearm.R":   ("RightElbow", "RightWrist"),
    "Hand.R":      ("RightWrist", "RightHand"),
    "Thigh.L":     ("LeftHip", "LeftKnee"),
    "Shin.L":      ("LeftKnee", "LeftAnkle"),
    "Toe.L":       ("LeftAnkle", "LeftBall"),
    "Thigh.R":     ("RightHip", "RightKnee"),
    "Shin.R":      ("RightKnee", "RightAnkle"),
    "Toe.R":       ("RightAnkle", "RightBall"),
}
ROT_BONES = {
    "Pelvis": "Root",
    "Clavicle.L": "LeftClavicle",
    "Clavicle.R": "RightClavicle",
}
ALL_BONES = set(SEGMENT_MAP) | set(ROT_BONES)
SECONDARY = (
    "SleeveCuff.L", "SleeveCuff.R", "PantsCuff.L", "PantsCuff.R",
    "Hem.Front", "Hem.Back", "Hem.Left", "Hem.Right",
)


def unity_rest_positions(rest: dict) -> dict[str, list[dict]]:
    return {nm: [{"t": 0.0, "v": rest[nm]["pos"]}]
            for nm in base.ORDER if nm in rest and "pos" in rest[nm]}


def unity_world(rest: dict, rot_keys: dict, pos_keys: dict, t: float):
    """Return {short_name: (world_quat_blender, world_pos_blender)} at time t.

    Unlike base.unity_world, missing rotation curves fall back to the rest
    rotation instead of identity, and missing position curves use rest pos.
    """
    rest_pos = unity_rest_positions(rest)
    pk = {**rest_pos, **pos_keys}
    world = {}
    for nm in base.ORDER:
        if nm not in rest and nm not in rot_keys:
            continue
        p = base.PARENT_OF.get(nm)
        pq, pp = world[p] if p else (Quaternion(), Vector())
        if nm in rot_keys:
            local_q = base.q_from_unity(base.eval_keys(rot_keys[nm], t, 4, is_quat=True))
        elif nm in rest:
            local_q = base.q_from_unity(rest[nm]["rot"])
        else:
            local_q = Quaternion()
        wq = (pq @ local_q).normalized()
        if nm == "Root" and "Root" in pos_keys:
            local_p = base.v_from_unity(base.eval_keys(pos_keys["Root"], t, 3))
        else:
            keys = pk.get(nm) or [{"t": 0, "v": [0, 0, 0]}]
            local_p = base.v_from_unity(keys[0]["v"])
        world[nm] = (wq, pp + (pq @ local_p))
    return world


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def q_slerp(a: Quaternion, b: Quaternion, t: float) -> Quaternion:
    if a.dot(b) < 0:
        b = -b
    return a.slerp(b, t)


def angle_deg(a: Quaternion, b: Quaternion) -> float:
    return math.degrees(2 * math.acos(min(1.0, abs(a.dot(b)))))


class DirectionRetargeter:
    def __init__(self, arm_obj, rest: dict, root_scale: float = 0.9):
        self.arm = arm_obj
        self.rest = rest
        self.root_scale = root_scale
        self.bones = arm_obj.pose.bones
        self.rest_world = {
            pb.name: (arm_obj.matrix_world @ pb.bone.matrix_local).to_quaternion()
            for pb in self.bones
        }
        self.rest_pos = {
            pb.name: arm_obj.matrix_world @ pb.bone.head_local for pb in self.bones
        }
        self.u_rest = unity_world(rest, {}, {}, 0.0)

        # Per-segment rest alignment: maps Unity rest direction -> v2 rest direction.
        self.align = {}
        self.v_rest_dir = {}
        for bname, (up, uc) in SEGMENT_MAP.items():
            bp = self.bones[bname].parent.name
            u0 = (self.u_rest[uc][1] - self.u_rest[up][1]).normalized()
            v0 = (self.rest_pos[bname] - self.rest_pos[bp]).normalized()
            self.align[bname] = u0.rotation_difference(v0)
            self.v_rest_dir[bname] = v0
        self.rest_root_pos = self.u_rest["Root"][1]
        self.clip_root0 = self.rest_root_pos

    def set_clip(self, rot_keys: dict, pos_keys: dict):
        """Anchor root motion to this clip's own first-frame root position.

        INSIDE clips are authored in different level-space locations, so using
        unity_rest.json's Root as origin would inject metres of bogus travel.
        """
        u0 = unity_world(self.rest, rot_keys, pos_keys, 0.0)
        self.clip_root0 = u0["Root"][1] if "Root" in u0 else self.rest_root_pos

    def frame_pose(self, rot_keys: dict, pos_keys: dict, t: float):
        """Return ({bone: local_quat}, pelvis_local_location) at Unity time t."""
        u = unity_world(self.rest, rot_keys, pos_keys, t)

        # Rest-pose delta for the root and short clavicles.
        delta = {nm: (u[nm][0] @ self.u_rest[nm][0].inverted()).normalized()
                 for nm in ("Root", "LeftClavicle", "RightClavicle")
                 if nm in u and nm in self.u_rest}

        desired_world = {}
        for bname, uname in ROT_BONES.items():
            if uname in delta:
                desired_world[bname] = (delta[uname] @ self.rest_world[bname]).normalized()
        for bname, (up, uc) in SEGMENT_MAP.items():
            if up not in u or uc not in u:
                continue
            u_dir = (u[uc][1] - u[up][1])
            if u_dir.length < 1e-6:
                continue
            # Map Unity world bone direction into v2 rest direction frame.
            v_dir = (self.align[bname] @ u_dir.normalized()).normalized()
            q_dir = self.v_rest_dir[bname].rotation_difference(v_dir)
            desired_world[bname] = (q_dir @ self.rest_world[bname]).normalized()

        local_rot = {}
        for pb in self.bones:
            bname = pb.name
            if bname in SECONDARY or bname not in ALL_BONES:
                local_rot[bname] = Quaternion()
                continue
            parent = pb.parent
            if parent:
                par_world = desired_world.get(parent.name, self.rest_world[parent.name])
                pre = (par_world @ self.rest_world[parent.name].inverted()
                       @ self.rest_world[bname]).normalized()
            else:
                pre = self.rest_world[bname]
            local_rot[bname] = (pre.inverted() @ desired_world[bname]).normalized()

        # Scaled root motion, expressed in Pelvis rest local frame.
        root_loc = Vector((0, 0, 0))
        if "Root" in u:
            d = (u["Root"][1] - self.clip_root0) * self.root_scale
            pelvis = self.bones["Pelvis"]
            root_rest = self.arm.matrix_world @ pelvis.bone.matrix_local
            root_loc = root_rest.to_3x3().inverted() @ d
        return local_rot, root_loc


def smooth_spikes(seq: list[Quaternion], threshold: float = 90.0) -> list[Quaternion]:
    """Replace isolated quaternion flips with a slerp of neighbouring frames."""
    out = list(seq)
    for i in range(1, len(out) - 1):
        if angle_deg(out[i], out[i - 1]) > threshold and angle_deg(out[i], out[i + 1]) > threshold:
            out[i] = q_slerp(out[i - 1], out[i + 1], 0.5)
    return out


def gaussian_smooth_quats(seq: list[Quaternion], radius: int = 2,
                          passes: int = 2) -> list[Quaternion]:
    """Symmetric Gaussian quaternion averaging (sign-aligned)."""
    if radius <= 0 or passes <= 0 or len(seq) < 3:
        return list(seq)
    cur = list(seq)
    sigma = max(0.6, radius * 0.6)
    for _ in range(passes):
        nxt = []
        for i in range(len(cur)):
            acc = [0.0, 0.0, 0.0, 0.0]
            wsum = 0.0
            for j in range(max(0, i - radius), min(len(cur), i + radius + 1)):
                w = math.exp(-0.5 * ((i - j) / sigma) ** 2)
                q = cur[j].copy()
                if sum(q[k] * acc[k] for k in range(4)) < 0:
                    q.negate()
                for k in range(4):
                    acc[k] += q[k] * w
                wsum += w
            nxt.append(Quaternion(tuple(v / wsum for v in acc)).normalized())
        cur = nxt
    return cur


def gaussian_smooth_vectors(seq: list[Vector], radius: int = 2,
                            passes: int = 2) -> list[Vector]:
    if radius <= 0 or passes <= 0 or len(seq) < 3:
        return list(seq)
    cur = list(seq)
    sigma = max(0.6, radius * 0.6)
    for _ in range(passes):
        nxt = []
        for i in range(len(cur)):
            acc = Vector((0, 0, 0))
            wsum = 0.0
            for j in range(max(0, i - radius), min(len(cur), i + radius + 1)):
                w = math.exp(-0.5 * ((i - j) / sigma) ** 2)
                acc += cur[j] * w
                wsum += w
            nxt.append(acc / wsum)
        cur = nxt
    return cur


def build_action(rt: DirectionRetargeter, clip: dict, action_name: str,
                 pre_frames: int, post_frames: int, root_motion: bool,
                 smooth_radius: int, smooth_passes: int):
    rot_keys = base.clip_rotations(clip)
    pos_keys = base.clip_positions(clip)
    rt.set_clip(rot_keys, pos_keys)
    duration = max((k["t"] for ks in rot_keys.values() for k in ks), default=0.0)
    n = int(math.ceil(duration * FPS)) + 1
    times = [min(t / FPS, duration) for t in range(n)]

    # Sample all frames first so spike smoothing can see neighbours.
    rots = {b: [] for b in ALL_BONES}
    locs = []
    for t in times:
        local_rot, root_loc = rt.frame_pose(rot_keys, pos_keys, t)
        for b in ALL_BONES:
            rots[b].append(local_rot[b])
        locs.append(root_loc if root_motion else Vector((0, 0, 0)))
    for b in ALL_BONES:
        rots[b] = smooth_spikes(rots[b])
        rots[b] = gaussian_smooth_quats(rots[b], smooth_radius, smooth_passes)
    if root_motion:
        locs = gaussian_smooth_vectors(locs, smooth_radius, smooth_passes)

    # Optional pre-roll (rest -> clip[0]) and post-roll (clip[-1] -> rest).
    prepend = [smoothstep((i + 1) / pre_frames) for i in range(pre_frames)] if pre_frames else []
    append = [1.0 - smoothstep((i + 1) / post_frames) for i in range(post_frames)] if post_frames else []
    weights = prepend + [1.0] * n + append
    # Pre-roll blends rest -> clip[0] and post-roll blends clip[-1] -> rest.
    bone_seqs = {b: [rots[b][0]] * pre_frames + rots[b] + [rots[b][-1]] * post_frames
                 for b in ALL_BONES}
    loc_seqs = [locs[0]] * pre_frames + locs + [locs[-1]] * post_frames

    arm = rt.arm
    act = bpy.data.actions.new(action_name)
    act.use_fake_user = True
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act
    if act.slots:
        arm.animation_data.action_slot = act.slots[0]
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"

    total = len(weights)
    for fr in range(total):
        w = weights[fr]
        for b in ALL_BONES:
            q = q_slerp(Quaternion(), bone_seqs[b][fr], w)
            pb = arm.pose.bones[b]
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=fr, group=b)
        arm.pose.bones["Pelvis"].location = loc_seqs[fr] * w
        arm.pose.bones["Pelvis"].keyframe_insert(data_path="location", frame=fr, group="Pelvis")
    return act, total


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip-dir", type=Path, default=ROOT / "Tools/work/unity_clips_spot")
    ap.add_argument("--rest", type=Path, default=ROOT / "Tools/work/unity_clips/unity_rest.json")
    ap.add_argument("--out", type=Path, default=ROOT / "Tools/work/retarget_spot_v2_dir.blend")
    ap.add_argument("--pre-frames", type=int, default=8)
    ap.add_argument("--post-frames", type=int, default=0)
    ap.add_argument("--root-scale", type=float, default=0.9)
    ap.add_argument("--smooth-radius", type=int, default=2)
    ap.add_argument("--smooth-passes", type=int, default=2)
    ap.add_argument("--in-place", action="store_true", default=False)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    rest = json.loads(args.rest.read_text(encoding="utf8"))
    arm_obj = bpy.data.objects[ARMATURE_NAME]
    scene = bpy.context.scene
    scene.render.fps = int(FPS)
    rt = DirectionRetargeter(arm_obj, rest, args.root_scale)
    print("direction rig:", bpy.data.filepath, "segments:", len(SEGMENT_MAP),
          "rot_bones:", len(ROT_BONES), "root_motion:", not args.in_place)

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
        act, total = build_action(rt, clip, action_name, args.pre_frames,
                                  args.post_frames, not args.in_place,
                                  args.smooth_radius, args.smooth_passes)
        created.append((action_name, total))
        print(f"baked {action_name}: {total} frames @ {FPS:.0f}fps")

    active = next((a for a, _ in created if "RunB" in a), created[0][0])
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
    print("saved", args.out, "actions:", len(created))


if __name__ == "__main__":
    main()

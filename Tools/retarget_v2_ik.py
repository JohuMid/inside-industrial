"""Position-constrained INSIDE (Unity 5.0.4) -> inside_boy_v2 retargeter.

Why this replaces retarget_v2_direction.py:
  v2 and the Unity protagonist have *non-uniform* limb proportions
  (arm ~0.72x, leg ~0.87x, torso ~0.67x, head ~2.76x) and the old segment map
  was shifted by one spine joint.  Pure direction/FK transfer therefore keeps
  bone orientations plausible while every joint position drifts 15-31 cm away
  from the source trajectory and wobbles as the pose changes.

This retargeter constrains *positions* instead:
  1. Decode Unity world joint positions U[name](t).
  2. Map each limb's target into v2's reachable workspace by scaling the
     Unity chain-relative offset with (v2 chain length / Unity chain length).
     This makes the wrist/ankle target reachability exact, with no bone stretch.
  3. Solve analytic 2-bone IK from the actual v2 shoulder/hip (computed by FK
     from the corrected spine chain) to the scaled wrist/ankle target, using
     the scaled Unity elbow/knee as the pole vector.
  4. Gaussian-smooth the target trajectories and rotations in time so isolated
     FSM keyframe spikes do not become visible pops.

Run with Blender:
    "D:/Software/Blender 5.2/blender.exe" --background \
        Assets/Characters/InsideBoy/inside_boy_v2.blend \
        --python Tools/retarget_v2_ik.py -- \
        --clip-dir Tools/work/unity_clips_spot \
        --out Tools/work/retarget_spot_v2_ik.blend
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

# Corrected spine correspondence (the old map was shifted by one joint).
TORSO_SEGS = {
    "Spine": ("Root", "SpineA"),
    "Chest": ("SpineA", "SpineB"),
    "Neck":  ("SpineB", "SpineC"),
    "Head":  ("Neck", "Head"),
}
TORSO_BONES = ("Pelvis", "Spine", "Chest", "Neck", "Head")

# Limb chains: Unity (root, mid, end) -> v2 (upper, lower, end bone)
LIMBS = {
    "L.Arm":  dict(u=("LeftArm", "LeftElbow", "LeftWrist"),
                   v=("UpperArm.L", "Forearm.L", "Hand.L"),
                   end_u=("LeftWrist", "LeftHand")),
    "R.Arm":  dict(u=("RightArm", "RightElbow", "RightWrist"),
                   v=("UpperArm.R", "Forearm.R", "Hand.R"),
                   end_u=("RightWrist", "RightHand")),
    "L.Leg":  dict(u=("LeftHip", "LeftKnee", "LeftAnkle"),
                   v=("Thigh.L", "Shin.L", "Toe.L"),
                   end_u=("LeftAnkle", "LeftBall")),
    "R.Leg":  dict(u=("RightHip", "RightKnee", "RightAnkle"),
                   v=("Thigh.R", "Shin.R", "Toe.R"),
                   end_u=("RightAnkle", "RightBall")),
}
SECONDARY = dr.SECONDARY
ALL_BONES = set(TORSO_BONES) | {"Clavicle.L", "Clavicle.R"} | {
    b for ch in LIMBS.values() for b in ch["v"]
}


def solve_two_bone_ik(start: Vector, target: Vector, pole: Vector,
                      l1: float, l2: float,
                      fallback_pole: Vector | None = None) -> tuple[Vector, Vector, Vector]:
    """Return (upper_dir, lower_dir, pole_dir) satisfying the 2-bone chain.

    When the limb is nearly straight, (pole - start) projected onto the plane
    perpendicular to the target axis is ~0 and the bend plane flips arbitrarily
    between frames.  A carried-over fallback pole keeps the bend continuous.
    """
    delta = target - start
    d = delta.length
    if d < 1e-6:
        axis = Vector((0, 0, -1))
        d = 1e-6
    else:
        axis = delta / d
    d_clamped = max(abs(l1 - l2) + 1e-4, min(l1 + l2 - 1e-4, d))
    pole_vec = pole - start
    pole_dir = pole_vec - axis * pole_vec.dot(axis)
    if pole_dir.length < 0.035 and fallback_pole is not None:
        alt = fallback_pole - axis * fallback_pole.dot(axis)
        if alt.length > 1e-5:
            pole_dir = alt
    if pole_dir.length < 1e-5:
        pole_dir = axis.orthogonal()
    pole_dir.normalize()
    cos_a = (l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2 * l1 * d_clamped)
    cos_a = max(-1.0, min(1.0, cos_a))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    elbow = start + axis * (l1 * cos_a) + pole_dir * (l1 * sin_a)
    end = start + axis * d_clamped
    u_dir = (elbow - start).normalized()
    l_dir = (end - elbow).normalized()
    return u_dir, l_dir, pole_dir


class IKRetargeter:
    def __init__(self, arm_obj, rest: dict, root_scale: float | None = None):
        self.arm = arm_obj
        self.rest = rest
        self.bones = arm_obj.pose.bones
        self.u_rest = dr.unity_world(rest, {}, {}, 0.0)
        self.rest_world = {
            pb.name: (arm_obj.matrix_world @ pb.bone.matrix_local).to_quaternion()
            for pb in self.bones
        }
        self.rest_pos = {
            pb.name: arm_obj.matrix_world @ pb.bone.head_local for pb in self.bones
        }
        # Bone axis is head -> tail (local +Y), NOT parent.head -> bone.head.
        # Confusing the two tilts UpperArm (~90 deg) and Thigh (~60 deg) and
        # drags the whole limb chain off target.
        self.rest_dir = {
            pb.name: ((arm_obj.matrix_world @ pb.bone.tail_local) - self.rest_pos[pb.name]).normalized()
            for pb in self.bones
        }
        self.align = {}
        for bname, (up, uc) in TORSO_SEGS.items():
            u0 = (self.u_rest[uc][1] - self.u_rest[up][1]).normalized()
            self.align[bname] = u0.rotation_difference(self.rest_dir[bname])
        # Chain ratios and rest-frame alignment, expressed in Unity Root-local
        # space so limb targets stay consistent with the animated Pelvis rotation.
        self.qU0 = self.u_rest["Root"][0]
        self.qV0 = self.rest_world["Pelvis"]
        self.chain_scale = {}
        self.limb_len = {}
        self.limb_align = {}
        for key, ch in LIMBS.items():
            u0, u1, u2 = [self.u_rest[n][1] for n in ch["u"]]
            ul = (u1 - u0).length + (u2 - u1).length
            up, lo, _ = ch["v"]
            vl = self.bones[up].bone.length + self.bones[lo].bone.length
            self.chain_scale[key] = vl / ul
            self.limb_len[key] = (self.bones[up].bone.length, self.bones[lo].bone.length)
            u_dir0 = (self.qU0.inverted() @ (u2 - u0)).normalized()
            v_dir0 = ((arm_obj.matrix_world @ self.bones[lo].bone.tail_local)
                      - self.rest_pos[up]).normalized()
            self.limb_align[key] = u_dir0.rotation_difference(v_dir0)
        # End-effector (hand / toe) rest alignment.
        self.end_align = {}
        for key, ch in LIMBS.items():
            eu0, eu1 = ch["end_u"]
            u0 = (self.u_rest[eu1][1] - self.u_rest[eu0][1]).normalized()
            vb = ch["v"][2]
            self.end_align[vb] = u0.rotation_difference(self.rest_dir[vb])
        self.root_scale = (self.chain_scale["L.Leg"] + self.chain_scale["R.Leg"]) / 2 \
            if root_scale is None else root_scale
        self.clip_root0 = self.u_rest["Root"][1]
        self.pelvis_rest = self.rest_pos["Pelvis"]
        # Persistent bend plane per limb, reset at the start of each clip.
        self.last_pole = {}
        self.fallback_pole = {
            "L.Arm": Vector((-1, 0.4, 0)).normalized(),
            "R.Arm": Vector((-1, -0.4, 0)).normalized(),
            "L.Leg": Vector((1, 0, 0)),
            "R.Leg": Vector((1, 0, 0)),
        }
        print(f"ik rig: arm={self.chain_scale['L.Arm']:.3f} "
              f"leg={self.chain_scale['L.Leg']:.3f} root={self.root_scale:.3f}")

    def set_clip(self, rot_keys: dict, pos_keys: dict):
        u0 = dr.unity_world(self.rest, rot_keys, pos_keys, 0.0)
        self.clip_root0 = u0["Root"][1] if "Root" in u0 else self.u_rest["Root"][1]
        self.last_pole = {}

    def sample_frames(self, rot_keys: dict, pos_keys: dict, times: list[float],
                      smooth_radius: int, smooth_passes: int,
                      smooth_rot_passes: int = 1):
        """Sample smoothed Unity joint positions + root deltas for all frames."""
        names = set()
        for ch in LIMBS.values():
            names.update(ch["u"])
            names.update(ch["end_u"])
        for up, uc in TORSO_SEGS.values():
            names.update((up, uc))
        names.update(("Root", "LeftClavicle", "RightClavicle"))
        seqs = {nm: [] for nm in names}
        roots = []
        root_rots = []
        for t in times:
            u = dr.unity_world(self.rest, rot_keys, pos_keys, t)
            for nm in seqs:
                seqs[nm].append(u[nm][1].copy() if nm in u else self.u_rest[nm][1].copy())
            roots.append((u["Root"][1] - self.clip_root0) * self.root_scale)
            root_rots.append(u["Root"][0].copy() if "Root" in u else self.u_rest["Root"][0].copy())
        for nm in seqs:
            seqs[nm] = dr.gaussian_smooth_vectors(seqs[nm], smooth_radius, smooth_passes)
        roots = dr.gaussian_smooth_vectors(roots, smooth_radius, smooth_passes)
        root_rots = dr.gaussian_smooth_quats(root_rots, smooth_radius, smooth_rot_passes)
        return seqs, roots, root_rots

    def dir_to_world(self, bname: str, v_dir: Vector, align: Quaternion) -> Quaternion:
        v_dir = (align @ v_dir.normalized()).normalized()
        return (self.rest_dir[bname].rotation_difference(v_dir)
                @ self.rest_world[bname]).normalized()

    def frame_pose(self, U: dict[str, Vector], root_delta: Vector,
                   root_rot: Quaternion | None = None):
        """Compute ({bone: local_quat}, pelvis_local_location) for one frame."""
        desired = {}
        # Unity's Root carries the whole-body lean/twist (170-610 deg per clip).
        # Resetting it to rest removed the torso motion entirely.
        if root_rot is None:
            desired["Pelvis"] = self.rest_world["Pelvis"]
        else:
            dq = (root_rot @ self.u_rest["Root"][0].inverted()).normalized()
            desired["Pelvis"] = (dq @ self.rest_world["Pelvis"]).normalized()

        # Spine chain: align each v2 segment to its corrected Unity counterpart.
        for bname, (up, uc) in TORSO_SEGS.items():
            d = U[uc] - U[up]
            if d.length > 1e-6:
                desired[bname] = self.dir_to_world(bname, d, self.align[bname])
            else:
                desired[bname] = self.rest_world[bname]

        # Top-down FK: compute actual joint head positions using v2 bone lengths.
        head = {"Pelvis": self.pelvis_rest + root_delta}
        order = ["Spine", "Chest", "Neck", "Head",
                 "Clavicle.L", "Clavicle.R",
                 "UpperArm.L", "UpperArm.R", "Thigh.L", "Thigh.R"]
        for bname in order:
            pb = self.bones[bname]
            par = pb.parent.name
            pw = desired.get(par, self.rest_world[par])
            off = self.rest_world[par].inverted() @ (self.rest_pos[bname] - self.rest_pos[par])
            head[bname] = head[par] + pw @ off
            if bname not in desired:
                desired[bname] = self.rest_world[bname]

        # Clavicles: point toward Unity's shoulder offset from spine.
        for side, uc in (("L", "LeftArm"), ("R", "RightArm")):
            bname = "Clavicle." + side
            par = self.bones[bname].parent.name  # Chest
            u_dir = U[uc] - U["SpineC"]
            if u_dir.length > 1e-6:
                desired[bname] = self.dir_to_world(bname, u_dir, Quaternion())

        # Limb IK: shoulder/hip -> scaled wrist/ankle target, elbow/knee pole.
        # Unity chain offsets are mapped into Unity Root-local space, aligned to
        # v2 rest, then rotated by the same pelvis delta as the v2 shoulder/hip.
        delta_root = desired["Pelvis"] @ self.qV0.inverted()
        for key, ch in LIMBS.items():
            up_name, lo_name, end_name = ch["v"]
            u0, u1, u2 = [U[n] for n in ch["u"]]
            s = self.chain_scale[key]
            l1, l2 = self.limb_len[key]
            start = head[up_name]
            a_end = self.limb_align[key] @ (self.qU0.inverted() @ (u2 - u0)) * s
            a_mid = self.limb_align[key] @ (self.qU0.inverted() @ (u1 - u0)) * s
            target = start + delta_root @ a_end
            pole = start + delta_root @ a_mid
            prev = self.last_pole.get(key)
            if prev is None:
                prev = self.fallback_pole[key]
            u_dir, l_dir, bend = solve_two_bone_ik(start, target, pole, l1, l2, prev)
            self.last_pole[key] = bend
            desired[up_name] = self.dir_to_world(up_name, u_dir, Quaternion())
            desired[lo_name] = self.dir_to_world(lo_name, l_dir, Quaternion())
            eu0, eu1 = ch["end_u"]
            e_dir = U[eu1] - U[eu0]
            if e_dir.length > 1e-6:
                desired[end_name] = self.dir_to_world(end_name, e_dir,
                                                      self.end_align[end_name])
            else:
                desired[end_name] = self.rest_world[end_name]

        # Convert world orientations to local basis quaternions.
        local_rot = {}
        for bname in ALL_BONES:
            pb = self.bones[bname]
            par = pb.parent
            if par:
                pw = desired.get(par.name, self.rest_world[par.name])
                pre = (pw @ self.rest_world[par.name].inverted()
                       @ self.rest_world[bname]).normalized()
            else:
                pre = self.rest_world[bname]
            local_rot[bname] = (pre.inverted() @ desired[bname]).normalized()

        # Pelvis local location such that world head = pelvis_rest + root_delta.
        root_loc = self.rest_world["Pelvis"].inverted() @ root_delta
        return local_rot, root_loc


def build_action(rt: IKRetargeter, clip: dict, action_name: str,
                 pre_frames: int, post_frames: int, root_motion: bool,
                 smooth_radius: int, smooth_passes: int,
                 smooth_rot_passes: int):
    rot_keys = base.clip_rotations(clip)
    pos_keys = base.clip_positions(clip)
    rt.set_clip(rot_keys, pos_keys)
    duration = max((k["t"] for ks in rot_keys.values() for k in ks), default=0.0)
    n = int(math.ceil(duration * FPS)) + 1
    times = [min(t / FPS, duration) for t in range(n)]

    U, roots, root_rots = rt.sample_frames(rot_keys, pos_keys, times,
                                           smooth_radius, smooth_passes,
                                           smooth_rot_passes)
    if not root_motion:
        roots = [Vector((0, 0, 0))] * len(roots)

    rots = {b: [] for b in ALL_BONES}
    locs = []
    for i, t in enumerate(times):
        frame_u = {nm: seq[i] for nm, seq in U.items()}
        local_rot, root_loc = rt.frame_pose(frame_u, roots[i], root_rots[i])
        for b in ALL_BONES:
            rots[b].append(local_rot[b])
        locs.append(root_loc)
    for b in ALL_BONES:
        rots[b] = dr.smooth_spikes(rots[b])
        if smooth_rot_passes > 0:
            rots[b] = dr.gaussian_smooth_quats(rots[b], smooth_radius, smooth_rot_passes)

    prepend = [dr.smoothstep((i + 1) / pre_frames) for i in range(pre_frames)] if pre_frames else []
    append = [1.0 - dr.smoothstep((i + 1) / post_frames) for i in range(post_frames)] if post_frames else []
    bone_seqs = {b: [rots[b][0]] * pre_frames + rots[b] + [rots[b][-1]] * post_frames
                 for b in ALL_BONES}
    loc_seqs = [locs[0]] * pre_frames + locs + [locs[-1]] * post_frames

    arm = rt.arm
    act = bpy.data.actions.new(action_name)
    act.use_fake_user = True
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    for i in range(pre_frames + n + post_frames):
        fr = i
        for b in ALL_BONES:
            q = dr.q_slerp(Quaternion(), bone_seqs[b][i], prepend[i] if i < pre_frames
                           else (append[i - pre_frames - n] if i >= pre_frames + n else 1.0))
            arm.pose.bones[b].rotation_quaternion = q
            arm.pose.bones[b].keyframe_insert(data_path="rotation_quaternion",
                                              frame=fr, group=b)
        w = (prepend[i] if i < pre_frames else
             (append[i - pre_frames - n] if i >= pre_frames + n else 1.0))
        arm.pose.bones["Pelvis"].location = loc_seqs[i] * w
        arm.pose.bones["Pelvis"].keyframe_insert(data_path="location",
                                                 frame=fr, group="Pelvis")
    return act, pre_frames + n + post_frames


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pre-frames", type=int, default=20)
    ap.add_argument("--post-frames", type=int, default=0)
    ap.add_argument("--root-scale", type=float, default=None)
    ap.add_argument("--smooth-radius", type=int, default=3)
    ap.add_argument("--smooth-passes", type=int, default=3)
    ap.add_argument("--smooth-rot-passes", type=int, default=2)
    ap.add_argument("--in-place", action="store_true", default=False)
    args = ap.parse_args(argv)

    rest = json.loads((ROOT / "Tools/work/unity_clips/unity_rest.json").read_text(encoding="utf8"))
    arm = bpy.data.objects[ARMATURE_NAME]
    bpy.context.scene.render.fps = int(FPS)
    if arm.animation_data:
        arm.animation_data.action = None
    rt = IKRetargeter(arm, rest, args.root_scale)

    clips = sorted(p for p in args.clip_dir.glob("*.json") if p.stem != "unity_rest")
    created = []
    for path in clips:
        clip = json.loads(path.read_text(encoding="utf8"))
        if "compressedRotations" not in clip:
            continue
        parts = path.stem.split("__")
        name = "INSIDE_" + clip["name"] + "_" + parts[2] if len(parts) > 2 else "INSIDE_" + clip["name"]
        act, total = build_action(rt, clip, name, args.pre_frames, args.post_frames,
                                  not args.in_place, args.smooth_radius,
                                  args.smooth_passes, args.smooth_rot_passes)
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

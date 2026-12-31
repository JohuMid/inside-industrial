"""Rest-pose-harmonized local-delta retargeting: INSIDE (Unity) -> inside_boy_v2.

Fixes the two remaining defects of retarget_v2_rotation.py:
  1. Head/Neck/Spine chain alignment.  Unity has 6 spine/head joints
     (Root, SpineA, SpineB, SpineC, Neck, Head) while v2 has 5
     (Pelvis, Spine, Chest, Neck, Head).  The previous mapping shifted
     everything by one level and DROPPED Unity's Head rotation curve
     entirely (up to 60 deg from rest, 22 deg/frame in the spot clips),
     which is why heads tilted or flipped.  Here:
       Pelvis <- Root
       Spine  <- SpineA + SpineB   (merged consecutive chain delta)
       Chest  <- SpineC
       Neck   <- Neck
       Head   <- Head
  2. Per-bone rest-frame harmonization.  Unity bone local +Z maps to v2
     local +Y, but bone roll and rest direction also differ (A-pose vs
     T-pose).  A single global C_AXIS conjugation therefore leaves 27-46 deg
     of twist error on arms and extra twist on other joints.  For each bone:
       M_b = V_rest_world[b]^-1 @ U_rest_world[u]
       delta_u(t) = (q_u_rest^-1 @ q_u_pose(t))     # local motion in Unity frame
       q_v_local[b](t) = M_b @ delta_u(t) @ M_b^-1  # same motion in v2 frame
     At rest delta_u = I, so q_v_local = I and the v2 rig stays exactly at
     its original rest pose.  Parent-child hierarchy is preserved: rotations
     compose top-down with no world-delta double-counting and no IK guesswork.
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

# v2 bone -> Unity bone chain whose *local* delta is folded into that v2 bone.
BONE_CHAIN = {
    "Pelvis":      ("Root",),
    "Spine":       ("SpineA", "SpineB"),
    "Chest":       ("SpineC",),
    "Neck":        ("Neck",),
    "Head":        ("Head",),
    "Clavicle.L":  ("LeftClavicle",),
    "UpperArm.L":  ("LeftArm",),
    "Forearm.L":   ("LeftElbow",),
    "Hand.L":      ("LeftWrist",),
    "Clavicle.R":  ("RightClavicle",),
    "UpperArm.R":  ("RightArm",),
    "Forearm.R":   ("RightElbow",),
    "Hand.R":      ("RightWrist",),
    "Thigh.L":     ("LeftHip",),
    "Shin.L":      ("LeftKnee",),
    "Toe.L":       ("LeftAnkle",),
    "Thigh.R":     ("RightHip",),
    "Shin.R":      ("RightKnee",),
    "Toe.R":       ("RightAnkle",),
}

ORDER_V2 = [
    "Pelvis", "Spine", "Chest", "Neck", "Head",
    "Clavicle.L", "UpperArm.L", "Forearm.L", "Hand.L",
    "Clavicle.R", "UpperArm.R", "Forearm.R", "Hand.R",
    "Thigh.L", "Shin.L", "Toe.L",
    "Thigh.R", "Shin.R", "Toe.R",
]

C_AXIS = Vector((0, 0, 1)).rotation_difference(Vector((0, 1, 0)))

# Unity authors upper-body forward lean largely through ANIMATED POSITION curves
# on SpineA/SpineB/SpineC/Neck (not just rotation curves).  A rotation-only
# transfer loses 10-26 deg of forward lean, making runs look upright / stiff.
# These v2 bone -> Unity (parent, child) segment pairs restore that lean while
# keeping the harmonized roll and leaving limb world orientations unchanged.
POS_LEAN_SEGMENTS = {
    "Pelvis": ("Root", "SpineA"),
    "Spine":  ("SpineA", "SpineB"),
    "Chest":  ("SpineB", "SpineC"),
    "Neck":   ("SpineC", "Neck"),
}

TORSO_BONES = ("Pelvis", "Spine", "Chest", "Neck", "Head")


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def angle_deg(a: Quaternion, b: Quaternion) -> float:
    return math.degrees(2 * math.acos(min(1.0, abs(a.dot(b)))))


class HarmonizedRetargeter:
    def __init__(self, arm_obj, rest: dict, root_scale: float | None = None,
                 harmonize_rest: bool = True, pos_lean: bool = True,
                 lean_boost: float = 0.0, head_counter: float = 0.0,
                 torso_only_boost: bool = False, verbose: bool = True):
        self.arm = arm_obj
        self.bones = arm_obj.pose.bones
        self.rest = rest
        self.harmonize_rest = harmonize_rest
        self.pos_lean = pos_lean
        self.lean_boost = lean_boost
        self.head_counter = head_counter
        self.torso_only_boost = torso_only_boost
        self.u_rest = dr.unity_world(rest, {}, {}, 0.0)
        self.v_rest = {
            pb.name: (arm_obj.matrix_world @ pb.bone.matrix_local).to_quaternion().normalized()
            for pb in self.bones
        }
        self.v_rest_pos = {
            pb.name: arm_obj.matrix_world @ pb.bone.head_local for pb in self.bones
        }
        self.v_rest_tail = {
            pb.name: arm_obj.matrix_world @ pb.bone.tail_local for pb in self.bones
        }
        self.pelvis_rest = self.v_rest_pos["Pelvis"]

        # Unity local rest rotation for each chained bone.
        self.q_u_rest = {
            u: base.q_from_unity(rest[u]["rot"]).normalized()
            for chain in BONE_CHAIN.values() for u in chain
        }
        # Combined local rest rotation for multi-bone chains.
        self.q_u_rest_chain = {}
        self.anchor_u = {}
        self.M = {}
        for b, chain in BONE_CHAIN.items():
            q = Quaternion()
            for u in chain:
                q = (q @ self.q_u_rest[u]).normalized()
            self.q_u_rest_chain[b] = q
            self.anchor_u[b] = chain[-1]

        # Rest-pose harmonization: rotate each v2 bone's rest direction onto
        # its Unity counterpart's rest direction (A-pose instead of T-pose,
        # foot angle, etc.).  The harmonized rest world orientation becomes
        # the target frame for per-bone local delta conjugation.
        self.v_harm_world = {}
        self.q_harm = {}
        self.R_rest = {}
        for b in ORDER_V2:
            v_dir = (self.v_rest_tail[b] - self.v_rest_pos[b]).normalized()
            u_dir = self._unity_rest_dir(b)
            r = v_dir.rotation_difference(u_dir) if (harmonize_rest and u_dir is not None) else Quaternion()
            # Tiny clavicles are rig-construction artefacts (vertical in v2,
            # sideways in Unity); rotating them introduces needless twist.
            if b.startswith("Clavicle"):
                r = Quaternion()
            self.R_rest[b] = r
            self.v_harm_world[b] = (r @ self.v_rest[b]).normalized()
            par = self.bones[b].parent
            if par:
                pp = self.bones[par.name]
                pre = (self.v_harm_world[par.name]
                       @ self.v_rest[par.name].inverted()
                       @ self.v_rest[b]).normalized()
            else:
                pre = self.v_rest[b]
            self.q_harm[b] = (pre.inverted() @ self.v_harm_world[b]).normalized()

        for b in ORDER_V2:
            anchor = self.anchor_u[b]
            self.M[b] = (self.v_harm_world[b].inverted()
                         @ self.u_rest[anchor][0]).normalized()

        if root_scale is None:
            v2_leg = (self.bones["Thigh.L"].bone.length
                      + self.bones["Shin.L"].bone.length)
            u_leg = ((self.u_rest["LeftKnee"][1] - self.u_rest["LeftHip"][1]).length
                     + (self.u_rest["LeftAnkle"][1] - self.u_rest["LeftKnee"][1]).length)
            self.root_scale = v2_leg / u_leg if u_leg > 1e-6 else 1.0
        else:
            self.root_scale = root_scale

        if verbose:
            print(f"harmonized rig: root_scale={self.root_scale:.3f} rest_harm={harmonize_rest}")
            print("per-bone rest-frame alignment vs global C_AXIS (deg):")
            for b in ORDER_V2:
                print(f"  {b:12s} <- {'+'.join(BONE_CHAIN[b]):16s} "
                      f"R_rest={angle_deg(self.R_rest[b], Quaternion()):5.1f} "
                      f"angle(M, C)={angle_deg(self.M[b], C_AXIS):6.1f}")

    def _unity_rest_dir(self, b: str) -> Vector | None:
        """Direction of the Unity segment corresponding to v2 bone b at rest."""
        chain = BONE_CHAIN[b]
        start = chain[0]
        end = chain[-1]
        child = base.PARENT_OF_INV.get(end) if hasattr(base, "PARENT_OF_INV") else None
        if child is None:
            for nm, par in base.PARENT_OF.items():
                if par == end:
                    child = nm
                    break
        if child and child in self.u_rest:
            return (self.u_rest[child][1] - self.u_rest[start][1]).normalized()
        # Leaf bone (Head, Hand): use its own local +Z bone axis in world space.
        return (self.u_rest[end][0] @ Vector((0, 0, 1))).normalized()

    def set_clip(self, rot_keys: dict, pos_keys: dict):
        u0 = dr.unity_world(self.rest, rot_keys, pos_keys, 0.0)
        self.clip_root0 = u0["Root"][1].copy() if "Root" in u0 else self.u_rest["Root"][1]

    def frame_pose(self, rot_keys: dict, pos_keys: dict, t: float):
        """Return ({bone: local_quat}, pelvis_local_location) at Unity time t."""
        local = {}
        for b, chain in BONE_CHAIN.items():
            q_pose = Quaternion()
            for u in chain:
                raw = base.eval_keys(rot_keys.get(u, []), t, 4, is_quat=True)
                q_pose = (q_pose @ base.q_from_unity(raw).normalized()).normalized()
            delta_u = (self.q_u_rest_chain[b].inverted() @ q_pose).normalized()
            m = self.M[b]
            local[b] = (self.q_harm[b] @ (m @ delta_u @ m.inverted())).normalized()
        for pb in self.bones:
            if pb.name not in local:
                local[pb.name] = Quaternion()

        if self.pos_lean or self.lean_boost or self.head_counter:
            local = self._apply_pos_curve_lean(local, rot_keys, pos_keys, t,
                                               boost=self.lean_boost,
                                               head_counter=self.head_counter)

        root_delta = Vector((0, 0, 0))
        if "Root" in pos_keys:
            pr = base.eval_keys(pos_keys["Root"], t, 3)
            root_delta = (base.v_from_unity(pr) - base.v_from_unity(
                pos_keys["Root"][0]["v"])) * self.root_scale
        # Pelvis pose-bone location is in Pelvis rest local frame.
        pelvis_loc = self.v_rest["Pelvis"].inverted() @ root_delta
        return local, pelvis_loc

    def _apply_pos_curve_lean(self, local: dict, rot_keys: dict,
                              pos_keys: dict, t: float,
                              boost: float = 0.0,
                              head_counter: float = 0.0) -> dict:
        """Restore forward lean authored by Unity animated position curves.

        Compute base world orientations top-down, align the four torso bones'
        axes to the full Unity segment directions (which include position curves),
        then solve local rotations top-down so the whole hierarchy stays
        consistent and every other bone keeps its base world orientation.
        """
        world = {}
        for b in ORDER_V2:
            par = self.bones[b].parent
            if par:
                pre = (world[par.name] @ self.v_rest[par.name].inverted()
                       @ self.v_rest[b]).normalized()
            else:
                pre = self.v_rest[b]
            world[b] = (pre @ local[b]).normalized()

        if self.pos_lean:
            u = dr.unity_world(self.rest, rot_keys, pos_keys, t)
            for b, (a, c) in POS_LEAN_SEGMENTS.items():
                if a not in u or c not in u:
                    continue
                ud = (u[c][1] - u[a][1]).normalized()
                vd = (world[b] @ Vector((0, 1, 0))).normalized()
                if ud.length > 1e-6 and vd.dot(ud) > 0.0:
                    world[b] = (vd.rotation_difference(ud) @ world[b]).normalized()

        if boost:
            # Forward pitch about +Y (Blender +X is forward).  With
            # torso_only_boost the extra pitch applies only to the torso chain,
            # so the raised bent-elbow arms and high-knee stride authored in
            # Unity keep their world directions instead of being pressed down.
            q_boost = Quaternion((0, 1, 0), math.radians(boost))
            if self.torso_only_boost:
                for b in TORSO_BONES:
                    world[b] = (q_boost @ world[b]).normalized()
            else:
                world = {b: (q_boost @ q).normalized() for b, q in world.items()}

        if head_counter:
            # Keep the gaze ahead instead of burying the chin in the chest
            # when a strong forward pitch is applied.
            q_up = Quaternion((0, 1, 0), math.radians(-head_counter))
            world["Head"] = (q_up @ world["Head"]).normalized()

        solved = {}
        for b in ORDER_V2:
            par = self.bones[b].parent
            if par:
                pre = (world[par.name] @ self.v_rest[par.name].inverted()
                       @ self.v_rest[b]).normalized()
            else:
                pre = self.v_rest[b]
            solved[b] = (pre.inverted() @ world[b]).normalized()
        return solved


def repair_wrist_flips(seq: list[Quaternion]):
    """Repair single-frame wrist quaternion flips present in the Unity source.

    Two conservative passes: an interior frame whose angular step to one
    neighbour exceeds 80 deg AND to the other exceeds 35 deg is replaced by
    the slerp midpoint of its two neighbours.  Sustained wrist motion is
    untouched.
    """
    out = [q.copy() for q in seq]
    for _ in range(2):
        changed = False
        for i in range(1, len(out) - 1):
            dp = angle_deg(out[i], out[i - 1])
            dn = angle_deg(out[i], out[i + 1])
            if max(dp, dn) > 80.0 and min(dp, dn) > 35.0:
                a, b = out[i - 1].copy(), out[i + 1].copy()
                if a.dot(b) < 0:
                    b = -b
                out[i] = a.slerp(b, 0.5).normalized()
                changed = True
        if not changed:
            break
    return out


def build_action(rt: HarmonizedRetargeter, clip: dict, action_name: str,
                 pre_frames: int, post_frames: int, root_motion: bool,
                 repair_hands: bool = True):
    rot_keys = base.clip_rotations(clip)
    pos_keys = base.clip_positions(clip)
    rt.set_clip(rot_keys, pos_keys)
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

    if repair_hands:
        for b in ("Hand.L", "Hand.R"):
            rots[b] = repair_wrist_flips(rots[b])

    w_pre = [smoothstep((i + 1) / pre_frames) for i in range(pre_frames)] if pre_frames else []
    w_post = [1.0 - smoothstep((i + 1) / post_frames) for i in range(post_frames)] if post_frames else []
    weights = w_pre + [1.0] * n + w_post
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
    for i, w in enumerate(weights):
        src = min(max(i - pre_frames, 0), n - 1)
        for b in ORDER_V2:
            q = rots[b][src].copy()
            if w < 1.0:
                if q.dot(Quaternion()) < 0:
                    q = -q
                q = Quaternion().slerp(q, w)
            arm.pose.bones[b].rotation_quaternion = q
            arm.pose.bones[b].keyframe_insert(data_path="rotation_quaternion", frame=i, group=b)
        arm.pose.bones["Pelvis"].location = locs[src] * w
        arm.pose.bones["Pelvis"].keyframe_insert(data_path="location", frame=i, group="Pelvis")

    if rt.lean_boost:
        # Forward pitch about the hip lowers the leading foot below ground.
        # Lift the whole character by a constant world-Z amount so the lowest
        # shoe contact matches the unboosted clip (~0.006 m).
        shoes = [o for o in bpy.data.objects
                 if o.type == "MESH" and "Shoes" in o.name]
        if shoes:
            min_z = 1e9
            for i in range(len(weights)):
                bpy.context.scene.frame_set(i)
                deps = bpy.context.evaluated_depsgraph_get()
                for o in shoes:
                    ev = o.evaluated_get(deps)
                    me = ev.to_mesh()
                    min_z = min(min_z, min((ev.matrix_world @ v.co).z for v in me.vertices))
                    ev.to_mesh_clear()
            dz = 0.006 - min_z
            if abs(dz) > 1e-4:
                off = rt.v_rest["Pelvis"].inverted() @ Vector((0, 0, dz))
                pb = arm.pose.bones["Pelvis"]
                for i in range(len(weights)):
                    bpy.context.scene.frame_set(i)
                    pb.location = pb.location + off
                    pb.keyframe_insert(data_path="location", frame=i, group="Pelvis")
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
    ap.add_argument("--no-rest-harm", action="store_true", default=False)
    ap.add_argument("--no-pos-lean", action="store_true", default=False)
    ap.add_argument("--lean-boost", type=float, default=0.0)
    ap.add_argument("--head-counter", type=float, default=0.0)
    ap.add_argument("--torso-only-boost", action="store_true", default=False)
    ap.add_argument("--no-wrist-repair", action="store_true", default=False)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)

    rest = json.loads((ROOT / "Tools/work/unity_clips/unity_rest.json").read_text(encoding="utf8"))
    arm = bpy.data.objects[ARMATURE_NAME]
    bpy.context.scene.render.fps = int(FPS)
    if arm.animation_data:
        arm.animation_data.action = None
    rt = HarmonizedRetargeter(arm, rest, args.root_scale,
                              harmonize_rest=not args.no_rest_harm,
                              pos_lean=not args.no_pos_lean,
                              lean_boost=args.lean_boost,
                              head_counter=args.head_counter,
                              torso_only_boost=args.torso_only_boost)

    clips = sorted(p for p in args.clip_dir.glob("*.json") if p.stem != "unity_rest")
    created = []
    for path in clips:
        if args.only and not any(o in path.name for o in args.only):
            continue
        clip = json.loads(path.read_text(encoding="utf8"))
        if "compressedRotations" not in clip:
            continue
        parts = path.stem.split("__")
        name = "INSIDE_" + clip["name"] + "_" + parts[2] if len(parts) > 2 else "INSIDE_" + clip["name"]
        act, total = build_action(rt, clip, name, args.pre_frames, args.post_frames,
                                  not args.in_place, repair_hands=not args.no_wrist_repair)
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

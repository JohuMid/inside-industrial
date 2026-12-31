"""Retarget 2D annotated poses onto InsideBoy_Armature and bake a Blender Action.

Run with Blender (background or UI):
    blender --background Assets/Characters/InsideBoy/inside_boy.blend \
        --python Tools/bake_poses_to_blender.py -- \
        --poses Tools/work/clip01/poses.json \
        --out Assets/Characters/InsideBoy/inside_boy_video_anim.blend \
        --fps 24 --action-name InsideBoy_VideoMotion --in-place

The input poses.json format:
{
  "start_ms": 12000.0,
  "end_ms": 12500.0,
  "fps": 24,
  "frames": [
    {"index": 0, "timestamp_ms": 12000.0, "facing": "right",
     "keypoints": {"head_top": [0.51, 0.12], ...}}
  ]
}
Coordinates are normalized image coords (u right, v down).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
from pose_common import BONE_TARGETS, REST_JOINTS, SIDE_Y, validate_poses_data  # noqa: E402
from pose3d import BONE_LENGTHS, REST3D  # noqa: E402
from reference_rig import POSITIONING_BONE_RATIO  # noqa: E402

ARMATURE_NAME = "InsideBoy_Armature"
ANIMATED_BONES = tuple(BONE_TARGETS.keys())
_REF_TORSO_H = REST_JOINTS["head_top"][2] - REST_JOINTS["pelvis"][2]  # 0.880 m

# Legacy 51-bone rigs still have a separate Foot segment; keep their original
# mapping so baking into an existing .blend does not change behavior.
LEGACY_FOOT_TARGETS = {
    "Foot.L": ("ankle_l", "toe_base_l"),
    "Toe.L": ("toe_base_l", "toe_end_l"),
    "Foot.R": ("ankle_r", "toe_base_r"),
    "Toe.R": ("toe_base_r", "toe_end_r"),
}


def bone_targets_for(arm_obj):
    if "Foot.L" in arm_obj.data.bones and "Foot.R" in arm_obj.data.bones:
        return {**BONE_TARGETS, **LEGACY_FOOT_TARGETS}
    return BONE_TARGETS


# Core bones whose definition is shared by the pose3d reference rig, the legacy
# 51-bone rig and the rebuilt v2 rig.  Foot/Toe and fingers are excluded because
# their segmentation differs between rigs.
SCALE_BONES = (
    "Pelvis", "Spine", "Chest", "Neck", "Head",
    "UpperArm.L", "Forearm.L", "Hand.L",
    "UpperArm.R", "Forearm.R", "Hand.R",
    "Thigh.L", "Shin.L", "Thigh.R", "Shin.R",
)


def infer_rig_transform(arm, scale_override: float | None = None) -> tuple[float, Vector]:
    """Return (scale, offset) mapping pose3d reference joints into armature space.

    pose3d solves in the canonical reference space (pelvis at origin, 1.62m tall).
    Target rigs may be uniformly scaled (e.g. the 1.6m v2 rig) and may place the
    pelvis rest head above the armature origin instead of offsetting the armature
    object to hip height.  A bone-length median gives the scale and the target
    pelvis rest head gives the offset, leaving the legacy rig unchanged (1, 0).
    """
    ratios = [arm.bones[n].length / BONE_LENGTHS[n] for n in SCALE_BONES
              if n in arm.bones and n in BONE_LENGTHS and BONE_LENGTHS[n] > 1e-6]
    scale = float(scale_override) if scale_override is not None else (
        float(statistics.median(ratios)) if ratios else 1.0)
    ref_pelvis = Vector(REST3D["pelvis"])
    target_pelvis = arm.bones["Pelvis"].head_local.copy() if "Pelvis" in arm.bones else Vector((0.0, 0.0, 0.0))
    return scale, target_pelvis - scale * ref_pelvis


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poses", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=None, help="default: scene fps")
    ap.add_argument("--action-name", default="InsideBoy_VideoMotion")
    ap.add_argument("--in-place", action="store_true", help="zero horizontal root motion")
    ap.add_argument("--root-motion", action="store_true", help="follow horizontal screen trajectory")
    ap.add_argument("--match-screen-facing", action="store_true",
                    help="if video faces left, rotate the character to face -X instead of canonical +X")
    ap.add_argument("--no-3d", action="store_true",
                    help="ignore keypoints3d and fall back to 2.5D map_targets")
    ap.add_argument("--interp", choices=("bezier", "linear"), default="linear",
                    help="F-curve interpolation (linear avoids Bezier overshoot on quaternions)")
    ap.add_argument("--no-resample", action="store_true",
                    help="keep sparse source keys instead of resampling one key per output frame")
    ap.add_argument("--no-torso-limit", action="store_true",
                    help="disable physiological deflection limits on Pelvis/Spine/Chest/Neck/Head")
    ap.add_argument("--no-limb-limit", action="store_true",
                    help="disable physiological deflection / knee / elbow angle limits on limbs")
    ap.add_argument("--no-root-shift", action="store_true",
                    help="rotation-only mode: no Pelvis / Thigh location keys (legacy behavior)")
    ap.add_argument("--no-ground-lock", action="store_true",
                    help="disable support-foot ground snapping")
    ap.add_argument("--root-shift-max", type=float, default=ROOT_SHIFT_MAX,
                    help="max Pelvis translation in meters (default: 0.40)")
    ap.add_argument("--hip-shift-max", type=float, default=HIP_SHIFT_MAX,
                    help="max Thigh.L/R translation in meters (default: 0.025)")
    ap.add_argument("--finger-curl", type=float, default=0.0,
                    help="unused placeholder for future finger curling (radians)")
    ap.add_argument("--hand-pose", choices=("none", "fist", "grip"), default="none",
                    help="finger pose template sampled from the library actions "
                         "(only for legacy rigs that still have finger bones): "
                         "none=no finger curves (default), fist=Run grip, grip=Hang rope grip")
    ap.add_argument("--scale", type=float, default=None,
                    help="override the scale of the armature rest pose relative to the pose3d "
                         "reference (default: inferred from shared core bone lengths, e.g. ~1.41 "
                         "for a 1.6m character)")
    return ap.parse_args(argv)


def resample_frames(data: dict, fps: float) -> dict:
    """Linearly resample pose trajectories onto each output frame.

    The Web preview interpolates 3D joints linearly at display rate (interpPose3).
    Baking only the sparse source keys with Bezier quaternion interpolation causes
    uneven angular speed and visible judder, so emit one key per output frame from
    the same linear joint interpolation instead.
    """
    src = data["frames"]
    if len(src) < 2:
        return data
    start_ms = data.get("start_ms", src[0]["timestamp_ms"])
    frame_of = lambda t: 1.0 + (t - start_ms) / 1000.0 * fps
    f_start = max(1, int(round(frame_of(src[0]["timestamp_ms"]))))
    f_end = max(f_start, int(round(frame_of(src[-1]["timestamp_ms"]))))
    out = []
    j = 0
    for f in range(f_start, f_end + 1):
        t_ms = start_ms + (f - 1.0) * 1000.0 / fps
        while j < len(src) - 2 and src[j + 1]["timestamp_ms"] < t_ms:
            j += 1
        a, b = src[j], src[j + 1]
        w = max(0.0, min(1.0, (t_ms - a["timestamp_ms"]) /
                         max(1e-6, b["timestamp_ms"] - a["timestamp_ms"])))
        kp = {k: [a["keypoints"][k][i] + (b["keypoints"][k][i] - a["keypoints"][k][i]) * w
                  for i in range(2)] for k in a["keypoints"]}
        j3 = None
        if a.get("keypoints3d") and b.get("keypoints3d"):
            j3 = {k: [a["keypoints3d"][k][i] + (b["keypoints3d"][k][i] - a["keypoints3d"][k][i]) * w
                      for i in range(3)] for k in a["keypoints3d"]}
        meta = dict(a.get("pose3d") or {})
        if meta and b.get("pose3d"):
            for key in ("u0", "ground_v"):
                if key in meta and key in b["pose3d"]:
                    meta[key] += (b["pose3d"][key] - meta[key]) * w
        out.append({"index": f - f_start, "timestamp_ms": round(t_ms, 3),
                    "facing": a.get("facing", "right"), "keypoints": kp,
                    "keypoints3d": j3, "pose3d": meta if j3 else None})
    return {**data, "frames": out, "start_ms": start_ms,
            "end_ms": out[-1]["timestamp_ms"]}


def v3(seq, y=0.0) -> Vector:
    if len(seq) == 3:
        return Vector(seq)
    return Vector((seq[0], y, seq[1]))


def map_targets(kp: dict, facing: str, in_place: bool, first_pelvis_u: float,
                match_screen_facing: bool) -> tuple[dict[str, Vector], float]:
    """Map normalized 2D keypoints to armature-space 3D joint targets."""
    u = lambda k: kp[k][0]
    v = lambda k: kp[k][1]

    ankle_v = (v("ankle_l") + v("ankle_r")) * 0.5
    h2d = abs(v("head_top") - ankle_v)
    if h2d < 0.02:  # fallback when feet are occluded
        h2d = abs(v("head_top") - v("pelvis")) / _REF_TORSO_H
    h3d = REST_JOINTS["head_top"][2] - REST_JOINTS["ankle_l"][2]  # ~1.510
    scale = h3d / max(h2d, 1e-4)

    ground_v = max(v("ankle_l"), v("ankle_r"), v("toe_l"), v("toe_r"))
    ground_z = REST_JOINTS["toe_base_l"][2]  # -0.5782, Toe bone tail (2D 'toe')

    # facing right on screen -> canonical +X is screen right; facing left -> mirror u.
    facing_sign = 1.0 if facing == "right" else -1.0
    if match_screen_facing and facing == "left":
        facing_sign = -1.0  # keep screen-left as -X in world too

    root_x = 0.0 if in_place else (u("pelvis") - first_pelvis_u) * scale * facing_sign
    u0 = u("pelvis")

    def x_of(key: str) -> float:
        return (u(key) - u0) * scale * facing_sign + root_x

    def z_of(key: str) -> float:
        return (ground_v - v(key)) * scale + ground_z

    T: dict[str, Vector] = {}
    T["pelvis"] = Vector((root_x, 0.0, z_of("pelvis")))
    T["head_top"] = Vector((x_of("head_top"), 0.0, z_of("head_top")))
    T["neck"] = Vector((x_of("neck"), 0.0, z_of("neck")))

    for s, y in (("l", SIDE_Y["l"]), ("r", SIDE_Y["r"])):
        for part in ("shoulder", "elbow", "wrist"):
            T[f"{part}_{s}"] = Vector((x_of(f"{part}_{s}"), y, z_of(f"{part}_{s}")))
        fore_dir = (T[f"wrist_{s}"] - T[f"elbow_{s}"])
        if fore_dir.length < 1e-6:
            fore_dir = Vector((0, 0, -1))
        hand_len = (Vector(REST_JOINTS[f"hand_end_{s}"]) - Vector(REST_JOINTS[f"wrist_{s}"])).length
        T[f"hand_end_{s}"] = T[f"wrist_{s}"] + fore_dir.normalized() * hand_len

        y_hip = REST_JOINTS[f"hip_{s}"][1]
        y_knee = REST_JOINTS[f"knee_{s}"][1]
        y_ankle = REST_JOINTS[f"ankle_{s}"][1]
        y_toe = REST_JOINTS[f"toe_base_{s}"][1]
        T[f"hip_{s}"] = Vector((x_of(f"hip_{s}"), y_hip, z_of(f"hip_{s}")))
        T[f"knee_{s}"] = Vector((x_of(f"knee_{s}"), y_knee, z_of(f"knee_{s}")))
        T[f"ankle_{s}"] = Vector((x_of(f"ankle_{s}"), y_ankle, z_of(f"ankle_{s}")))
        # The single 2D 'toe' keypoint is the Toe bone tail (ankle -> toe_base).
        T[f"toe_base_{s}"] = Vector((x_of(f"toe_{s}"), y_toe, z_of(f"toe_{s}")))

    # Chest = midpoint of shoulders; pelvis_tail is where the Pelvis bone actually ends.
    T["chest"] = (T["shoulder_l"] + T["shoulder_r"]) * 0.5
    torso_dir = T["chest"] - T["pelvis"]
    if torso_dir.length < 1e-6:
        torso_dir = Vector((0, 0, 1))
    # Pelvis bone length comes from the reference skeleton, not pelvis->chest.
    T["pelvis_tail"] = T["pelvis"] + torso_dir.normalized() * BONE_LENGTHS["Pelvis"]

    # Head base derived from neck->head_top direction.
    head_dir = T["head_top"] - T["neck"]
    if head_dir.length < 1e-6:
        head_dir = Vector((0, 0, 1))
    head_len = REST_JOINTS["head_top"][2] - REST_JOINTS["head_base"][2]
    T["head_base"] = T["head_top"] - head_dir.normalized() * head_len

    if match_screen_facing and facing == "left":
        # Rotate the whole retargeted pose 180° around Z (world forward becomes -X).
        R = Matrix.Rotation(math.pi, 3, "Z")
        T = {k: R @ val for k, val in T.items()}

    return T, scale


def topological_bones(arm):
    out = []
    visited = set()

    def visit(b):
        if b.name in visited:
            return
        if b.parent:
            visit(b.parent)
        visited.add(b.name)
        out.append(b)

    for b in arm.bones:
        visit(b)
    return out


# Physiological limits (degrees) on each bone's deflection from its rest direction
# in armature space.  Without these, rotation-only retargeting compensates for
# missing root/hip translation by pitching Pelvis ~42° (butt sticking out) and
# twisting the neck/head by 50-70° (jittery shoulders and neck).
TORSO_ANGLE_LIMITS: dict[str, float] = {
    "Pelvis": 18.0,
    "Spine": 20.0,
    "Chest": 28.0,
    "Neck": 25.0,
    "Head": 28.0,
}

# Absolute deflection limits (degrees) for limbs relative to their rest direction.
# Prevents arms swinging overhead and, together with the relative joint limits
# below, stops the shin from folding upwards above the knee.
LIMB_ANGLE_LIMITS: dict[str, float] = {
    "UpperArm.L": 95.0, "UpperArm.R": 95.0,
    "Forearm.L": 115.0, "Forearm.R": 115.0,
    "Hand.L": 125.0, "Hand.R": 125.0,
    "Thigh.L": 88.0, "Thigh.R": 88.0,
    "Shin.L": 110.0, "Shin.R": 110.0,
    "Foot.L": 70.0, "Foot.R": 70.0,
    "Toe.L": 50.0, "Toe.R": 50.0,
}

ROOT_SHIFT_MAX = 0.40      # max Pelvis translation (m) in X / Z
HIP_SHIFT_MAX = 0.025      # max Thigh.L/R translation (m)
GROUND_SNAP_MAX = 0.15     # max downward ground correction (m)


# Ankle pitch window: angle between the shin direction (knee->ankle) and the
# foot direction (ankle->toe), in degrees.  Rest is ~69 deg.  Clamp this
# RELATIVE angle instead of forcing the foot horizontal in world space: the
# old world-space clamp kept both shoes flat-forward while the shin rotated
# backward, which folded the ankle ~60-90 deg on the trailing leg.
FOOT_ANKLE_MIN_DEG = 20.0
FOOT_ANKLE_MAX_DEG = 130.0


def clamp_relative_dir(parent_dir: Vector, child_dir: Vector,
                       min_theta: float, max_theta: float) -> Vector:
    """Rotate child_dir minimally so angle(parent_dir, child_dir) stays in bounds."""
    p = parent_dir.normalized()
    c = child_dir.normalized()
    theta = math.degrees(math.acos(max(-1.0, min(1.0, p.dot(c)))))
    clamped = max(min_theta, min(max_theta, theta))
    if abs(clamped - theta) < 1e-4:
        return c
    axis = p.cross(c)
    if axis.length < 1e-6:
        axis = Vector((0.0, 1.0, 0.0)) if abs(p.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    return (Matrix.Rotation(math.radians(clamped - theta), 3, axis.normalized()) @ c).normalized()


def is_positioning_bone(arm_bone) -> bool:
    """True for short locator bones that must keep their rest orientation.

    The rebuilt v2 rig uses ~1cm Clavicle bones to position the shoulders under
    Chest, while the reference rig has ~9cm horizontal clavicles under Spine.
    Aiming such a locator bone at the shoulder target swings the arm below it
    by ~90 degrees and flips its rotation axis every frame (windmill arms).
    """
    ref_len = BONE_LENGTHS.get(arm_bone.name)
    return ref_len is not None and arm_bone.length < POSITIONING_BONE_RATIO * ref_len


def arm_base_down(bone_name: str) -> Matrix:
    """Rotation bringing a T-pose arm (rest along +/-Y) straight down.

    v2 rigs are authored in T-pose.  Using the T-pose direction as the rest
    reference for a minimal-arc aim left the arm's roll arbitrary (and unstable
    near the antipode), which showed up as the wrist/hand flipping over.
    Rotating the rest arm down about the forward X axis first gives a natural
    arm-down base pose (palms toward the body); the swing from there to the
    target is a clean sagittal hinge rotation.
    """
    angle = -90.0 if bone_name.endswith(".L") else 90.0
    return Matrix.Rotation(math.radians(angle), 3, "X")


def rest_delta(bone_name: str, rest_dir: Vector, target_dir: Vector) -> Quaternion:
    """Armature-space rotation from the rest direction to `target_dir`.

    The returned rotation is applied to the bone's rest orientation to obtain
    its total orientation.  Arms are re-based through an arm-down base pose so
    their roll stays consistent; every other bone uses the minimal arc from its
    own rest direction.
    """
    b = target_dir.normalized()
    if bone_name.startswith(("UpperArm.", "Forearm.")):
        base = arm_base_down(bone_name).to_quaternion()
        down = (base @ rest_dir).normalized()
        return down.rotation_difference(b) @ base
    return rest_dir.normalized().rotation_difference(b)


# Torso bones whose rotation about their own axis carries the shoulder / hip
# line.  The rig's shoulder width sits on the short Clavicle locator bones and
# the hip width on Thigh heads, so aiming only the spine direction loses any
# rotation around it: the solved skeleton has the shoulder line twisting
# ~+/-30 deg with the arm swing while the hips stay square, but the baked
# output kept both lines frozen sideways.  These bones take their orientation
# from two axes: the bone direction and the target shoulder / hip line.
# value: (rest lateral bone L, rest lateral bone R, target joint L, target joint R)
TWIST_BONES: dict[str, tuple[str, str, str, str]] = {
    "Chest": ("UpperArm.L", "UpperArm.R", "shoulder_l", "shoulder_r"),
    "Pelvis": ("Thigh.L", "Thigh.R", "hip_l", "hip_r"),
}


def frame_delta(rest_dir: Vector, rest_lat: Vector, target_dir: Vector,
                target_lat: Vector) -> Quaternion:
    """Rotation mapping rest_dir -> target_dir and rest_lat -> target_lat."""
    def basis(y: Vector, lat: Vector):
        yn = y.normalized()
        x = lat - yn * lat.dot(yn)
        if x.length < 1e-8:
            return None
        x.normalize()
        z = x.cross(yn)
        return Matrix((x, yn, z)).transposed()

    f0 = basis(rest_dir, rest_lat)
    f1 = basis(target_dir, target_lat)
    if f0 is None or f1 is None:
        return rest_dir.normalized().rotation_difference(target_dir.normalized())
    return (f1 @ f0.transposed()).to_quaternion()


def solve_pose(arm, T: dict[str, Vector], targets: dict = BONE_TARGETS,
               limits: dict[str, float] | None = None,
               root_shift: Vector | None = None,
               hip_shifts: dict[str, Vector] | None = None):
    """Top-down FK retargeting using target-relative bone directions.

    Every bone is aimed along (T[tail] - T[head]) -- the direction between the
    *target* joints -- instead of (T[tail] - fk_head).  FK heads never coincide
    exactly with the reference joints (clavicle width, torso/hip proportions,
    resampled bone lengths); aiming from those drifted heads accumulated up to
    ~40 deg errors down the arm chain and pushed the wrist over.  Hands inherit
    the forearm rotation (2D carries no wrist bend), so the wrist cannot flip
    relative to the forearm.

    Returns (Q, M, LOC) where Q[b] is the armature-space total orientation of
    bone b, M[b] is its 4x4 armature-space pose matrix (origin at bone head),
    and LOC[b] is an optional small armature-space translation for root/hip
    bones only.
    """
    Q: dict[str, Quaternion] = {}
    M: dict[str, Matrix] = {}
    LOC: dict[str, Vector] = {}
    DELTA: dict[str, Quaternion] = {}
    hip_shifts = hip_shifts or {}
    for b in topological_bones(arm):
        R_b = b.matrix_local.to_3x3()
        loc = Vector((0.0, 0.0, 0.0))
        if b.parent is None:
            head = b.head_local.copy()
            if root_shift is not None:
                loc = root_shift.copy()
                head += loc
        else:
            # Child's head is fully determined by the parent's posed matrix and rest offset.
            head = M[b.parent.name] @ (b.parent.matrix_local.inverted() @ b.head_local)
            if b.name in hip_shifts:
                loc = hip_shifts[b.name].copy()
                head += loc
        LOC[b.name] = loc
        if b.name in targets and not is_positioning_bone(b):
            head_key, tail_key = targets[b.name]
            desired_dir = T[tail_key] - T[head_key]
            if desired_dir.length < 1e-6:
                desired_dir = R_b @ Vector((0.0, 1.0, 0.0))
            desired_dir.normalize()
            if b.name.startswith(("Foot.", "Toe.")) and b.parent and b.parent.name in targets:
                pk_head, pk_tail = targets[b.parent.name]
                shin_dir = T[pk_tail] - T[pk_head]
                if shin_dir.length > 1e-6:
                    desired_dir = clamp_relative_dir(
                        shin_dir.normalized(), desired_dir,
                        FOOT_ANKLE_MIN_DEG, FOOT_ANKLE_MAX_DEG)
            rest_dir = R_b @ Vector((0.0, 1.0, 0.0))
            twist = TWIST_BONES.get(b.name)
            if b.name.startswith("Hand.") and b.parent and b.parent.name in DELTA:
                delta = DELTA[b.parent.name].copy()
            elif twist and all(k in T for k in twist[2:]):
                bl, br, tl, tr = twist
                rest_lat = arm.bones[bl].head_local - arm.bones[br].head_local
                delta = frame_delta(rest_dir, rest_lat, desired_dir, T[tl] - T[tr])
                if limits and b.name in limits:
                    angle = 2.0 * math.acos(min(1.0, abs(delta.w)))
                    lim = math.radians(limits[b.name])
                    if angle > lim:
                        delta = Quaternion().slerp(
                            (1.0 if delta.w >= 0 else -1.0) * delta, lim / angle)
            else:
                delta = rest_delta(b.name, rest_dir, desired_dir)
                if limits and b.name in limits:
                    angle = 2.0 * math.acos(min(1.0, abs(delta.w)))
                    lim = math.radians(limits[b.name])
                    if angle > lim:
                        delta = Quaternion().slerp(
                            (1.0 if delta.w >= 0 else -1.0) * delta, lim / angle)
            DELTA[b.name] = delta
            Q[b.name] = (delta.to_matrix() @ R_b).to_quaternion()
        elif is_positioning_bone(b):
            # Short locator bone: keep its rest orientation in armature space.
            Q[b.name] = R_b.to_quaternion()
        else:
            Q[b.name] = Quaternion()
        M[b.name] = Matrix.Translation(head) @ Q[b.name].to_matrix().to_4x4()
    return Q, M, LOC


def apply_pose(arm_obj, T: dict[str, Vector], Q: dict[str, Quaternion],
               M: dict[str, Matrix] | None = None,
               LOC: dict[str, Vector] | None = None) -> None:
    """Apply rotations plus clamped root/hip translations (if enabled)."""
    arm = arm_obj.data
    LOC = LOC or {}
    for b in topological_bones(arm):
        pb = arm_obj.pose.bones[b.name]
        pb.rotation_mode = "QUATERNION"
        R_b = b.matrix_local.to_3x3()
        loc = LOC.get(b.name, Vector((0.0, 0.0, 0.0)))
        if b.parent is None:
            pb.rotation_quaternion = (R_b.inverted() @ Q[b.name].to_matrix()).to_quaternion()
            basis = R_b
        else:
            R_p = b.parent.matrix_local.to_3x3()
            basis_rot = R_b.inverted() @ R_p @ Q[b.parent.name].to_matrix().inverted() @ Q[b.name].to_matrix()
            pb.rotation_quaternion = basis_rot.to_quaternion()
            basis = Q[b.parent.name].to_matrix() @ R_p.inverted() @ R_b
        pb.location = basis.inverted() @ loc
    bpy.context.view_layer.update()


def measure_error(arm_obj, T: dict[str, Vector], targets: dict = BONE_TARGETS) -> float:
    """Max angle (degrees) between posed bone directions and target directions."""
    arm = arm_obj.data
    max_err = 0.0
    for b in topological_bones(arm):
        if b.name not in targets or is_positioning_bone(b):
            continue
        head_key, tail_key = targets[b.name]
        want = T[tail_key] - T[head_key]
        if want.length < 1e-6:
            continue
        pb = arm_obj.pose.bones[b.name]
        got = pb.matrix.to_3x3() @ Vector((0.0, 1.0, 0.0))
        ang = math.degrees(got.normalized().angle(want.normalized()))
        max_err = max(max_err, ang)
    return max_err


# Library actions that already contain properly skinned finger curls.
# Frames chosen as the tightest grip of each side in the run cycle / rope hang.
HAND_POSE_SOURCES = {
    "fist": ("Run", {"L": 3, "R": 13}),
    "grip": ("Hang", {"L": 1, "R": 1}),
}


def collect_hand_template(arm_obj, kind: str) -> dict[str, Quaternion]:
    """Sample the 30 finger bone quaternions from a library action as a grip template."""
    if kind == "none":
        return {}
    src_name, frames = HAND_POSE_SOURCES[kind]
    src = bpy.data.actions.get(src_name)
    if src is None:
        raise RuntimeError(f"Library action '{src_name}' not found for hand pose '{kind}'")
    ad = arm_obj.animation_data
    old_action, old_slot = ad.action, ad.action_slot
    scene = bpy.context.scene
    old_frame = scene.frame_current
    template: dict[str, Quaternion] = {}
    try:
        ad.action = src
        ad.action_slot = src.slots[0] if src.slots else None
        for side, fr in frames.items():
            scene.frame_set(fr)
            for pb in arm_obj.pose.bones:
                if ".0" in pb.name and pb.name.endswith("." + side):
                    template[pb.name] = pb.rotation_quaternion.copy()
    finally:
        ad.action = old_action
        ad.action_slot = old_slot
        scene.frame_set(old_frame)
    return template


def get_action_fcurves(action, arm_obj):
    """Return all F-curves of `action` (Blender 5.x slotted actions + legacy fallback)."""
    fcs = []
    if getattr(action, "layers", None):
        slots = list(getattr(action, "slots", []))
        for layer in action.layers:
            for strip in layer.strips:
                for slot in slots:
                    cb = strip.channelbag(slot)
                    if cb:
                        fcs.extend(cb.fcurves)
    if not fcs and hasattr(action, "fcurves"):
        fcs = list(action.fcurves)
    return fcs


def main() -> int:
    args = parse_args()
    poses_path = args.poses.resolve()
    data = json.loads(poses_path.read_text(encoding="utf-8"))
    validate_poses_data(data)

    arm_obj = bpy.data.objects.get(ARMATURE_NAME)
    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise RuntimeError(f"Armature '{ARMATURE_NAME}' not found in the open .blend")
    rig_scale, rig_offset = infer_rig_transform(arm_obj.data, args.scale)
    targets = bone_targets_for(arm_obj)
    animated = tuple(targets.keys())
    print(f"Rig mapping: {len(animated)} bones"
          + (" (legacy Foot+Toe)" if "Foot.L" in targets else " (Toe only)"))
    print(f"Rig transform: scale={rig_scale:.5f} "
          f"offset=({rig_offset.x:.4f}, {rig_offset.y:.4f}, {rig_offset.z:.4f})")

    fps = args.fps or bpy.context.scene.render.fps
    if not args.no_resample:
        data = resample_frames(data, fps)
    in_place = not args.root_motion
    start_ms = data.get("start_ms", data["frames"][0]["timestamp_ms"])
    first_pelvis_u = data["frames"][0]["keypoints"]["pelvis"][0]

    # Replace a previously baked video action of the same name so repeated
    # "bake" clicks update the animation instead of accumulating .001/.002.
    old = bpy.data.actions.get(args.action_name)
    if old is not None:
        if arm_obj.animation_data and arm_obj.animation_data.action == old:
            arm_obj.animation_data.action = None
        old.use_fake_user = False
        bpy.data.actions.remove(old)
    # Fresh action
    arm_obj.animation_data_create()
    action = bpy.data.actions.new(args.action_name)
    arm_obj.animation_data.action = action

    scene = bpy.context.scene
    scene.render.fps = int(round(fps)) if abs(fps - round(fps)) < 1e-4 else fps
    scene.render.fps_base = 1.0 if abs(fps - round(fps)) < 1e-4 else fps / round(fps)

    # Reset pose transforms so fingers and other non-animated bones stay neutral
    # and no residual location from an earlier bake is carried over.
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion()
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    limits: dict[str, float] = {}
    if not args.no_torso_limit:
        limits.update(TORSO_ANGLE_LIMITS)
    if not args.no_limb_limit:
        limits.update(LIMB_ANGLE_LIMITS)
    loc_bones = ("Pelvis", "Thigh.L", "Thigh.R") if not args.no_root_shift else ()
    toe_bones = [b for b in arm_obj.data.bones if b.name.startswith("Toe.")]
    rest_ground = (min(min(b.head_local.z, b.tail_local.z) for b in toe_bones)
                   if toe_bones else 0.0)
    toe_targets = [(b, targets[b]) for b in targets
                   if b.startswith("Toe.") and b in arm_obj.data.bones]

    hand_template = collect_hand_template(arm_obj, args.hand_pose)
    print(f"Hand pose template: {args.hand_pose} ({len(hand_template)} finger bones)")

    from pose3d import derived_3d_for_bake, max_bone_error
    use_3d_count = sum(1 for pf in data["frames"] if pf.get("keypoints3d")) if not args.no_3d else 0
    print(f"3D fixed-bone-length frames: {use_3d_count}/{len(data['frames'])}")
    root_u = data["frames"][0]["keypoints"]["pelvis"][0]

    errors = []
    frame_numbers = []
    prev_q: dict[str, Quaternion] = {}
    prev_local_q: dict[str, Quaternion] = {}
    prev_hand_q: dict[str, Quaternion] = {}
    for pf in data["frames"]:
        t_ms = pf["timestamp_ms"]
        frame = 1 + (t_ms - start_ms) / 1000.0 * fps
        frame_numbers.append(frame)
        facing = pf.get("facing", "right")
        if pf.get("keypoints3d") and not args.no_3d:
            # Authoritative 3D joints: exact fixed bone lengths from the rig.
            j3 = derived_3d_for_bake(pf["keypoints3d"])
            T = {k: Vector(v) for k, v in j3.items()}
            meta = pf.get("pose3d", {})
            scale = float(meta.get("scale", 1.0))
            if not in_place:
                facing_sign = -1.0 if (args.match_screen_facing and facing == "left") else (1.0 if facing == "right" else -1.0)
                dx = (pf["keypoints"]["pelvis"][0] - root_u) * scale * facing_sign
                T = {k: v + Vector((dx, 0.0, 0.0)) for k, v in T.items()}
            if args.match_screen_facing and facing == "left":
                R = Matrix.Rotation(math.pi, 3, "Z")
                T = {k: R @ v for k, v in T.items()}
            err3 = max_bone_error(j3)
        else:
            T, scale = map_targets(pf["keypoints"], facing, in_place, first_pelvis_u,
                                   args.match_screen_facing)
            err3 = -1.0
        T = {k: rig_offset + rig_scale * v for k, v in T.items()}
        rest_pelvis = (arm_obj.data.bones["Pelvis"].head_local.copy()
                       if "Pelvis" in arm_obj.data.bones else Vector((0.0, 0.0, 0.0)))
        # Support-foot ground lock: if both feet float above the rig's rest ground,
        # pull the whole target down (limited by GROUND_SNAP_MAX) so the stance
        # foot touches the floor rather than asking the legs to fold up.
        if not args.no_ground_lock and toe_targets:
            lowest_toe = min(T[_tk].z for _b, (_hk, _tk) in toe_targets)
            ground_corr = max(0.0, min(GROUND_SNAP_MAX, lowest_toe - rest_ground))
            if ground_corr > 1e-5:
                T = {k: v - Vector((0.0, 0.0, ground_corr)) for k, v in T.items()}
        root_delta = T["pelvis"] - rest_pelvis
        if args.no_root_shift:
            # Rotation-only: anchor all targets to the rig's own pelvis rest head.
            applied_root = Vector((0.0, 0.0, 0.0))
            T = {k: v - root_delta for k, v in T.items()}
        else:
            applied_root = Vector((
                max(-args.root_shift_max, min(args.root_shift_max, root_delta.x)),
                0.0,
                max(-args.root_shift_max, min(args.root_shift_max, root_delta.z)),
            ))
            # Keep T in absolute armature space: the FK chain starts from the
            # translated pelvis head, so limbs simply aim at the real targets.
        Q, M, LOC = solve_pose(arm_obj.data, T, targets, limits,
                               applied_root if not args.no_root_shift else None)
        # Small clamped hip translations absorb pelvis->leg proportion mismatch
        # without moving the torso or distorting the mesh.
        if not args.no_root_shift:
            hip_shifts: dict[str, Vector] = {}
            for bn in ("Thigh.L", "Thigh.R"):
                if bn not in targets or bn not in M:
                    continue
                hkey = targets[bn][0]
                d = T[hkey] - M[bn].translation
                if d.length > 1e-5:
                    d = d.normalized() * min(args.hip_shift_max, d.length)
                    d.y = 0.0  # keep hip width driven by the rig, not translations
                    hip_shifts[bn] = d
            if hip_shifts:
                Q, M, LOC = solve_pose(arm_obj.data, T, targets, limits,
                                       applied_root, hip_shifts)
        # Keep quaternion hemisphere consistent between consecutive keys.
        for name in animated:
            q = Q[name]
            if name in prev_q and q.dot(prev_q[name]) < 0:
                q.negate()
                Q[name] = q
            prev_q[name] = q.copy()
        apply_pose(arm_obj, T, Q, M, LOC)
        err = measure_error(arm_obj, T, targets)
        errors.append(err)
        for bn in loc_bones:
            if bn in arm_obj.data.bones:
                arm_obj.pose.bones[bn].keyframe_insert(
                    data_path="location", frame=frame, group=bn)
        for b in arm_obj.data.bones:
            if b.name not in animated:
                continue
            pb = arm_obj.pose.bones[b.name]
            q = pb.rotation_quaternion.copy()
            if b.name in prev_local_q and q.dot(prev_local_q[b.name]) < 0:
                q.negate()
                pb.rotation_quaternion = q
            prev_local_q[b.name] = q.copy()
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=b.name)
        # Finger curl from the library hand-pose template (hemisphere-continuous).
        for bname, q in hand_template.items():
            pb = arm_obj.pose.bones[bname]
            if bname in prev_hand_q and q.dot(prev_hand_q[bname]) < 0:
                q = -q
            prev_hand_q[bname] = q.copy()
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bname)
        print(f"frame {frame:7.2f}  t={t_ms:8.2f}ms  scale={scale:.1f}  dir_err={err:.2f}deg"
              + (f"  bone_len_err={err3:.6f}m" if err3 >= 0 else ""))

    # Any remaining non-animated bones stay neutral with no redundant constant fcurves.
    for pb in arm_obj.pose.bones:
        if pb.name in animated or pb.name in hand_template:
            continue
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion()
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    # Interpolation
    for fc in get_action_fcurves(action, arm_obj):
        for kp in fc.keyframe_points:
            kp.interpolation = args.interp.upper()
            if args.interp == "bezier":
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    scene.frame_start = max(1, int(math.floor(min(frame_numbers))))
    scene.frame_end = max(scene.frame_start, int(math.ceil(max(frame_numbers))))
    scene.frame_set(scene.frame_start)

    # Preserve the existing library actions inside the .blend when adding a new one.
    for ac in bpy.data.actions:
        if ac != action:
            ac.use_fake_user = True

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    print(f"Action '{action.name}' saved -> {out_path}")
    print(f"Frames {scene.frame_start}..{scene.frame_end} @ {fps:.3f}fps, "
          f"max direction error {max(errors):.2f}deg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

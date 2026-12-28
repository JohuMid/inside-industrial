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

ARMATURE_NAME = "InsideBoy_Armature"
ANIMATED_BONES = tuple(BONE_TARGETS.keys())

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

    pose3d solves in the reference rig's space (pelvis at origin, ~1.125m tall).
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
    ap.add_argument("--interp", choices=("bezier", "linear"), default="bezier")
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


def v3(seq, y=0.0) -> Vector:
    if len(seq) == 3:
        return Vector(seq)
    return Vector((seq[0], y, seq[1]))


def aim_quaternion(rest_dir: Vector, target_dir: Vector) -> Quaternion:
    """Minimal rotation aligning rest_dir to target_dir, with deterministic 180° fallback."""
    if rest_dir.length < 1e-8 or target_dir.length < 1e-8:
        return Quaternion()
    a = rest_dir.normalized()
    b = target_dir.normalized()
    dot = a.dot(b)
    if dot > 0.999999:
        return Quaternion()
    if dot < -0.999999:
        axis = Vector((1.0, 0.0, 0.0))
        if abs(a.dot(axis)) > 0.9:
            axis = Vector((0.0, 0.0, 1.0))
        axis = a.cross(axis).normalized()
        return Quaternion(axis, math.pi)
    return a.rotation_difference(b)


def map_targets(kp: dict, facing: str, in_place: bool, first_pelvis_u: float,
                match_screen_facing: bool) -> tuple[dict[str, Vector], float]:
    """Map normalized 2D keypoints to armature-space 3D joint targets."""
    u = lambda k: kp[k][0]
    v = lambda k: kp[k][1]

    ankle_v = (v("ankle_l") + v("ankle_r")) * 0.5
    h2d = abs(v("head_top") - ankle_v)
    if h2d < 0.02:  # fallback when feet are occluded
        h2d = abs(v("head_top") - v("pelvis")) / 0.5437
    h3d = REST_JOINTS["head_top"][2] - REST_JOINTS["ankle_l"][2]  # ~1.0847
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
    # Pelvis bone length is 0.1222 (Spine head), not full pelvis->chest distance.
    T["pelvis_tail"] = T["pelvis"] + torso_dir.normalized() * 0.1222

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


HIP_OFFSET_BONES = {"Thigh.L": "hip_l", "Thigh.R": "hip_r"}


def solve_pose(arm, T: dict[str, Vector], targets: dict = BONE_TARGETS):
    """Top-down FK retargeting: aim every bone from its actual posed head to its target.

    Returns (Q, M) where Q[b] is the desired armature-space rotation of bone b and
    M[b] is its 4x4 armature-space pose matrix (origin at bone head).
    Thigh.L/R get a pose-space head offset so the hip/waist width is editable
    without modifying the armature rest pose or any existing library Action.
    """
    Q: dict[str, Quaternion] = {}
    M: dict[str, Matrix] = {}
    for b in topological_bones(arm):
        R_b = b.matrix_local.to_3x3()
        if b.parent is None:
            head = T["pelvis"]
        else:
            # Child's head is fully determined by the parent's posed matrix and rest offset.
            head = M[b.parent.name] @ (b.parent.matrix_local.inverted() @ b.head_local)
        if b.name in HIP_OFFSET_BONES:
            head = T[HIP_OFFSET_BONES[b.name]]
        if b.name in targets:
            _, tail_key = targets[b.name]
            desired_dir = T[tail_key] - head
            if desired_dir.length < 1e-6:
                desired_dir = R_b @ Vector((0.0, 1.0, 0.0))
            rest_dir = R_b @ Vector((0.0, 1.0, 0.0))
            q_align = aim_quaternion(rest_dir, desired_dir)
            Q[b.name] = (q_align.to_matrix() @ R_b).to_quaternion()
        else:
            Q[b.name] = Quaternion()
        M[b.name] = Matrix.Translation(head) @ Q[b.name].to_matrix().to_4x4()
    return Q, M


def apply_pose(arm_obj, T: dict[str, Vector], Q: dict[str, Quaternion],
               M: dict[str, Matrix] | None = None) -> None:
    arm = arm_obj.data
    for b in topological_bones(arm):
        pb = arm_obj.pose.bones[b.name]
        pb.rotation_mode = "QUATERNION"
        R_b = b.matrix_local.to_3x3()
        if b.parent is None:
            pb.rotation_quaternion = (R_b.inverted() @ Q[b.name].to_matrix()).to_quaternion()
            pb.location = R_b.inverted() @ (T["pelvis"] - b.head_local)
        else:
            R_p = b.parent.matrix_local.to_3x3()
            basis_rot = R_b.inverted() @ R_p @ Q[b.parent.name].to_matrix().inverted() @ Q[b.name].to_matrix()
            pb.rotation_quaternion = basis_rot.to_quaternion()
            pb.location = (0.0, 0.0, 0.0)
            if M is not None and b.name in HIP_OFFSET_BONES:
                head_fk = M[b.parent.name] @ (b.parent.matrix_local.inverted() @ b.head_local)
                delta = M[b.name].translation - head_fk
                A = M[b.parent.name].to_3x3() @ R_p.inverted() @ R_b
                if abs(A.determinant()) > 1e-9:
                    pb.location = A.inverted() @ delta
    bpy.context.view_layer.update()


def measure_error(arm_obj, T: dict[str, Vector], targets: dict = BONE_TARGETS) -> float:
    """Max distance between posed bone tails and 2D-mapped targets (length mismatch only)."""
    arm = arm_obj.data
    max_err = 0.0
    for b in topological_bones(arm):
        if b.name not in targets:
            continue
        _, tail_key = targets[b.name]
        pb = arm_obj.pose.bones[b.name]
        p_tail = pb.matrix @ Vector((0.0, b.length, 0.0))
        max_err = max(max_err, (p_tail - T[tail_key]).length)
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

    # Reset pose so fingers and other non-animated bones stay neutral.
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion()
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    hand_template = collect_hand_template(arm_obj, args.hand_pose)
    print(f"Hand pose template: {args.hand_pose} ({len(hand_template)} finger bones)")

    from pose3d import derived_3d_for_bake, max_bone_error
    use_3d_count = sum(1 for pf in data["frames"] if pf.get("keypoints3d")) if not args.no_3d else 0
    print(f"3D fixed-bone-length frames: {use_3d_count}/{len(data['frames'])}")
    root_u = data["frames"][0]["keypoints"]["pelvis"][0]

    errors = []
    frame_numbers = []
    prev_q: dict[str, Quaternion] = {}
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
        Q, M = solve_pose(arm_obj.data, T, targets)
        # Keep quaternion hemisphere consistent between consecutive keys.
        for name in animated:
            q = Q[name]
            if name in prev_q and q.dot(prev_q[name]) < 0:
                q.negate()
                Q[name] = q
            prev_q[name] = q.copy()
        apply_pose(arm_obj, T, Q, M)
        err = measure_error(arm_obj, T, targets)
        errors.append(err)
        for b in arm_obj.data.bones:
            if b.name not in animated:
                continue
            pb = arm_obj.pose.bones[b.name]
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=b.name)
            if b.parent is None or b.name in HIP_OFFSET_BONES:
                pb.keyframe_insert(data_path="location", frame=frame, group=b.name)
        # Finger curl from the library hand-pose template (hemisphere-continuous).
        for bname, q in hand_template.items():
            pb = arm_obj.pose.bones[bname]
            if bname in prev_hand_q and q.dot(prev_hand_q[bname]) < 0:
                q = -q
            prev_hand_q[bname] = q.copy()
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bname)
        print(f"frame {frame:7.2f}  t={t_ms:8.2f}ms  scale={scale:.1f}  joint_err={err:.4f}m"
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
          f"max joint error {max(errors):.4f}m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fixed-bone-length 3D joint solver for InsideBoy video->Blender retargeting.

The recognition prior is the canonical 1.62 m arms-down InsideBoy skeleton from
reference_rig.py (BONE_LENGTHS / REST3D below).  Baking into the actual .blend
armatures is handled by bake_poses_to_blender.py via a uniform rig scale.
A 2D keypoint detection only gives an X/Z projection, so a naive 2.5D mapping
stretches or squashes limbs whenever the projected segment is shorter/longer
than the physical bone.  This module solves 3D joint positions that:

  * satisfy every bone length exactly (distance constraints),
  * stay as close as possible to the 2D video projection in X/Z,
  * put the foreshortened component into depth (Y) instead of stretching,
  * keep a stable ground contact and an in-place root.

It also supports direct 3D editing with bone-length projection, and projecting
3D joints back to 2D normalized image coordinates so the UI can keep both views
synchronized.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Active recognition prior (INSIDE_RIG_PRIOR=legacy|table, default legacy).
# 'legacy' matches the existing .blend T-pose rigs and annotated poses.json;
# 'table' is the 1.62 m arms-down canonical skeleton in reference_rig.py.
from reference_rig import (
    ACTIVE_PRIOR, BONE_LENGTHS, CLEARANCE_FALLBACK, CLEARANCE_RANGE,
    EDGES, HIP_RATIO_MIN, HIP_TARGET_HALF, REST3D, TARGET_Y as _TARGET_Y,
)

_PELVIS_TO_HEAD = REST3D["head_top"][2] - REST3D["pelvis"][2]

EDGE_LENGTHS: list[tuple[str, str, float]] = []
for _a, _b, _bone in EDGES:
    if _bone in BONE_LENGTHS:
        _len = BONE_LENGTHS[_bone]
    else:
        _len = float(np.linalg.norm(np.array(REST3D[_b]) - np.array(REST3D[_a])))
    EDGE_LENGTHS.append((_a, _b, _len))
# Human hip width ≈ 0.80–0.85 of shoulder width (rest 0.1057 / 0.1791 = 0.59
# was visibly too narrow).  Lateral half-width used as the default target.
# Body-relative bounds for interactive hip edits.  There is no rigid pelvis->hip
# bone, so without these limits a dragged hip can be placed anywhere (and the
# leg chain just stretches after it).  All bounds scale with the CURRENT frame's
# shoulder width, so they follow the character's proportions rather than the
# rest skeleton.  Values are chosen to cover all existing hand-adjusted frames.
HIP_RATIO_MAX = 1.15       # max total hip width / shoulder width
HIP_X_RATIO = 0.75         # max |hip.x - pelvis.x| / shoulder_half
HIP_Z_MIN_RATIO = -1.10    # min (hip.z - pelvis.z) / shoulder_half
HIP_Z_MAX_RATIO = 0.30     # max (hip.z - pelvis.z) / shoulder_half
HIP_MID_RATIO = 0.28       # max |hip midpoint - pelvis.y| / shoulder_half
HIP_OPPOSITE_FOLLOW = 0.25 # fraction of lateral drag transferred to the other hip
HIP_PELVIS_FOLLOW = 0.08   # fraction of lateral drag transferred to the pelvis
HIP_PELVIS_MAX_SHIFT = 0.010

ALL_JOINTS: tuple[str, ...] = tuple(REST3D.keys())
_JIDX: dict[str, int] = {k: i for i, k in enumerate(ALL_JOINTS)}
# Hand bones have no 2D anchor: keep them extending the forearm direction so
# the wrist never folds back onto the arm (which would curl all 30 finger bones).
_HAND_CHAINS: list[tuple[int, int, int, float]] = [
    (_JIDX[f"elbow_{s}"], _JIDX[f"wrist_{s}"], _JIDX[f"hand_end_{s}"],
     BONE_LENGTHS[f"Hand.{s.upper()}"])
    for s in ("l", "r")
]

# 2D keypoint name -> 3D joint used as positional anchor.
KP2_TO_JOINT3: dict[str, str] = {
    "head_top": "head_top", "head": "head", "neck": "neck",
    "shoulder_l": "shoulder_l", "shoulder_r": "shoulder_r",
    "elbow_l": "elbow_l", "elbow_r": "elbow_r",
    "wrist_l": "wrist_l", "wrist_r": "wrist_r",
    "pelvis": "pelvis", "hip_l": "hip_l", "hip_r": "hip_r",
    "knee_l": "knee_l", "knee_r": "knee_r",
    "ankle_l": "ankle_l", "ankle_r": "ankle_r",
    "toe_l": "toe_base_l", "toe_r": "toe_base_r",
}

# 2D-keypoint-name skeleton topology shared with the UI so the 3D viewport
# shows the exact same 18 joints / connections as the 2D video overlay.
# (head is connected to neck/head_top even though it is a derived midpoint;
#  toe_l/r map to toe_base_l/r instead of exposing extra toe_end joints.)
DISPLAY_EDGES: list[tuple[str, str]] = [
    ("head_top", "head"), ("head", "neck"), ("neck", "pelvis"),
    ("neck", "shoulder_l"), ("neck", "shoulder_r"), ("shoulder_l", "shoulder_r"),
    ("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"), ("elbow_r", "wrist_r"),
    ("pelvis", "hip_l"), ("pelvis", "hip_r"), ("hip_l", "hip_r"),
    ("hip_l", "knee_l"), ("knee_l", "ankle_l"), ("ankle_l", "toe_l"),
    ("hip_r", "knee_r"), ("knee_r", "ankle_r"), ("ankle_r", "toe_r"),
]

# Internal rig joints needed for exact bone lengths, not exposed as 2D points.
DERIVED_JOINTS: tuple[str, ...] = tuple(
    k for k in ALL_JOINTS if k not in set(KP2_TO_JOINT3.values()))

# Anchor weights (X/Z fit) and lateral depth targets for PBD.
from reference_rig import CHEST_ANCHOR_W  # noqa: E402

_ANCHOR_W: dict[str, float] = {
    "pelvis": 1.00, "neck": 1.00, "head_top": 1.00,
    "shoulder_l": 0.85, "shoulder_r": 0.85,
    "elbow_l": 0.75, "elbow_r": 0.75,
    "wrist_l": 1.00, "wrist_r": 1.00,
    "hip_l": 0.85, "hip_r": 0.85,
    "knee_l": 0.80, "knee_r": 0.80,
    "ankle_l": 1.00, "ankle_r": 1.00,
    "toe_base_l": 1.00, "toe_base_r": 1.00,
}
if CHEST_ANCHOR_W > 0:
    _ANCHOR_W["chest"] = CHEST_ANCHOR_W

GROUND_Z = REST3D["toe_end_l"][2]
# Height of the ankle joint above the ground in the reference skeleton (~4 cm).
# The ankle keypoint is a joint, not a contact point: when a foot is flat the
# sole under the heel touches the ground while the ankle sits this much above
# it.  Treating the lowest of (ankle, toe) as the ground line dragged the whole
# character down by up to ANKLE_SOLE (~6-8 cm on the rig) on flat-foot frames,
# which read as a permanent crouch.  See `_ground_v` / `_ground_shift`.
ANKLE_SOLE = float(REST3D["ankle_l"][2] - GROUND_Z)
_EIDX = [(_JIDX[a], _JIDX[b], L) for a, b, L in EDGE_LENGTHS]
_Y_VEC = np.array([_TARGET_Y[k] for k in ALL_JOINTS], dtype=np.float64)
_REST_VEC = np.array([REST3D[k] for k in ALL_JOINTS], dtype=np.float64)


def _ground_v(kp: dict, scale: float) -> float:
    """Image-space ground line v (normalized) for the requested 2D->3D scale.

    For each foot the lowest contact candidate is either the toe (forefoot /
    toe-off) or the heel under the ankle (ankle keypoint raised by its rest
    height above the sole).  The ground line is the largest (lowest on screen)
    of those candidates across both feet.
    """
    off = ANKLE_SOLE / max(float(scale), 1e-4)
    return max(float(kp["ankle_l"][1]) + off, float(kp["ankle_r"][1]) + off,
               float(kp["toe_l"][1]), float(kp["toe_r"][1]))


def joint_dict(P: np.ndarray) -> dict[str, list[float]]:
    return {k: [round(float(P[_JIDX[k], 0]), 5),
                round(float(P[_JIDX[k], 1]), 5),
                round(float(P[_JIDX[k], 2]), 5)] for k in ALL_JOINTS}


def dict_to_joints(d: dict[str, Any]) -> np.ndarray:
    P = _REST_VEC.copy()
    for k, v in d.items():
        if k in _JIDX and v is not None:
            P[_JIDX[k]] = np.asarray(v, dtype=np.float64)[:3]
    return P


def max_bone_error(joints: dict[str, Any] | np.ndarray) -> float:
    P = joints if isinstance(joints, np.ndarray) else dict_to_joints(joints)
    return max(abs(float(np.linalg.norm(P[b] - P[a])) - L) for a, b, L in _EIDX)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = axis / max(float(np.linalg.norm(axis)), 1e-9)
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _rigid_hips(P: np.ndarray, strength: float = 1.0, skip: tuple[str, ...] = (),
                base: np.ndarray | None = None) -> None:
    """Thigh heads follow Pelvis rotation while keeping their *current* offset.

    Pelvis rotation is determined by the pelvis->pelvis_tail direction.  The
    offset from pelvis to each hip is taken from `base` (default: P itself),
    NOT from the rest skeleton, so a hip width / position the user adjusted
    never snaps back when the other side or pelvis is edited.
    """
    ip, it = _JIDX["pelvis"], _JIDX["pelvis_tail"]
    d = P[it] - P[ip]
    n = float(np.linalg.norm(d))
    if n < 1e-8:
        return
    z = np.array([0.0, 0.0, 1.0])
    dn = d / n
    axis = np.cross(z, dn)
    ang = math.atan2(float(np.linalg.norm(axis)), float(np.dot(z, dn)))
    R = _rodrigues(axis, ang)
    B = P if base is None else base
    for s in ("l", "r"):
        if f"hip_{s}" in skip:
            continue
        ih = _JIDX[f"hip_{s}"]
        want = P[ip] + R @ (B[ih] - B[ip])
        P[ih] += strength * (want - P[ih])


def _derive_toe_tips(P: np.ndarray) -> None:
    """Derive toe tips independently of Foot so Blender's Foot/Toe aren't collinear.

    The single 2D 'toe' keypoint anchors toe_base (ball of foot = Foot tail).
    Toe tip is unanchored: it lies flat forward when the ball is near the ground
    and relaxes forward-down when the foot is lifted.
    """
    toe_len = BONE_LENGTHS["Toe.L"]
    for s in ("l", "r"):
        ia, ib, it = _JIDX[f"ankle_{s}"], _JIDX[f"toe_base_{s}"], _JIDX[f"toe_end_{s}"]
        fd = P[ib] - P[ia]
        n = float(np.linalg.norm(fd))
        if n < 1e-8:
            continue
        fdir = fd / n
        grounded = float(np.clip((GROUND_Z + 0.07 - P[ib, 2]) / 0.07, 0.0, 1.0))
        w = 0.55 + 0.35 * grounded  # 0.55 in air -> 0.90 on ground
        forward = np.array([1.0 if fdir[0] >= 0 else -1.0, 0.0, 0.0])
        d = (1.0 - w) * fdir + w * forward
        dn = float(np.linalg.norm(d))
        P[it] = P[ib] + (d / dn if dn > 1e-8 else fdir) * toe_len


def _project_lengths(P: np.ndarray, anchor_w: np.ndarray, iters: int = 100,
                     alpha: float = 0.35, beta: float = 0.22,
                     target: np.ndarray | None = None,
                     root_pin: bool = True,
                     rigid_hips: bool = False,
                     hip_skip: tuple[str, ...] = (),
                     pin_joints: tuple[str, ...] = (),
                     hip_base: np.ndarray | None = None) -> np.ndarray:
    """Position-based dynamics: soft anchors + exact bone distance constraints.

    `target` holds desired X/Z/Y positions; `anchor_w` >= 0 pulls towards it.
    The pelvis root has zero inverse mass so it stays fixed during iterations.
    `pin_joints` are frozen bit-exact at their input positions (user-edited).
    """
    P = P.copy()
    n = len(ALL_JOINTS)
    inv_mass = np.ones(n, dtype=np.float64)
    if root_pin:
        inv_mass[_JIDX["pelvis"]] = 0.0
    pin_idx = [_JIDX[k] for k in pin_joints if k in _JIDX]
    for i in pin_idx:
        inv_mass[i] = 0.0
    pin_snapshot = P[pin_idx].copy() if pin_idx else None
    tgt = _Y_VEC if target is None else target
    for _ in range(iters):
        # Soft anchor / depth regularization
        active = anchor_w > 0
        P[active, 0] += alpha * anchor_w[active] * (tgt[active, 0] - P[active, 0])
        P[active, 2] += alpha * anchor_w[active] * (tgt[active, 2] - P[active, 2])
        P[:, 1] += beta * (tgt[:, 1] - P[:, 1])
        # Distance constraints (two Gauss-Seidel passes)
        for _ in range(2):
            for ia, ib, L in _EIDX:
                d = P[ib] - P[ia]
                dist = float(np.linalg.norm(d))
                if dist < 1e-9:
                    continue
                wa, wb = inv_mass[ia], inv_mass[ib]
                wsum = wa + wb
                if wsum < 1e-9:
                    continue
                corr = d * ((dist - L) / dist)
                P[ia] += (wa / wsum) * corr
                P[ib] -= (wb / wsum) * corr
        # Hands are unanchored; keep them along the forearm instead of folding back.
        for ie, iw, ih, L in _HAND_CHAINS:
            fd = P[iw] - P[ie]
            n = float(np.linalg.norm(fd))
            if n > 1e-8:
                P[ih] = P[iw] + (fd / n) * L
        # Toe tips are unanchored; give Foot/Toe distinct, natural directions.
        _derive_toe_tips(P)
        if rigid_hips:
            _rigid_hips(P, skip=hip_skip, base=hip_base)
        if pin_snapshot is not None:
            P[pin_idx] = pin_snapshot
    return P


def _straighten_head_chain(P: np.ndarray) -> np.ndarray:
    """Keep neck -> head_base -> head_top collinear with exact Neck/Head lengths.

    head_base is a hidden derived joint constrained only by two sphere edges
    (neck radius Neck, head_top radius Head); the solver otherwise flips it to
    either side of the neck->head_top axis between frames (Neck/Head bones jump
    ~50 deg in Blender).  Aligning it shifts head_top radially by only ~1-2 cm.
    """
    P = P.copy()
    i_n, i_b, i_t = _JIDX["neck"], _JIDX["head_base"], _JIDX["head_top"]
    d = P[i_t] - P[i_n]
    n = float(np.linalg.norm(d))
    if n < 1e-8:
        return P
    u = d / n
    P[i_b] = P[i_n] + u * BONE_LENGTHS["Neck"]
    P[i_t] = P[i_b] + u * BONE_LENGTHS["Head"]
    P[_JIDX["head"]] = 0.5 * (P[i_b] + P[i_t])
    return P


def _ground_shift(P: np.ndarray) -> np.ndarray:
    # Contact points are the toe tips/joints and the heel under each ankle,
    # not the ankle joint itself (see ANKLE_SOLE).
    lows = []
    for s in ("l", "r"):
        lows.append(float(P[_JIDX[f"ankle_{s}"], 2]) - ANKLE_SOLE)
        lows.append(float(P[_JIDX[f"toe_base_{s}"], 2]))
        lows.append(float(P[_JIDX[f"toe_end_{s}"], 2]))
    lowest = min(lows)
    P = P.copy()
    P[:, 2] += (GROUND_Z - lowest)
    return P


# Pelvis yaw (about the vertical axis) per degree of half thigh split.
# A real run counter-rotates the pelvis against the shoulders by roughly
# +/-5-10 deg; the thigh split reaches ~+/-40 deg here -> ~+/-7 deg.
PELVIS_YAW_GAIN = 0.18


def _thigh_lean(P: np.ndarray, side: str) -> float:
    """Thigh direction angle in the sagittal plane (deg, + = forward/+X)."""
    v = P[_JIDX[f"knee_{side}"]] - P[_JIDX[f"hip_{side}"]]
    return math.degrees(math.atan2(float(v[0]), -float(v[2])))


def apply_pelvis_yaw(P: np.ndarray) -> np.ndarray:
    """Turn the pelvis about the vertical axis with the stride.

    In a pure side view both hip keypoints project onto almost the same X, so
    the 2D->3D solve has no signal for pelvis rotation and leaves the hip line
    square (0 deg) while the shoulder line visibly twists with the arm swing.
    That made the baked run look rigid at the hips.  Running gait
    counter-rotates the pelvis against the shoulders: the hip on the
    leading-leg side swings forward.  Drive the missing yaw from the solved
    thigh split so the hip line turns ~+/-7 deg toward the leading leg, then
    restore exact leg bone lengths / ground contact with the hip sockets pinned.
    """
    lean_l = _thigh_lean(P, "l")
    lean_r = _thigh_lean(P, "r")
    yaw = math.radians(PELVIS_YAW_GAIN * 0.5 * (lean_l - lean_r))
    if abs(yaw) < 1e-4:
        return P
    out = P.copy()
    center = out[_JIDX["pelvis"]].copy()
    R = _rodrigues(np.array([0.0, 0.0, 1.0]), yaw)
    for k in ("hip_l", "hip_r"):
        i = _JIDX[k]
        out[i] = center + R @ (out[i] - center)
    out = _project_lengths(out, np.zeros(len(ALL_JOINTS)), iters=12,
                           alpha=0.0, beta=0.0, target=out, rigid_hips=False,
                           pin_joints=("hip_l", "hip_r"))
    out = _ground_shift(out)
    return out


def _initial_layout(anchors: dict[str, np.ndarray], P: np.ndarray) -> np.ndarray:
    """Initialize joints from anchors, then enforce lengths top-down once."""
    P = P.copy()
    for k, v in anchors.items():
        P[_JIDX[k]] = v
    # For the arms-down table prior, chest is the shoulder-line joint: anchor it
    # at the shoulder midpoint so a compressed 2D torso cannot fold the neck
    # backwards below the chest.  Legacy prior keeps its original behavior.
    if CHEST_ANCHOR_W > 0:
        P[_JIDX["chest"]] = 0.5 * (P[_JIDX["shoulder_l"]] + P[_JIDX["shoulder_r"]])
    for ia, ib, L in _EIDX:
        d = P[ib] - P[ia]
        if ALL_JOINTS[ib] in ("hand_end_l", "hand_end_r"):
            # Hand has no 2D anchor: extend it along the forearm direction so
            # the wrist never folds back onto the arm.
            s = ALL_JOINTS[ib][-1]
            d = P[_JIDX[f"wrist_{s}"]] - P[_JIDX[f"elbow_{s}"]]
        nrm = float(np.linalg.norm(d))
        if nrm < 1e-8:
            d = _REST_VEC[ib] - _REST_VEC[ia]
            nrm = float(np.linalg.norm(d))
        P[ib] = P[ia] + d / max(nrm, 1e-8) * L
    # head / head_base / pelvis_tail are derived midpoints where there is no anchor
    P[_JIDX["head"]] = 0.5 * (P[_JIDX["head_base"]] + P[_JIDX["head_top"]])
    return P


def solve_3d_from_2d(kp: dict[str, list[float]], facing: str = "right",
                     in_place: bool = True, first_pelvis_u: float | None = None,
                     root_motion: bool = False) -> dict[str, Any]:
    """Solve exact-bone-length 3D joints from normalized 2D keypoints.

    Returns {'joints': {...}, 'scale': m_per_norm_unit, 'u0': ..., 'ground_v': ...,
             'facing': ..., 'bone_error': ...}.
    """
    u = lambda k: float(kp[k][0])
    v = lambda k: float(kp[k][1])
    facing_sign = 1.0 if facing == "right" else -1.0
    u0 = u("pelvis") if first_pelvis_u is None else float(first_pelvis_u)

    # Robust scale from head_top -> pelvis (rest 0.880 m); refine by search below.
    torso2d = abs(v("head_top") - v("pelvis"))
    scale0 = _PELVIS_TO_HEAD / max(torso2d, 0.04)
    scale0 = float(np.clip(scale0, 1.2, 6.0))
    root_x = 0.0 if in_place or not root_motion else (u("pelvis") - u0) * scale0 * facing_sign

    aw = np.zeros(len(ALL_JOINTS), dtype=np.float64)
    for k2, j3 in KP2_TO_JOINT3.items():
        if j3 in _ANCHOR_W:
            aw[_JIDX[j3]] = _ANCHOR_W[j3]
    # The pelvis root is pinned; its Z anchor is applied via a temporary target offset.
    aw[_JIDX["pelvis"]] = 0.0

    best: tuple[float, np.ndarray, float, float] | None = None
    for s in scale0 * np.linspace(0.80, 1.25, 10):
        gv = _ground_v(kp, s)

        def x_of(k: str) -> float:
            return (u(k) - u("pelvis")) * s * facing_sign + root_x

        def z_of(k: str) -> float:
            return (gv - v(k)) * s + GROUND_Z

        tgt = np.zeros((len(ALL_JOINTS), 3), dtype=np.float64)
        tgt[:, 1] = _Y_VEC
        for k2, j3 in KP2_TO_JOINT3.items():
            i = _JIDX[j3]
            tgt[i, 0] = x_of(k2)
            tgt[i, 2] = z_of(k2)
        # Derived joints get anchor-derived X/Z so the initial chain points sensibly.
        if CHEST_ANCHOR_W > 0:
            tgt[_JIDX["chest"], 0] = 0.5 * (tgt[_JIDX["shoulder_l"], 0] + tgt[_JIDX["shoulder_r"], 0])
            tgt[_JIDX["chest"], 2] = 0.5 * (tgt[_JIDX["shoulder_l"], 2] + tgt[_JIDX["shoulder_r"], 2])
        tgt[_JIDX["pelvis_tail"], 0] = 0.5 * (tgt[_JIDX["pelvis"], 0] + tgt[_JIDX["chest"], 0])
        tgt[_JIDX["pelvis_tail"], 2] = 0.5 * (tgt[_JIDX["pelvis"], 2] + tgt[_JIDX["chest"], 2])
        tgt[_JIDX["head_base"], 0] = 0.5 * (tgt[_JIDX["neck"], 0] + tgt[_JIDX["head_top"], 0])
        tgt[_JIDX["head_base"], 2] = 0.5 * (tgt[_JIDX["neck"], 2] + tgt[_JIDX["head_top"], 2])
        tgt[_JIDX["head"], 0] = tgt[_JIDX["head_top"], 0]
        tgt[_JIDX["head"], 2] = 0.5 * (tgt[_JIDX["head_base"], 2] + tgt[_JIDX["head_top"], 2])

        # Pin the root to the 2D pelvis anchor (after ground shift this becomes relative).
        P0 = _initial_layout({j3: tgt[_JIDX[j3]].copy() for j3 in KP2_TO_JOINT3.values()},
                             _REST_VEC.copy())
        P = _project_lengths(P0, aw, iters=90, target=tgt, rigid_hips=True)
        P = _ground_shift(P)

        err = 0.0
        for k2, j3 in KP2_TO_JOINT3.items():
            i = _JIDX[j3]
            w = _ANCHOR_W.get(j3, 0.5)
            err += w * ((P[i, 0] - tgt[i, 0]) ** 2 + (P[i, 2] - tgt[i, 2]) ** 2)
        err += 0.02 * float(np.sum((P[:, 1] - _Y_VEC) ** 2))
        if best is None or err < best[0]:
            best = (err, P, s, gv)

    assert best is not None
    _, P, scale, ground_v = best
    # Final exact-length polish with the solved root pinned.
    tgt_final = np.column_stack([P[:, 0], _Y_VEC, P[:, 2]])
    aw_final = np.zeros(len(ALL_JOINTS), dtype=np.float64)
    for j3, w in _ANCHOR_W.items():
        aw_final[_JIDX[j3]] = w
    aw_final[_JIDX["pelvis"]] = 0.0
    P = _project_lengths(P, aw_final, iters=40, alpha=0.25, beta=0.10, target=tgt_final, rigid_hips=True)
    P = _ground_shift(P)
    P = _project_lengths(P, np.zeros(len(ALL_JOINTS)), iters=60, alpha=0.0, beta=0.0, target=P, rigid_hips=True)
    P = _straighten_head_chain(P)
    P = apply_pelvis_yaw(P)

    # Keep in-place root X at 0 (root_motion otherwise preserves the screen trajectory).
    if in_place or not root_motion:
        P[:, 0] -= P[_JIDX["pelvis"], 0]

    return {
        "joints": joint_dict(P),
        "scale": round(float(scale), 5),
        # u0 must be THIS frame's pelvis u: 3D X is centered on the pelvis,
        # so projecting back to 2D needs the current frame's root offset.
        "u0": round(float(u("pelvis")), 5),
        "ground_v": round(float(ground_v), 5),
        "facing": facing,
        "bone_error": round(max_bone_error(P), 6),
    }


def _solve_3d_fixed_scale(kp: dict[str, list[float]], scale: float, facing: str,
                          root_x: float, u0: float, ground_v: float,
                          preserve: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, float]:
    """Solve one frame with a prescribed meters-per-normalized-unit scale.

    `preserve` pins already hand-edited joints (e.g. hip_l/hip_r) exactly so a
    later edit to the opposite side or another keypoint never resets them.
    """
    u = lambda k: float(kp[k][0])
    v = lambda k: float(kp[k][1])
    facing_sign = 1.0 if facing == "right" else -1.0
    aw = np.zeros(len(ALL_JOINTS), dtype=np.float64)
    for j3, w in _ANCHOR_W.items():
        aw[_JIDX[j3]] = w
    aw[_JIDX["pelvis"]] = 0.0

    tgt = np.zeros((len(ALL_JOINTS), 3), dtype=np.float64)
    tgt[:, 1] = _Y_VEC
    for k2, j3 in KP2_TO_JOINT3.items():
        i = _JIDX[j3]
        tgt[i, 0] = (u(k2) - u("pelvis")) * scale * facing_sign + root_x
        tgt[i, 2] = (ground_v - v(k2)) * scale + GROUND_Z
    if CHEST_ANCHOR_W > 0:
        tgt[_JIDX["chest"]] = 0.5 * (tgt[_JIDX["shoulder_l"]] + tgt[_JIDX["shoulder_r"]])
    tgt[_JIDX["pelvis_tail"]] = 0.5 * (tgt[_JIDX["pelvis"]] + tgt[_JIDX["neck"]])
    tgt[_JIDX["head_base"]] = 0.5 * (tgt[_JIDX["neck"]] + tgt[_JIDX["head_top"]])
    tgt[_JIDX["head"]] = [tgt[_JIDX["head_top"], 0], _Y_VEC[_JIDX["head"]],
                          0.5 * (tgt[_JIDX["head_base"], 2] + tgt[_JIDX["head_top"], 2])]

    P0 = _initial_layout({j3: tgt[_JIDX[j3]].copy() for j3 in KP2_TO_JOINT3.values()},
                         _REST_VEC.copy())
    preserve = {k: np.asarray(v, dtype=np.float64).copy()
                for k, v in (preserve or {}).items() if k in _JIDX}
    for k, v in preserve.items():
        P0[_JIDX[k]] = v
    pin = tuple(preserve)
    hip_skip = tuple(f"hip_{s}" for s in ("l", "r") if f"hip_{s}" in preserve)
    kwargs = dict(rigid_hips=True, hip_skip=hip_skip, pin_joints=pin)
    P = _project_lengths(P0, aw, iters=90, target=tgt, **kwargs)
    P = _ground_shift(P)
    for k, v in preserve.items():
        P[_JIDX[k]] = v
    P = _project_lengths(P, aw, iters=40, alpha=0.25, beta=0.10, target=P, **kwargs)
    P = _ground_shift(P)
    for k, v in preserve.items():
        P[_JIDX[k]] = v
    P = _project_lengths(P, np.zeros(len(ALL_JOINTS)), iters=60, alpha=0.0, beta=0.0, target=P, **kwargs)
    # PBD moves head_base/head_top; refresh the derived head and keep the head
    # chain collinear (no arbitrary side flips of the tiny Neck bone).
    P = _straighten_head_chain(P)
    if not preserve:
        P = apply_pelvis_yaw(P)
    err = 0.0
    for k2, j3 in KP2_TO_JOINT3.items():
        i = _JIDX[j3]
        err += _ANCHOR_W.get(j3, 0.5) * ((P[i, 0] - tgt[i, 0]) ** 2 + (P[i, 2] - tgt[i, 2]) ** 2)
    return P, err


def solve_3d_sequence(frames: list[dict[str, Any]], in_place: bool = True,
                      root_motion: bool = False) -> list[dict[str, Any]]:
    """Solve a whole clip with ONE shared camera scale for temporal stability."""
    if not frames:
        return []
    first_u = float(frames[0]["keypoints"]["pelvis"][0])
    facing0 = frames[0].get("facing", "right")
    sign0 = 1.0 if facing0 == "right" else -1.0
    scales0 = []
    for f in frames:
        kp = f["keypoints"]
        torso2d = abs(float(kp["head_top"][1]) - float(kp["pelvis"][1]))
        scales0.append(float(np.clip(_PELVIS_TO_HEAD / max(torso2d, 0.04), 1.2, 6.0)))
    med = float(np.median(scales0))

    def solve_all(scale: float):
        out = []
        total = 0.0
        for f in frames:
            kp = f["keypoints"]
            facing = f.get("facing", facing0)
            root_x = 0.0 if in_place or not root_motion else (float(kp["pelvis"][0]) - first_u) * scale * sign0
            ground_v = _ground_v(kp, scale)
            P, err = _solve_3d_fixed_scale(kp, scale, facing, root_x, first_u, ground_v)
            total += err
            # Per-frame pelvis u so 2D <-> 3D back-projection stays aligned.
            out.append({"P": P, "u0": float(f["keypoints"]["pelvis"][0]),
                        "ground_v": ground_v, "facing": facing})
        return total, out

    best_scale, best_out = None, None
    for s in med * np.linspace(0.80, 1.25, 9):
        total, out = solve_all(float(s))
        if best_scale is None or total < best_scale[0]:
            best_scale, best_out = (total, float(s)), out
    assert best_scale is not None and best_out is not None
    scale = best_scale[1]
    results = []
    for f, item in zip(frames, best_out):
        P = item["P"]
        if in_place or not root_motion:
            P[:, 0] -= P[_JIDX["pelvis"], 0]
        P = _straighten_head_chain(P)
        results.append({
            "joints": joint_dict(P),
            "scale": round(scale, 5),
            "u0": round(item["u0"], 5),
            "ground_v": round(item["ground_v"], 5),
            "facing": item["facing"],
            "bone_error": round(max_bone_error(P), 6),
        })
    return results


def smooth_solved_sequence(results: list[dict[str, Any]], passes: int = 2) -> None:
    """Light temporal smoothing of solved 3D joints, in place.

    RTMPose keypoint noise on the short limbs is amplified by the fixed-length
    solve near straight elbows/knees: a 3-4 px chord jitter becomes a 30-50 deg
    flexion flip between frames.  A binomial (1-2-1) filter over time applied
    to the solved joint trajectories removes most of that wobble; the skeleton
    is then projected back onto exact bone lengths.  `passes=2` attenuates a
    24-frame run cycle by only a few percent.
    """
    n = len(results)
    if n < 3 or passes < 1:
        return
    Ps = np.stack([dict_to_joints(r["joints"]) for r in results])
    sm = Ps.copy()
    for _ in range(passes):
        nxt = sm.copy()
        nxt[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
        sm = nxt
    for i, r in enumerate(results):
        P = sm[i].copy()
        P = _project_lengths(P, np.full(len(ALL_JOINTS), 0.35), iters=40,
                             alpha=0.40, beta=0.03, target=P, rigid_hips=True)
        P = _project_lengths(P, np.zeros(len(ALL_JOINTS)), iters=20,
                             alpha=0.0, beta=0.0, target=P, rigid_hips=True)
        P = _straighten_head_chain(P)
        P[:, 0] -= P[_JIDX["pelvis"], 0]
        r["joints"] = joint_dict(P)
        r["bone_error"] = round(max_bone_error(P), 6)


def constrain_hip_drag(current: dict[str, Any], desired: dict[str, Any],
                       edited: Any, preserve: Any = ()) -> dict[str, Any]:
    """Limit a manual hip drag to body-relative anatomical bounds and couple joints.

    `current` is the pose before the drag, `desired` has the dragged hip at the
    cursor.  Because InsideBoy has no pelvis->hip bone, hip width is a pose-space
    offset: we clamp it against the CURRENT frame's shoulder width and pelvis,
    let the opposite hip follow part of a lateral change (unless it was already
    hand-adjusted, in which case it stays pinned and only the dragged hip is
    clamped relative to it), and let the pelvis follow slightly.  All bounds are
    expressed relative to the current body so they never snap back to REST.
    """
    edited = set(expand_edit_keys(edited))
    hip = next((k for k in ("hip_l", "hip_r") if k in edited), None)
    if hip is None:
        return desired
    side = 1.0 if hip == "hip_l" else -1.0
    other = "hip_r" if side > 0 else "hip_l"
    preserve = set(expand_edit_keys(preserve))
    cur = {k: np.asarray(v, dtype=np.float64) for k, v in current.items()}
    out = {k: np.asarray(v, dtype=np.float64).copy() for k, v in desired.items()}
    P = cur["pelvis"]
    sh_w = float(np.linalg.norm(cur["shoulder_l"] - cur["shoulder_r"]))
    sh_h = max(sh_w * 0.5, 0.04)
    half_min, half_max = HIP_RATIO_MIN * sh_h, HIP_RATIO_MAX * sh_h
    w_min, w_max = HIP_RATIO_MIN * sh_w, HIP_RATIO_MAX * sh_w
    mid_lim = HIP_MID_RATIO * sh_h

    P_des = out["pelvis"]
    off = out[hip] - P_des
    lat = float(np.clip(off[1] * side, half_min, half_max))
    off[0] = float(np.clip(off[0], -HIP_X_RATIO * sh_h, HIP_X_RATIO * sh_h))
    off[2] = float(np.clip(off[2], HIP_Z_MIN_RATIO * sh_h, HIP_Z_MAX_RATIO * sh_h))
    cur_lat = float((cur[hip][1] - P[1]) * side)
    cur_other_lat = float((cur[other][1] - P[1]) * (-side))
    d_lat = lat - cur_lat

    if other not in preserve:
        o_off = cur[other] - P
        o_lat = float(np.clip(cur_other_lat + HIP_OPPOSITE_FOLLOW * d_lat,
                              half_min, half_max))
        total = lat + o_lat
        if total > w_max:
            excess = (total - w_max) * 0.5
            lat -= excess
            o_lat -= excess
        elif total < w_min:
            deficit = (w_min - total) * 0.5
            lat += deficit
            o_lat += deficit
        mid = 0.5 * (lat - o_lat)
        if abs(mid) > mid_lim:
            corr = math.copysign(abs(mid) - mid_lim, mid) * 2.0
            lat -= corr
            o_lat += corr
        lat = float(np.clip(lat, half_min, half_max))
        o_lat = float(np.clip(o_lat, half_min, half_max))
        shift = float(np.clip(HIP_PELVIS_FOLLOW * d_lat * side,
                              -HIP_PELVIS_MAX_SHIFT, HIP_PELVIS_MAX_SHIFT))
        out["pelvis"] = P + np.array([0.0, shift, 0.0])
        out[other] = P + np.array([o_off[0], -o_lat * side, o_off[2]])
    else:
        # The other hip was hand-adjusted: keep it bit-exact and bound this hip
        # against it (total width + symmetry), never pulling the other side back.
        o_lat = cur_other_lat
        lo = max(half_min, w_min - o_lat, o_lat - 2.0 * mid_lim)
        hi = min(half_max, w_max - o_lat, o_lat + 2.0 * mid_lim)
        lat = float(np.clip(lat, min(lo, hi), max(lo, hi)))

    out[hip] = out["pelvis"] + np.array([off[0], lat * side, off[2]])

    # 3D hip-width cap (anatomy_audit measures Euclidean hip_l<->hip_r): large
    # fore/aft offsets can make the 3D width exceed the limit even when the
    # lateral Y separation is inside it.  Shrink lateral separation as needed.
    dx = float(out[hip][0] - out[other][0])
    dz = float(out[hip][2] - out[other][2])
    sep_max = math.sqrt(max(w_max ** 2 - dx ** 2 - dz ** 2, 0.0))
    sep_min = math.sqrt(max(w_min ** 2 - dx ** 2 - dz ** 2, 0.0))
    sep = float((out[hip][1] - out[other][1]) * side)
    sep = float(np.clip(sep, min(sep_min, sep_max), sep_max))
    delta = sep - float((out[hip][1] - out[other][1]) * side)
    if abs(delta) > 1e-9:
        if other in preserve:
            out[hip][1] = float(np.clip(out[hip][1] + delta * side,
                                        P[1] + half_min * side, P[1] + half_max * side))
        else:
            out[hip][1] = float(np.clip(out[hip][1] + 0.5 * delta * side,
                                        P[1] + half_min * side, P[1] + half_max * side))
            out[other][1] = float(np.clip(out[other][1] - 0.5 * delta * side,
                                          P[1] - half_max * side, P[1] - half_min * side))
    return {k: [round(float(v[0]), 6), round(float(v[1]), 6), round(float(v[2]), 6)]
            for k, v in out.items()}


def enforce_bone_lengths(joints3d: dict[str, Any], edited: list[str] | None = None,
                         preserve: list[str] | None = None) -> dict[str, Any]:
    """Project a user-edited 3D pose onto the exact fixed-bone-length manifold.

    Edited joints are pinned (zero inverse mass), so a dragged or typed 3D
    coordinate is honored exactly while the rest of the skeleton adjusts.
    `preserve` pins earlier hand-edited joints (e.g. the opposite hip).
    """
    P = dict_to_joints(joints3d)
    aw = np.full(len(ALL_JOINTS), 0.35, dtype=np.float64)
    edited = [k for k in (edited or []) if k in _JIDX]
    for k in edited:
        aw[_JIDX[k]] = 1.0
    if "pelvis" not in edited:
        aw[_JIDX["pelvis"]] = 0.0
    pin = tuple(sorted(set(edited) | {k for k in (preserve or []) if k in _JIDX}))
    hip_skip = tuple(f"hip_{s}" for s in ("l", "r") if f"hip_{s}" in pin)
    P = _project_lengths(P, aw, iters=120, alpha=0.45, beta=0.04, target=P,
                         rigid_hips=True, hip_skip=hip_skip, pin_joints=pin)
    P = _project_lengths(P, np.zeros(len(ALL_JOINTS)), iters=15, alpha=0.0, beta=0.0,
                         target=P, rigid_hips=True, hip_skip=hip_skip, pin_joints=pin)
    if "head" not in edited:
        if "neck" not in edited and "head_top" not in edited:
            P = _straighten_head_chain(P)
        else:
            P[_JIDX["head"]] = 0.5 * (P[_JIDX["head_base"]] + P[_JIDX["head_top"]])
    return joint_dict(P)


def project_3d_to_2d(joints3d: dict[str, Any], pose3d_meta: dict[str, Any]) -> dict[str, list[float]]:
    """Project edited 3D joints back to normalized 2D image coordinates."""
    P = dict_to_joints(joints3d)
    scale = max(float(pose3d_meta.get("scale", 2.5)), 1e-4)
    u0 = float(pose3d_meta.get("u0", 0.5))
    ground_v = float(pose3d_meta.get("ground_v", 0.7))
    facing_sign = 1.0 if pose3d_meta.get("facing", "right") == "right" else -1.0
    root_x = float(P[_JIDX["pelvis"], 0])
    out: dict[str, list[float]] = {}
    for k2, j3 in KP2_TO_JOINT3.items():
        i = _JIDX[j3]
        u = (P[i, 0] - root_x) / (scale * facing_sign) + u0
        v = ground_v - (P[i, 2] - GROUND_Z) / scale
        out[k2] = [round(float(np.clip(u, 0.0, 1.0)), 5),
                   round(float(np.clip(v, 0.0, 1.0)), 5)]
    return out


def rig_info() -> dict[str, Any]:
    """Metadata sent to the UI for 3D rendering and bone-length enforcement."""
    return {
        "joints": {k: list(REST3D[k]) for k in ALL_JOINTS},
        "edges": [{"a": a, "b": b, "length": round(L, 5), "bone": bone}
                  for (a, b, bone), (_, _, L) in zip(EDGES, EDGE_LENGTHS)],
        "display_edges": [[a, b] for a, b in DISPLAY_EDGES],
        "derived_joints": list(DERIVED_JOINTS),
        "kp_to_joint": KP2_TO_JOINT3,
        "ground_z": GROUND_Z,
    }


def derived_3d_for_bake(joints3d: dict[str, Any]) -> dict[str, Any]:
    """Fill derived joints required by bake_poses_to_blender.py if absent."""
    P = dict_to_joints(joints3d)
    d = joint_dict(P)
    d["head"] = [
        round(0.5 * (P[_JIDX["head_base"], 0] + P[_JIDX["head_top"], 0]), 5),
        round(0.5 * (P[_JIDX["head_base"], 1] + P[_JIDX["head_top"], 1]), 5),
        round(0.5 * (P[_JIDX["head_base"], 2] + P[_JIDX["head_top"], 2]), 5),
    ]
    return d


# ---------------------------------------------------------------------------
# Post-manual-edit polish: clean up side effects of dragging WITHOUT overriding
# the user's intent.  Every manually edited 2D keypoint / 3D joint is frozen.
# ---------------------------------------------------------------------------

def expand_edit_keys(keys: Any) -> set[str]:
    """Expand edited 2D keypoint names and 3D joint names to both namespaces."""
    out: set[str] = set()
    for k in keys or ():
        if k in _JIDX:
            out.add(k)
        if k in KP2_TO_JOINT3:
            out.add(KP2_TO_JOINT3[k])
    for k2, j3 in KP2_TO_JOINT3.items():
        if j3 in out:
            out.add(k2)
    return out


def polish_joints3d(joints3d: dict[str, Any], pinned: Any = (),
                    y_regularize: float = 0.0) -> dict[str, Any]:
    """Project a pose onto exact bone lengths while honoring pinned joints.

    Only unanchored derived joints (hand_end, toe_end, head, hip offsets) and
    unpinned joints are adjusted; pinned joints have zero inverse mass in PBD
    so their coordinates survive bit-for-bit (up to rounding).
    """
    P = dict_to_joints(joints3d)
    pin = tuple(sorted(expand_edit_keys(pinned) & set(ALL_JOINTS)))
    if y_regularize > 0.0:
        for k in ALL_JOINTS:
            if k in pin:
                continue
            i = _JIDX[k]
            delta = (_Y_VEC[i] - P[i, 1]) * y_regularize
            P[i, 1] += float(np.clip(delta, -0.025, 0.025))
    # Pure minimum-displacement distance projection: no anchor pull-back, so
    # frames that already satisfy bone lengths stay bit-for-bit unchanged.
    hip_skip = tuple(f"hip_{s}" for s in ("l", "r") if f"hip_{s}" in pin)
    P = _project_lengths(P, np.zeros(len(ALL_JOINTS)), iters=220, alpha=0.0, beta=0.0,
                         target=P, rigid_hips=True, hip_skip=hip_skip, pin_joints=pin)
    # 'head' has no edge constraint; keep it centered between head_base/head_top
    # unless the user explicitly edited it.
    if "head" not in pin:
        P[_JIDX["head"]] = 0.5 * (P[_JIDX["head_base"]] + P[_JIDX["head_top"]])
    return joint_dict(P)


def _despike_series(vals: list[np.ndarray], protected: set[int],
                    thresh: float, max_shift: float, blend: float = 0.85):
    """Correct only isolated single-frame spikes on unprotected joints."""
    out = [v.copy() for v in vals]
    fixes: list[tuple[int, float]] = []
    for i in range(1, len(out) - 1):
        if i in protected:
            continue
        d1 = out[i] - out[i - 1]
        d2 = out[i] - out[i + 1]
        # Isolated spike = deviation from both neighbors in the same direction,
        # clearly larger than the neighbors' own step (preserves fast gait).
        if float(np.dot(d1, d2)) <= 0.0:
            continue
        dev = 0.5 * (d1 + d2)
        mag = float(np.linalg.norm(dev))
        if mag < thresh or mag < 1.6 * float(np.linalg.norm(vals[i + 1] - vals[i - 1])):
            continue
        shift = -dev * blend
        sn = float(np.linalg.norm(shift))
        if sn > max_shift:
            shift *= max_shift / sn
        out[i] += shift
        fixes.append((i, round(float(np.linalg.norm(shift)), 5)))
    return out, fixes


# Per-joint temporal smoothing factor: low-res pose estimation jitters most in
# the head/neck/chest, while real arm/leg swing must be preserved.
SMOOTH_FACTORS: dict[str, float] = {
    "head_top": 1.0, "head": 1.0, "head_base": 1.0, "neck": 1.0, "chest": 1.0,
    "shoulder_l": 1.0, "shoulder_r": 1.0,
    "pelvis_tail": 0.6, "hip_l": 0.5, "hip_r": 0.5, "pelvis": 0.4,
    "elbow_l": 0.3, "elbow_r": 0.3, "wrist_l": 0.3, "wrist_r": 0.3,
    "hand_end_l": 0.3, "hand_end_r": 0.3,
    "knee_l": 0.3, "knee_r": 0.3, "ankle_l": 0.25, "ankle_r": 0.25,
    "toe_base_l": 0.25, "toe_base_r": 0.25, "toe_end_l": 0.25, "toe_end_r": 0.25,
}


def smooth_sequence(frames: list[dict[str, Any]], strength: str = "standard") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Temporally smooth noisy 3D joints while preserving bone lengths and gait.

    Neck/head/chest are smoothed strongly, limbs only lightly.  Each frame is
    projected back onto the exact fixed-bone-length manifold and re-projected to
    2D so both representations stay synchronized.
    """
    n = len(frames)
    if n < 3:
        raise ValueError("时序平滑至少需要 3 帧")
    if strength not in ("standard", "conservative"):
        raise ValueError(f"未知平滑强度: {strength}")
    base_w = 0.25 if strength == "standard" else 0.15
    iters = 2 if strength == "standard" else 1

    def neck_bend(j3):
        a = np.asarray(j3["neck"]) - np.asarray(j3["chest"])
        b = np.asarray(j3["head_top"]) - np.asarray(j3["neck"])
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b) / (na * nb))))))

    bends_before = [neck_bend(f["keypoints3d"]) for f in frames]
    err_before = max((max_bone_error(f["keypoints3d"]) for f in frames), default=0.0)

    series = {k: [np.asarray(f["keypoints3d"][k], dtype=np.float64).copy() for f in frames]
              for k in ALL_JOINTS if all(k in f["keypoints3d"] for f in frames)}
    for _ in range(iters):
        for k, vals in series.items():
            w = base_w * SMOOTH_FACTORS.get(k, 0.3)
            out = [v.copy() for v in vals]
            for i in range(1, n - 1):
                out[i] = (1 - 2 * w) * vals[i] + w * (vals[i - 1] + vals[i + 1])
            out[0] = (1 - w) * vals[0] + w * vals[1]
            out[-1] = (1 - w) * vals[-1] + w * vals[-2]
            series[k] = out

    out_frames, shifts = [], []
    for i, f in enumerate(frames):
        J = {k: [float(c) for c in series[k][i]] for k in series}
        J = enforce_bone_lengths(J)
        meta = dict(f.get("pose3d") or {})
        kp = project_3d_to_2d(J, meta) if meta else dict(f["keypoints"])
        shift = max((float(np.linalg.norm(np.asarray(J[k]) - np.asarray(f["keypoints3d"][k])))
                     for k in J if k in f["keypoints3d"]), default=0.0)
        shifts.append(round(shift, 5))
        out_frames.append({"keypoints": kp, "keypoints3d": J,
                           "pose3d": meta, "facing": f.get("facing", "right")})

    bends_after = [neck_bend(f["keypoints3d"]) for f in out_frames]
    err_after = max((max_bone_error(f["keypoints3d"]) for f in out_frames), default=0.0)
    span = lambda xs: round(max(xs) - min(xs), 2)
    report = {
        "mode": "smooth", "strength": strength, "frames": n,
        "neck_bend_span_before": span(bends_before),
        "neck_bend_span_after": span(bends_after),
        "neck_bend_range_before": [round(min(bends_before), 1), round(max(bends_before), 1)],
        "neck_bend_range_after": [round(min(bends_after), 1), round(max(bends_after), 1)],
        "bone_error_before": round(err_before, 6),
        "bone_error_after": round(err_after, 6),
        "max_shift_3d": max(shifts, default=0.0),
        "changed_frames": [i for i, s in enumerate(shifts) if s > 1e-4],
    }
    return out_frames, report


def polish_sequence(frames: list[dict[str, Any]],
                    manual_edits: dict[str, Any] | None = None,
                    strength: str = "standard", scope: str = "all",
                    index: int = 0,
                    freeze_all_2d: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Polish a clip while freezing every manually edited 2D/3D point.

    Returns (updated_frames, report).  `frames` entries are
    {'keypoints':..., 'keypoints3d':..., 'pose3d':..., 'facing':...}.
    """
    n = len(frames)
    manual_edits = manual_edits or {}
    edited_per_frame: list[set[str]] = [
        expand_edit_keys(manual_edits.get(str(i), ())) for i in range(n)]
    target_idx = set(range(n)) if scope == "all" else {
        i for i in (index,) if 0 <= i < n}
    standard = strength == "standard"
    y_reg = 0.15 if standard else 0.0

    orig_kp = [{k: [float(v[0]), float(v[1])] for k, v in f["keypoints"].items()}
               for f in frames]
    orig_j3 = [{k: [float(c) for c in v] for k, v in f["keypoints3d"].items()}
               for f in frames]

    # Optional conservative de-spiking of 2D anchors that were NOT hand-edited.
    kp_target = [dict(k) for k in orig_kp]
    jump_fixes: list[dict[str, Any]] = []
    if standard and not freeze_all_2d and n >= 3:
        for k in KP2_TO_JOINT3:
            if k not in orig_kp[0]:
                continue
            series = [np.asarray(orig_kp[i][k], dtype=np.float64) for i in range(n)]
            protected = {i for i in range(n)
                         if (k in edited_per_frame[i] or
                             KP2_TO_JOINT3.get(k, k) in edited_per_frame[i])}
            fixed, fixes = _despike_series(series, protected, 0.045, 0.006)
            for i, dist in fixes:
                if i in target_idx:
                    kp_target[i][k] = [round(float(fixed[i][0]), 5),
                                       round(float(fixed[i][1]), 5)]
                    jump_fixes.append({"frame": i, "key": k, "shift": dist})

    out_frames = [dict(f) for f in frames]
    max_bone_before = max((max_bone_error(orig_j3[i]) for i in range(n)), default=0.0)
    max_bone_after = 0.0
    max_shift_2d = 0.0
    max_shift_3d = 0.0
    derived_changed = 0
    protected_2d = 0
    protected_3d = 0
    changed_frames = []

    for i in range(n):
        kp_o, j3_o = orig_kp[i], orig_j3[i]
        kp_t = kp_target[i]
        meta = dict(frames[i].get("pose3d") or {})
        pin2 = (set(orig_kp[i]) if freeze_all_2d else
                {k for k in edited_per_frame[i] if k in orig_kp[i]})
        pin3 = {k for k in edited_per_frame[i] if k in ALL_JOINTS}
        if freeze_all_2d:
            pin3 |= set(KP2_TO_JOINT3.values())
        protected_2d += len(pin2)
        protected_3d += len(pin3)

        if i not in target_idx:
            out_frames[i]["keypoints"] = kp_o
            out_frames[i]["keypoints3d"] = j3_o
            max_bone_after = max(max_bone_after, max_bone_error(j3_o))
            continue

        j3 = dict(j3_o)
        kp_changed = any(kp_t[k] != kp_o[k] for k in kp_o)
        if kp_changed and meta.get("scale"):
            # Local incremental shift only on the de-spiked anchors, so the
            # rest of the user's pose is never re-solved or displaced.
            scale = float(meta["scale"])
            facing_sign = 1.0 if frames[i].get(
                "facing", meta.get("facing", "right")) == "right" else -1.0
            for k in kp_o:
                if kp_t[k] == kp_o[k]:
                    continue
                j3k = KP2_TO_JOINT3.get(k, k)
                if j3k in pin3:
                    continue
                du = kp_t[k][0] - kp_o[k][0]
                dv = kp_t[k][1] - kp_o[k][1]
                j3[j3k] = [j3_o[j3k][0] + du * scale * facing_sign,
                           j3_o[j3k][1],
                           j3_o[j3k][2] - dv * scale]

        j3_new = polish_joints3d(j3, pin3, y_regularize=y_reg)
        # For manually edited 3D joints, enforce bit-exact preservation.
        for k in pin3:
            j3_new[k] = list(j3_o[k])
        err = max_bone_error(j3_new)
        max_bone_after = max(max_bone_after, err)

        j3_shift = max((math.dist(j3_new[k], j3_o[k]) for k in j3_new), default=0.0)
        max_shift_3d = max(max_shift_3d, j3_shift)
        for k in ("hand_end_l", "hand_end_r", "toe_end_l", "toe_end_r",
                  "hip_l", "hip_r"):
            if k not in pin3 and math.dist(j3_new[k], j3_o[k]) > 0.001:
                derived_changed += 1

        j2_new = project_3d_to_2d(j3_new, meta)
        # Absolute freeze: every hand-edited 2D keypoint keeps its exact value.
        for k in pin2:
            j2_new[k] = list(kp_o[k])
        j2_shift = max((math.hypot(j2_new[k][0] - kp_o[k][0],
                                   j2_new[k][1] - kp_o[k][1]) for k in kp_o), default=0.0)
        max_shift_2d = max(max_shift_2d, j2_shift)

        f_new = dict(out_frames[i])
        f_new["keypoints"] = j2_new
        f_new["keypoints3d"] = j3_new
        f_new["pose3d"] = meta
        out_frames[i] = f_new
        if j2_shift > 1e-5 or j3_shift > 1e-5:
            changed_frames.append(i)

    report = {
        "scope": scope, "strength": strength, "frames": len(target_idx),
        "bone_error_before": round(float(max_bone_before), 6),
        "bone_error_after": round(float(max_bone_after), 6),
        "manual_2d_points_frozen": protected_2d,
        "manual_3d_joints_frozen": protected_3d,
        "derived_rebuilt": derived_changed,
        "jump_fixes": jump_fixes,
        "max_shift_2d": round(float(max_shift_2d), 5),
        "max_shift_3d": round(float(max_shift_3d), 5),
        "changed_frames": changed_frames,
    }
    return out_frames, report


# ---------------------------------------------------------------------------
# Anatomical consistency polish: shoulder / head / leg proportions, X/O legs,
# and physiological arm swing across the whole clip.
# Unlike polish_sequence (drag side-effect cleanup), this applies explicit
# human-body priors while still honoring manual edits by default.
# ---------------------------------------------------------------------------

ANATOMY_CATEGORIES: tuple[str, ...] = ("proportion", "hip_width", "leg_align", "arm_swing")

# Rest anthropometry from InsideBoy_Armature (meters).
_REST_SHOULDER_HALF = abs(REST3D["shoulder_l"][1] - REST3D["chest"][1])
_ANKLE_HALF = abs(_TARGET_Y["ankle_l"])
_TOE_HALF = abs(_TARGET_Y["toe_base_l"])
_HEAD_TOTAL = BONE_LENGTHS["Neck"] + BONE_LENGTHS["Head"]


def _angle3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle in degrees at vertex b."""
    u, w = a - b, c - b
    cosv = float(np.dot(u, w)) / (float(np.linalg.norm(u)) * float(np.linalg.norm(w)) + 1e-9)
    return math.degrees(math.acos(float(np.clip(cosv, -1.0, 1.0))))


def _sagittal_angle(root: np.ndarray, tip: np.ndarray) -> float:
    """Signed X/Z angle from straight-down: + forward (+X), - backward."""
    d = tip - root
    return math.degrees(math.atan2(float(d[0]), -float(d[2])))


def _sagittal_target(root: np.ndarray, tip: np.ndarray, angle_deg: float) -> np.ndarray:
    """Place tip at `angle_deg` from straight-down in X/Z, preserving Y and length."""
    d = tip - root
    r = math.hypot(float(d[0]), float(d[2]))
    rad = math.radians(angle_deg)
    return np.array([root[0] + r * math.sin(rad), tip[1], root[2] - r * math.cos(rad)])


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _xz_interior_target(vertex: np.ndarray, ref: np.ndarray, tip: np.ndarray,
                        bound_deg: float) -> np.ndarray:
    """Rotate `tip` in X/Z so angle(vertex->ref, vertex->tip) == bound_deg.

    Preserves Y and |tip - vertex|, so the bone length is unchanged.
    """
    u = ref - vertex
    v = tip - vertex
    phi_u = math.atan2(float(u[2]), float(u[0]))
    phi_v = math.atan2(float(v[2]), float(v[0]))
    delta = _wrap_deg(math.degrees(phi_v - phi_u))
    side = 1.0 if delta >= 0.0 else -1.0
    new_phi = phi_u + math.radians(side * bound_deg)
    r = math.hypot(float(v[0]), float(v[2]))
    return np.array([vertex[0] + r * math.cos(new_phi), tip[1],
                     vertex[2] + r * math.sin(new_phi)])


def _knee_lateral_dev(P: np.ndarray, s: str) -> float:
    """Signed lateral (Y) deviation of the knee from the hip->ankle line."""
    ih, ik, ia = _JIDX[f"hip_{s}"], _JIDX[f"knee_{s}"], _JIDX[f"ankle_{s}"]
    dz = float(P[ia, 2] - P[ih, 2])
    t = float(np.clip((P[ik, 2] - P[ih, 2]) / (dz if abs(dz) > 1e-6 else 1.0), 0.0, 1.0))
    y_line = float(P[ih, 1] + t * (P[ia, 1] - P[ih, 1]))
    return float(P[ik, 1] - y_line)


def anatomy_metrics(joints3d: dict[str, Any]) -> dict[str, float]:
    """Per-frame anatomical measurements for the audit report."""
    P = dict_to_joints(joints3d)
    feet = [_JIDX[k] for k in ("ankle_l", "ankle_r", "toe_base_l", "toe_end_l",
                               "toe_base_r", "toe_end_r")]
    clearance = float(P[_JIDX["pelvis"], 2] - min(P[i, 2] for i in feet))
    m: dict[str, float] = {
        "shoulder_width": float(np.linalg.norm(P[_JIDX["shoulder_l"]] - P[_JIDX["shoulder_r"]])),
        "hip_width": float(np.linalg.norm(P[_JIDX["hip_l"]] - P[_JIDX["hip_r"]])),
        "head_len": float(np.linalg.norm(P[_JIDX["head_top"]] - P[_JIDX["head_base"]])),
        "torso_len": float(np.linalg.norm(P[_JIDX["pelvis"]] - P[_JIDX["neck"]])),
        "pelvis_clearance": clearance,
        "leg_len_l": BONE_LENGTHS["Thigh.L"] + BONE_LENGTHS["Shin.L"],
        "leg_len_r": BONE_LENGTHS["Thigh.R"] + BONE_LENGTHS["Shin.R"],
        "knee_lateral_max": max(abs(_knee_lateral_dev(P, "l")), abs(_knee_lateral_dev(P, "r"))),
        "knee_angle_min": 180.0, "knee_angle_max": 0.0,
        "arm_swing_max": 0.0, "elbow_angle_min": 180.0, "elbow_angle_max": 0.0,
    }
    for s in ("l", "r"):
        sh, el, wr = (P[_JIDX[f"{k}_{s}"]] for k in ("shoulder", "elbow", "wrist"))
        hip, kn, ank = (P[_JIDX[f"{k}_{s}"]] for k in ("hip", "knee", "ankle"))
        ka = _angle3(hip, kn, ank)
        ea = _angle3(sh, el, wr)
        m["knee_angle_min"] = min(m["knee_angle_min"], ka)
        m["knee_angle_max"] = max(m["knee_angle_max"], ka)
        m["elbow_angle_min"] = min(m["elbow_angle_min"], ea)
        m["elbow_angle_max"] = max(m["elbow_angle_max"], ea)
        m["arm_swing_max"] = max(m["arm_swing_max"], abs(_sagittal_angle(sh, el)))
    return {k: round(v, 5) for k, v in m.items()}


def anatomy_audit(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize anatomical consistency of a clip without modifying it."""
    metrics = [anatomy_metrics(f["keypoints3d"]) for f in frames]
    if not metrics:
        return {"frames": 0, "metrics": {}}
    keys = list(metrics[0])
    summary = {
        k: {"min": round(min(m[k] for m in metrics), 5),
            "max": round(max(m[k] for m in metrics), 5),
            "span": round(max(m[k] for m in metrics) - min(m[k] for m in metrics), 5)}
        for k in keys
    }
    issues: list[str] = []
    if summary["shoulder_width"]["span"] > 0.012:
        issues.append(f"肩宽跨帧波动 {summary['shoulder_width']['span']:.3f}m")
    if summary["head_len"]["span"] > 0.005:
        issues.append(f"头长跨帧波动 {summary['head_len']['span']:.3f}m")
    if summary["knee_lateral_max"]["max"] > 0.02:
        issues.append(f"X/O 型腿侧偏最大 {summary['knee_lateral_max']['max']:.3f}m")
    if summary["arm_swing_max"]["max"] > 60.0:
        issues.append(f"甩臂幅度最大 {summary['arm_swing_max']['max']:.1f}°（跑步通常 ≤60°）")
    if summary["knee_angle_min"]["min"] < 80.0:
        issues.append(f"膝盖过度弯曲 {summary['knee_angle_min']['min']:.1f}°")
    return {"frames": len(metrics), "summary": summary, "issues": issues,
            "per_frame": metrics}


def anatomy_polish_sequence(
    frames: list[dict[str, Any]],
    manual_edits: dict[str, Any] | None = None,
    strength: str = "standard",
    scope: str = "all",
    index: int = 0,
    freeze_all_2d: bool = False,
    allow_manual: bool = False,
    categories: Any = None,
    max_manual_shift: float = 0.02,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply human-body proportional / alignment / arm-swing priors across a clip.

    Manual edits are frozen by default (bit-exact).  `allow_manual=True` lets
    the anatomical priors correct hand-edited joints, capped at
    `max_manual_shift` meters per joint (and reported explicitly).
    """
    n = len(frames)
    manual_edits = manual_edits or {}
    cats = set(categories if categories is not None else ANATOMY_CATEGORIES) & set(ANATOMY_CATEGORIES)
    target_idx = set(range(n)) if scope == "all" else {i for i in (index,) if 0 <= i < n}
    standard = strength == "standard"
    arm_limit = 50.0 if standard else 62.0
    elbow_lo, elbow_hi = (70.0, 140.0) if standard else (60.0, 150.0)
    knee_lo, knee_hi = (85.0, 160.0) if standard else (75.0, 165.0)
    min_extended_knee = 115.0 if standard else 105.0
    lat_limit = 0.015 if standard else 0.025

    P0 = [dict_to_joints(f["keypoints3d"]) for f in frames]
    orig_kp = [{k: [float(v[0]), float(v[1])] for k, v in f["keypoints"].items()}
               for f in frames]
    edited_per_frame = [expand_edit_keys(manual_edits.get(str(i), ())) for i in range(n)]

    # Clip-wide robust references (rest proportions + median pelvis clearance).
    clearances = []
    for P in P0:
        feet = [_JIDX[k] for k in ("ankle_l", "ankle_r", "toe_base_l", "toe_end_l",
                                   "toe_base_r", "toe_end_r")]
        clearances.append(float(P[_JIDX["pelvis"], 2] - min(P[i, 2] for i in feet)))
    clearance_ref = (float(np.clip(np.median(clearances), CLEARANCE_RANGE[0],
                                   CLEARANCE_RANGE[1])) if clearances else CLEARANCE_FALLBACK)

    # First pass: build soft anatomical targets for each frame.
    tgts: list[np.ndarray] = [P.copy() for P in P0]
    aws: list[np.ndarray] = [np.zeros(len(ALL_JOINTS), dtype=np.float64) for _ in range(n)]
    pelvis_lifts: list[float] = [0.0] * n
    for i in range(n):
        if i not in target_idx:
            continue
        P, tgt, aw = P0[i], tgts[i], aws[i]
        # Hip width targets ~0.83 of shoulder width instead of the rig's
        # overly narrow 0.59, so the waist/hips read as human proportions.
        if "proportion" in cats or "hip_width" in cats:
            py = float(P[_JIDX["pelvis"], 1])
            hip_half = min(_HIP_TARGET_HALF, _REST_SHOULDER_HALF * 0.85)
            for s, sign in (("l", 1.0), ("r", -1.0)):
                ih = _JIDX[f"hip_{s}"]
                tgt[ih, 1] = py + sign * hip_half
                aw[ih] = max(aw[ih], 0.55)
        if "proportion" in cats:
            # Clavicles keep a constant lateral spread -> constant shoulder width.
            cy = float(P[_JIDX["chest"], 1])
            for s, sign in (("l", 1.0), ("r", -1.0)):
                ish = _JIDX[f"shoulder_{s}"]
                tgt[ish, 1] = cy + sign * _REST_SHOULDER_HALF
                aw[ish] = 0.5
            # Head bone length (neck->head_base->head_top) fixed by the rig.
            if "head_base" not in edited_per_frame[i] and "head_top" not in edited_per_frame[i]:
                neck = P[_JIDX["neck"]]
                ht = P[_JIDX["head_top"]]
                d = ht - neck
                dn = float(np.linalg.norm(d))
                if dn > 1e-8:
                    tgt[_JIDX["head_base"]] = neck + (d / dn) * BONE_LENGTHS["Neck"]
                    tgt[_JIDX["head_top"]] = neck + (d / dn) * _HEAD_TOTAL
                    aw[_JIDX["head_base"]] = 0.5
                    aw[_JIDX["head_top"]] = 0.5
            # Pelvis clearance: too low means both knees collapse (short legs).
            pelvis_lifts[i] = float(np.clip(clearance_ref - clearances[i], -0.02, 0.06))
        if "leg_align" in cats or "hip_width" in cats:
            for s, sign in (("l", 1.0), ("r", -1.0)):
                ih, ik, ia = (_JIDX[f"{k}_{s}"] for k in ("hip", "knee", "ankle"))
                itb, ite = _JIDX[f"toe_base_{s}"], _JIDX[f"toe_end_{s}"]
                dz = float(P[ia, 2] - P[ih, 2])
                t = float(np.clip((P[ik, 2] - P[ih, 2]) / (dz if abs(dz) > 1e-6 else 1.0), 0.0, 1.0))
                y_line = float(P[ih, 1] + t * (P[ia, 1] - P[ih, 1]))
                dev = float(P[ik, 1] - y_line)
                # Correct toward the hip->ankle line, allowing a small natural offset.
                if abs(dev) > lat_limit * 0.5:
                    tgt[ik, 1] = y_line + sign * 0.002
                    aw[ik] = max(aw[ik], 0.85)
                # Ankle / foot stay in the sagittal plane of their own hip.
                tgt[ia, 1] = float(P[_JIDX["pelvis"], 1]) + sign * _ANKLE_HALF
                tgt[itb, 1] = float(P[_JIDX["pelvis"], 1]) + sign * _TOE_HALF
                aw[ia] = max(aw[ia], 0.45)
                aw[itb] = max(aw[itb], 0.35)
                # Knee interior angle: avoid hyperextension / deep collapse.
                ka = _angle3(P[ih], P[ik], P[ia])
                if "leg_align" in cats and (ka < knee_lo or ka > knee_hi):
                    bound = knee_lo if ka < knee_lo else knee_hi
                    new_a = _xz_interior_target(P[ik], P[ih], P[ia], bound)
                    foot_shift = new_a - P[ia]
                    tgt[ia] = new_a
                    tgt[itb] = P[itb] + foot_shift
                    tgt[ite] = P[ite] + foot_shift
                    aw[ia] = aw[itb] = aw[ite] = max(aw[ia], 0.65)
        if "arm_swing" in cats:
            for s in ("l", "r"):
                ish, iel, iwr = (_JIDX[f"{k}_{s}"] for k in ("shoulder", "elbow", "wrist"))
                sh, el, wr = P[ish], P[iel], P[iwr]
                sw = _sagittal_angle(sh, el)
                new_el = (_sagittal_target(sh, el, math.copysign(arm_limit, sw))
                          if abs(sw) > arm_limit else el.copy())
                # Move the forearm rigidly with the elbow so elbow flexion is
                # preserved, then clamp only if it is outside human range.
                new_wr = wr + (new_el - el)
                ea = _angle3(sh, new_el, new_wr)
                if ea < elbow_lo or ea > elbow_hi:
                    bound = elbow_lo if ea < elbow_lo else elbow_hi
                    new_wr = _xz_interior_target(new_el, sh, new_wr, bound)
                if not np.allclose(new_el, el) or not np.allclose(new_wr, wr):
                    tgt[iel], tgt[iwr] = new_el, new_wr
                    aw[iel] = 1.0
                    aw[iwr] = 1.0

    # Light temporal smoothing of arm-swing targets (3-tap, unpinned only).
    if "arm_swing" in cats and n >= 3:
        for i in range(1, n - 1):
            if i not in target_idx:
                continue
            P = P0[i]
            for s in ("l", "r"):
                iel = _JIDX[f"elbow_{s}"]
                if aws[i][iel] > 0:
                    smooth = (tgts[i - 1][iel] + 2.0 * tgts[i][iel] + tgts[i + 1][iel]) / 4.0
                    tgts[i][iel] = 0.7 * tgts[i][iel] + 0.3 * smooth

    out_frames = [dict(f) for f in frames]
    before = anatomy_audit(frames)["summary"]
    max_shift_2d = 0.0
    max_shift_3d = 0.0
    manual_adjusted = 0
    manual_frozen = 0
    changed_frames: list[int] = []

    for i in range(n):
        meta = dict(frames[i].get("pose3d") or {})
        pin2 = (set(orig_kp[i]) if freeze_all_2d else
                {k for k in edited_per_frame[i] if k in orig_kp[i]})
        pin3 = {k for k in edited_per_frame[i] if k in ALL_JOINTS}
        if freeze_all_2d:
            pin3 |= set(KP2_TO_JOINT3.values())
        # With allow_manual, anatomical constraints may move hand-edited joints
        # within a strict cap; otherwise they are hard pinned.
        hard_pin = tuple(sorted(pin3)) if not allow_manual else ()
        manual_frozen += len(pin3) if not allow_manual else 0
        if i not in target_idx:
            out_frames[i]["keypoints3d"] = frames[i]["keypoints3d"]
            out_frames[i]["keypoints"] = frames[i]["keypoints"]
            continue

        P = P0[i].copy()
        tgt, aw = tgts[i], aws[i]
        if "proportion" in cats and pelvis_lifts[i] > 0.001 and "pelvis" not in pin3 and not freeze_all_2d:
            # Raise pelvis relative to planted feet, then let PBD straighten knees.
            feet = [_JIDX[k] for k in ("ankle_l", "ankle_r", "toe_base_l", "toe_end_l",
                                       "toe_base_r", "toe_end_r")]
            aw[_JIDX["pelvis"]] = 0.55
            tgt[_JIDX["pelvis"], 2] += pelvis_lifts[i]
            for fi in feet:
                aw[fi] = max(aw[fi], 0.8)
        # At least one knee should stay reasonably extended during running.
        if "proportion" in cats and not freeze_all_2d and "pelvis" not in pin3:
            ka_l = _angle3(P[_JIDX["hip_l"]], P[_JIDX["knee_l"]], P[_JIDX["ankle_l"]])
            ka_r = _angle3(P[_JIDX["hip_r"]], P[_JIDX["knee_r"]], P[_JIDX["ankle_r"]])
            if max(ka_l, ka_r) < min_extended_knee:
                aw[_JIDX["pelvis"]] = max(aw[_JIDX["pelvis"]], 0.5)
                tgt[_JIDX["pelvis"], 2] += 0.025

        # Hips are driven by their anatomical width target (and any hard pins),
        # not by rigid rest-offset rotation which would fight the width prior.
        hip_skip = ("hip_l", "hip_r")
        root_pin = "pelvis" in hard_pin
        P = _project_lengths(P, aw, iters=140, alpha=0.30, beta=0.30, target=tgt,
                             root_pin=root_pin, rigid_hips=True, hip_skip=hip_skip,
                             pin_joints=hard_pin)
        P = _project_lengths(P, np.zeros(len(ALL_JOINTS)), iters=40, alpha=0.0, beta=0.0,
                             target=P, root_pin=root_pin, rigid_hips=True,
                             hip_skip=hip_skip, pin_joints=hard_pin)
        _rigid_hips(P, skip=hip_skip)
        _derive_toe_tips(P)
        if "head" not in hard_pin:
            P[_JIDX["head"]] = 0.5 * (P[_JIDX["head_base"]] + P[_JIDX["head_top"]])

        # Honor manual intent: hard freeze or capped correction.
        for k in pin3:
            ik = _JIDX[k]
            if not allow_manual:
                P[ik] = P0[i][ik].copy()
            else:
                d = P[ik] - P0[i][ik]
                dist = float(np.linalg.norm(d))
                if dist > 1e-6:
                    manual_adjusted += 1
                if dist > max_manual_shift:
                    P[ik] = P0[i][ik] + d * (max_manual_shift / dist)

        j3_new = joint_dict(P)
        meta["bone_error"] = round(max_bone_error(P), 6)
        j2_new = project_3d_to_2d(j3_new, meta)
        for k in pin2:
            if not allow_manual:
                j2_new[k] = list(orig_kp[i][k])
            else:
                o = np.asarray(orig_kp[i][k], dtype=np.float64)
                nw = np.asarray(j2_new[k], dtype=np.float64)
                d = nw - o
                dist = float(np.linalg.norm(d))
                if dist > 0.012:
                    nw = o + d * (0.012 / dist)
                j2_new[k] = [round(float(nw[0]), 5), round(float(nw[1]), 5)]

        f_shift_3d = max((math.dist(j3_new[k], frames[i]["keypoints3d"][k])
                          for k in j3_new), default=0.0)
        f_shift_2d = max((math.hypot(j2_new[k][0] - orig_kp[i][k][0],
                                     j2_new[k][1] - orig_kp[i][k][1])
                          for k in orig_kp[i]), default=0.0)
        max_shift_3d = max(max_shift_3d, f_shift_3d)
        max_shift_2d = max(max_shift_2d, f_shift_2d)
        out_frames[i]["keypoints"] = j2_new
        out_frames[i]["keypoints3d"] = j3_new
        out_frames[i]["pose3d"] = meta
        if f_shift_3d > 1e-5 or f_shift_2d > 1e-5:
            changed_frames.append(i)

    after = anatomy_audit(out_frames)["summary"]
    report = {
        "mode": "anatomy", "scope": scope, "strength": strength,
        "frames": len(target_idx), "categories": sorted(cats),
        "freeze_all_2d": freeze_all_2d, "allow_manual": allow_manual,
        "manual_points_frozen": manual_frozen,
        "manual_points_adjusted": manual_adjusted if allow_manual else 0,
        "before": before, "after": after,
        "max_shift_2d": round(float(max_shift_2d), 5),
        "max_shift_3d": round(float(max_shift_3d), 5),
        "changed_frames": changed_frames,
    }
    return out_frames, report

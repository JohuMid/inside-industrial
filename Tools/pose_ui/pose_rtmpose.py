"""RTMPose (ONNX, CPU) top-down 2D pose estimator for InsideBoy.

Model: RTMPose-m simcc body7-halpe26 256x192 (OpenMMLab ONNX SDK, 26 kp).
We keep MediaPipe only for person localisation / segmentation mask and convert
the 26 Halpe keypoints into the project's 18-keypoint schema.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent
_MODEL_CANDIDATES = (
    TOOLS_DIR / "models" / "rtmpose" / "rtmpose_m_halpe26",
)

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
IN_W, IN_H = 192, 256

_SESSION = None
_SESSION_TRIED = False

# Halpe26 indices
H_NOSE = 0
H_LSHO, H_RSHO = 5, 6
H_LELB, H_RELB = 7, 8
H_LWRI, H_RWRI = 9, 10
H_LHIP, H_RHIP = 11, 12
H_LKNE, H_RKNE = 13, 14
H_LANK, H_RANK = 15, 16
H_HEAD = 17
H_NECK = 18
H_LBIGTOE, H_RBIGTOE = 20, 21


def model_path() -> Path | None:
    for base in _MODEL_CANDIDATES:
        if base.is_dir():
            found = sorted(base.rglob("end2end.onnx"))
            if found:
                return found[0]
        elif base.suffix == ".onnx" and base.exists():
            return base
    return None


def available() -> bool:
    if _SESSION is not None:
        return True
    return model_path() is not None and _ort_available()


def _ort_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _get_session():
    global _SESSION, _SESSION_TRIED
    if _SESSION is not None:
        return _SESSION
    if _SESSION_TRIED:
        return None
    _SESSION_TRIED = True
    path = model_path()
    if path is None:
        return None
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, __import__("os").cpu_count() or 2))
        opts.inter_op_num_threads = 1
        _SESSION = ort.InferenceSession(str(path), sess_options=opts,
                                        providers=["CPUExecutionProvider"])
    except Exception as exc:
        print(f"[pose_rtmpose] init failed: {exc}", flush=True)
        _SESSION = None
    return _SESSION


def _bbox_to_crop(bbox, img_w: int, img_h: int, pad: float = 1.25):
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    w, h = max(x1 - x0, 4.0), max(y1 - y0, 4.0)
    w *= pad
    h *= pad
    aspect = IN_W / IN_H
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    M = np.array([[IN_W / w, 0.0, IN_W * 0.5 - cx * IN_W / w],
                  [0.0, IN_H / h, IN_H * 0.5 - cy * IN_H / h]], dtype=np.float32)
    return M, cx, cy, w, h


def bbox_from_crop_mask(mask, window, img_w: int, img_h: int, margin: float = 0.03):
    """Convert a crop-space segmentation mask + normalized crop window to a
    full-image pixel bbox."""
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[:, :, 0]
    ys, xs = np.where(m > 0.5)
    if xs.size == 0:
        return None
    u0, u1 = xs.min() / max(m.shape[1] - 1, 1), xs.max() / max(m.shape[1] - 1, 1)
    v0, v1 = ys.min() / max(m.shape[0] - 1, 1), ys.max() / max(m.shape[0] - 1, 1)
    wx0, wy0, wx1, wy1 = window
    nx0 = wx0 + u0 * (wx1 - wx0)
    nx1 = wx0 + u1 * (wx1 - wx0)
    ny0 = wy0 + v0 * (wy1 - wy0)
    ny1 = wy0 + v1 * (wy1 - wy0)
    bw, bh = nx1 - nx0, ny1 - ny0
    nx0 -= bw * margin
    nx1 += bw * margin
    ny0 -= bh * margin
    ny1 += bh * margin
    return [float(nx0 * img_w), float(ny0 * img_h), float(nx1 * img_w), float(ny1 * img_h)]


def _map_halpe26_to_18(kps: np.ndarray) -> dict:
    """kps: (26, 2) in original-image pixel coordinates."""
    def p(i):
        return [float(kps[i][0]), float(kps[i][1])]

    head_top = np.asarray(p(H_HEAD))
    neck = np.asarray(p(H_NECK))
    # The head centre sits on the neck -> head_top axis (the 3D solver derives
    # it as midpoint(head_base, head_top)); using the nose midpoint shifted it
    # forward and made the 2D head disagree with the 3D skeleton.
    head = head_top + (neck - head_top) * 0.45
    hip_l = np.asarray(p(H_LHIP))
    hip_r = np.asarray(p(H_RHIP))
    pelvis = (hip_l + hip_r) * 0.5
    return {
        "head_top": p(H_HEAD),
        "head": [float(head[0]), float(head[1])],
        "neck": p(H_NECK),
        "shoulder_l": p(H_LSHO),
        "shoulder_r": p(H_RSHO),
        "elbow_l": p(H_LELB),
        "elbow_r": p(H_RELB),
        "wrist_l": p(H_LWRI),
        "wrist_r": p(H_RWRI),
        "hip_l": p(H_LHIP),
        "hip_r": p(H_RHIP),
        "pelvis": [float(pelvis[0]), float(pelvis[1])],
        "knee_l": p(H_LKNE),
        "knee_r": p(H_RKNE),
        "ankle_l": p(H_LANK),
        "ankle_r": p(H_RANK),
        "toe_l": p(H_LBIGTOE),
        "toe_r": p(H_RBIGTOE),
    }


LEG_SIDE_KEYS = ("hip", "knee", "ankle", "toe")


def swap_leg_sides(kp: dict) -> None:
    for j in LEG_SIDE_KEYS:
        a, b = f"{j}_l", f"{j}_r"
        kp[a], kp[b] = kp[b], kp[a]


def _side_view_ok(kp: dict) -> bool:
    sh_dx = abs(kp["shoulder_l"][0] - kp["shoulder_r"][0])
    hip_dx = abs(kp["hip_l"][0] - kp["hip_r"][0])
    torso_h = max(abs(kp["pelvis"][1] - kp["neck"][1]), 0.02)
    return sh_dx <= 0.55 * torso_h and hip_dx <= 0.55 * torso_h


def _gait_swap_target(kp: dict) -> tuple[int, float]:
    """(desired swap 0/1, confidence 0..1) from contralateral arm-leg coupling.

    In a sagittal gait the forward arm's opposite leg is forward.  RTMPose on a
    side view usually labels the front leg with the same label at every stride,
    so frames where same-side arm and leg lead need the leg labels swapped.
    """
    if not _side_view_ok(kp):
        return 0, 0.0
    arm_l = 0.5 * (kp["wrist_l"][0] + kp["elbow_l"][0])
    arm_r = 0.5 * (kp["wrist_r"][0] + kp["elbow_r"][0])
    leg_l = 0.5 * (kp["ankle_l"][0] + kp["knee_l"][0])
    leg_r = 0.5 * (kp["ankle_r"][0] + kp["knee_r"][0])
    arm_lead = arm_l - arm_r
    leg_lead = leg_l - leg_r
    if abs(arm_lead) < 0.015 or abs(leg_lead) < 0.030:
        return 0, 0.0
    desired = 1 if arm_lead * leg_lead > 0.0 else 0
    strength = min(abs(arm_lead) / 0.05, 1.0) * min(abs(leg_lead) / 0.06, 1.0)
    return desired, float(max(0.0, min(1.0, strength)))


def _leg_points(kp: dict, swapped: bool) -> list[tuple[float, float]]:
    sides = ("r", "l") if swapped else ("l", "r")
    pts: list[tuple[float, float]] = []
    for j in ("knee", "ankle", "toe"):
        for s in sides:
            p = kp[f"{j}_{s}"]
            pts.append((p[0], p[1]))
    return pts


def correct_gait_leg_sides_sequence(frames: list[dict], flip_penalty: float = 0.45) -> None:
    """Label left/right legs consistently over a whole side-view gait clip.

    RTMPose cannot tell which physical leg is in front in a side view: raw
    labels lock to "the front leg" and then glitch around the passing poses,
    so a per-frame swap heuristic flips labels randomly and the legs pop when
    baked.  This solves the whole sequence with a 2-state Viterbi:
      * contralateral arm/leg coupling (`_gait_swap_target`) supplies a strong
        preference at clear stride frames (penalty `flip_penalty` per frame);
      * leg-trajectory continuity (6 joints, soft L1) means the swap state can
        only change while the two legs cross, where crossing is nearly free.
    """
    valid = [f for f in frames if f.get("keypoints")
             and (f.get("detected", True) or f.get("inherited_from") is not None)]
    if not valid:
        return
    if len(valid) == 1:
        f = valid[0]
        desired, conf = _gait_swap_target(f["keypoints"])
        sw = bool(desired and conf > 0.25)
        if sw:
            swap_leg_sides(f["keypoints"])
        f["side_phase_swapped"] = sw
        return
    kps = [f["keypoints"] for f in valid]
    n = len(kps)
    targets = [_gait_swap_target(kp) for kp in kps]
    inf = 1e18
    cost = [[inf, inf] for _ in range(n)]
    back = [[0, 0] for _ in range(n)]
    for i in range(n):
        unary = [0.0, 0.0]
        desired, conf = targets[i]
        if conf > 0.0:
            unary[1 - desired] = flip_penalty * conf
        if i == 0:
            cost[0][0], cost[0][1] = unary[0], unary[1]
            continue
        prev_pts = [_leg_points(kps[i - 1], False), _leg_points(kps[i - 1], True)]
        for s in (0, 1):
            cur_pts = _leg_points(kps[i], s)
            best, best_prev = inf, 0
            for ps in (0, 1):
                cont = sum(abs(a[0] - b[0]) + abs(a[1] - b[1])
                           for a, b in zip(prev_pts[ps], cur_pts))
                c = cost[i - 1][ps] + cont + unary[s]
                if c < best:
                    best, best_prev = c, ps
            cost[i][s] = best
            back[i][s] = best_prev
    state = 0 if cost[-1][0] <= cost[-1][1] else 1
    states = [0] * n
    for i in range(n - 1, -1, -1):
        states[i] = state
        state = back[i][state]
    for f, st in zip(valid, states):
        if st:
            swap_leg_sides(f["keypoints"])
        f["side_phase_swapped"] = bool(st)


def estimate(img_rgb: np.ndarray, bbox) -> dict | None:
    """Run RTMPose on an RGB uint8 image with a person bbox in pixel coords.

    Returns {'keypoints': {name: [u, v] normalized}, 'scores': {...},
    'facing': 'left'|'right', 'bbox': [...]} or None when unavailable.
    """
    sess = _get_session()
    if sess is None:
        return None
    try:
        import cv2
    except Exception:
        return None
    if img_rgb is None or bbox is None:
        return None
    h, w = img_rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    M, cx, cy, bw, bh = _bbox_to_crop((x0, y0, x1, y1), w, h)
    try:
        crop = cv2.warpAffine(img_rgb, M, (IN_W, IN_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        x = (crop.astype(np.float32) - MEAN) / STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        sx, sy = sess.run(None, {"input": x})
    except Exception as exc:
        print(f"[pose_rtmpose] inference failed: {exc}", flush=True)
        return None
    sx0, sy0 = sx[0], sy[0]
    kx = np.argmax(sx0, axis=-1).astype(np.float32) / 2.0
    ky = np.argmax(sy0, axis=-1).astype(np.float32) / 2.0
    score = np.max(sx0, axis=-1) + np.max(sy0, axis=-1)
    X = (kx - IN_W * 0.5) * (bw / IN_W) + cx
    Y = (ky - IN_H * 0.5) * (bh / IN_H) + cy
    kps_px = np.stack([X, Y], axis=-1)
    kp_px = _map_halpe26_to_18(kps_px)
    kp_norm = {}
    for k, v in kp_px.items():
        kp_norm[k] = [round(float(np.clip(v[0] / w, 0.0, 1.0)), 5),
                      round(float(np.clip(v[1] / h, 0.0, 1.0)), 5)]
    # Leg L/R labels are resolved over the whole sequence afterwards
    # (correct_gait_leg_sides_sequence); single-frame labels are not reliable
    # in a side view, so do not swap here.
    nose = kps_px[H_NOSE]
    sh_mid = 0.5 * (kps_px[H_LSHO] + kps_px[H_RSHO])
    hip_mid = 0.5 * (kps_px[H_LHIP] + kps_px[H_RHIP])
    torso_x = 0.5 * (sh_mid[0] + hip_mid[0])
    facing = "right" if nose[0] >= torso_x - 0.005 * w else "left"
    return {
        "keypoints": kp_norm,
        "facing": facing,
        "legs_swapped": False,
        "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "scores": {k: round(float(v), 3) for k, v in enumerate(score.tolist())},
    }

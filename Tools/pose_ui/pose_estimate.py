"""MediaPipe Pose landmark estimation -> InsideBoy 18-keypoint schema.

Low-resolution / low-contrast gameplay video pipeline:
  1. Multi-variant feature-preserving preprocessing (no hallucinating super-res):
     - A: Lanczos upscale + CLAHE + mild unsharp
     - B: edge-preserving non-local-means denoise (removes 86 kb/s block noise) + A
     - C: dark-silhouette enhancement via morphological background estimation
  2. Visibility-weighted landmark fusion across variants.
  3. Crop-and-track detection: the character bbox is located on the dark
     silhouette (in INSIDE gameplay the boy is only 60-100 px tall in a
     300x300 frame, far below the detector's working resolution), the crop is
     upscaled so the detector sees a full-size figure, and landmarks are
     mapped back to full-frame coordinates.  The full-frame pass doubles as
     the hint provider and the fallback.
  4. Silhouette-guided arm repair: MediaPipe systematically drops elbows below
     the torso on tiny side-view silhouettes and folds the far wrist back to the
     shoulder.  The dark foreground map anchors wrists and lifts elbows into the
     shoulder band without losing front/back swing direction.
  5. Temporal One-Euro filtering + rig-proportion bone-length projection.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))
from pose_common import KEYPOINTS, empty_pose  # noqa: E402
from reference_rig import ARM_LEN_RATIO as _ARM_LEN_RATIO  # noqa: E402
from reference_rig import TREE_EDGES, UPPER_ARM_RATIO as _UPPER_ARM_RATIO  # noqa: E402

MODEL_PATH = TOOLS_DIR / "models" / "pose_landmarker_lite.task"
FULL_MODEL_PATH = TOOLS_DIR / "models" / "pose_landmarker_full.task"

# MediaPipe Pose landmark indices
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_FOOT_INDEX, R_FOOT_INDEX = 31, 32

_LANDMARKER = None
_ENHANCE = True
_USE_FULL = False


def set_enhance(enabled: bool) -> None:
    global _ENHANCE
    _ENHANCE = bool(enabled)


def _get_landmarker():
    global _LANDMARKER
    if _LANDMARKER is not None:
        return _LANDMARKER
    path = FULL_MODEL_PATH if _USE_FULL and FULL_MODEL_PATH.exists() else MODEL_PATH
    if not path.exists():
        return None
    try:
        import mediapipe as mp
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.05,
            min_pose_presence_confidence=0.05,
            min_tracking_confidence=0.05,
            # Required for a clean person silhouette; used by the silhouette
            # limb fitter instead of the dark-intensity mask, which merges the
            # boy with the dark floor/wall band in INSIDE scenes.
            output_segmentation_masks=True,
        )
        _LANDMARKER = mp.tasks.vision.PoseLandmarker.create_from_options(opts)
        return _LANDMARKER
    except Exception as exc:
        print(f"[pose_estimate] init failed: {exc}", file=sys.stderr)
        return None


def _clahe(arr: np.ndarray, clip: float = 2.0) -> np.ndarray:
    import cv2
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def _unsharp(arr: np.ndarray, amount: float = 0.6, sigma: float = 1.0) -> np.ndarray:
    import cv2
    blur = cv2.GaussianBlur(arr, (0, 0), sigma)
    return np.clip(arr.astype(np.float32) + amount * (arr.astype(np.float32) - blur.astype(np.float32)),
                   0, 255).astype(np.uint8)


def preprocess_for_pose(rgb: Image.Image, target: int = 512) -> np.ndarray:
    """Single baseline enhanced variant (kept for backwards compatibility)."""
    return make_variants(rgb, target)[0]


def make_variants(rgb: Image.Image, target: int = 512) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Return (RGB variants for detection, dark-silhouette foreground map or None).

    All variants are whole-frame: MediaPipe needs surrounding context, and
    normalized coordinates stay directly usable.  No generative super-resolution
    is used so no fake limbs / hand details are hallucinated.
    """
    w, h = rgb.size
    if max(w, h) < target:
        scale = target / max(w, h)
        rgb = rgb.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    base = np.asarray(rgb, dtype=np.uint8)
    try:
        import cv2
    except ImportError:
        from PIL import ImageEnhance, ImageFilter
        a = np.asarray(ImageEnhance.Contrast(rgb).enhance(1.5)
                       .filter(ImageFilter.UnsharpMask(radius=1.0, percent=100, threshold=2)))
        return [a], None

    var_a = _unsharp(_clahe(base, 2.0), 0.6)
    if not _ENHANCE:
        return [var_a], None

    # B: remove compression blocks / sensor noise while keeping silhouette edges
    den = cv2.fastNlMeansDenoisingColored(base, None, 7, 7, 7, 21)
    var_b = _unsharp(_clahe(den, 2.0), 0.5)

    # C: dark foreground extraction (Inside: dark boy against hazy grey background)
    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    dark = np.clip(bg - gray, 0, 255)
    dark = cv2.GaussianBlur(dark, (0, 0), 1.0)
    # Blend the crisp silhouette contrast into a natural-looking RGB image
    boost = np.clip(dark * 3.2, 0, 255).astype(np.uint8)
    var_c = _unsharp(cv2.cvtColor(boost, cv2.COLOR_GRAY2RGB), 0.35, 0.8)

    return [var_a, var_b, var_c], dark


def _detect_variants(landmarker, variants: list[np.ndarray], want_masks: bool = False):
    """Run MediaPipe on each variant, return list of (xy[33,2], vis[33], z[33]).

    With `want_masks=True` each item also carries MediaPipe's person
    segmentation mask (crop-space 0..1 float map) as a 4th element.

    MediaPipe 0.10.x returns the float32 segmentation mask with 16-byte row
    alignment.  When the image width is not a multiple of 4 the row step gets
    padded, `Image.numpy_view()` takes a C++ realign path and the process
    aborts (`image_frame.cc: Check failed: 1 == ChannelSize() (1 vs. 4)`),
    which killed server.py mid-request and surfaced in the Web UI as
    "Failed to fetch".  Right-padding the detector input by <=3 columns keeps
    the mask contiguous; the padding is stripped from the mask and the
    normalized landmark x is rescaled back to the original width.
    """
    import mediapipe as mp
    out = []
    for arr in variants:
        h, w = arr.shape[:2]
        pad = (-w) % 4
        if pad:
            arr_in = np.pad(arr, ((0, 0), (0, pad), (0, 0)), mode="edge")
        else:
            arr_in = arr
        try:
            det = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(arr_in)))
        except Exception as exc:
            print(f"[pose_estimate] detect failed: {exc}", file=sys.stderr)
            continue
        if not det.pose_landmarks:
            continue
        p = det.pose_landmarks[0]
        vis = np.array([getattr(q, "visibility", 1.0) for q in p], dtype=float)
        xy = np.array([[q.x, q.y] for q in p], dtype=float)
        if pad:
            xy[:, 0] *= (w + pad) / float(w)
        z = np.array([getattr(q, "z", 0.0) for q in p], dtype=float)
        if want_masks:
            seg = None
            masks = getattr(det, "segmentation_masks", None)
            if masks:
                m = np.asarray(masks[0].numpy_view(), dtype=np.float32)
                if m.ndim == 3:
                    m = m[:, :, 0]
                if pad:
                    m = m[:, :w]
                seg = np.clip(m, 0.0, 1.0).copy()
            out.append((xy, vis, z, seg))
        else:
            out.append((xy, vis, z))
    return out


def _fuse_detections(dets: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
    """Visibility-weighted fusion of landmark positions across variants."""
    if not dets:
        return None, None, None
    if len(dets) == 1:
        return dets[0]
    xy = np.zeros_like(dets[0][0])
    vis = np.zeros_like(dets[0][1])
    z = np.zeros_like(dets[0][2])
    wsum = np.zeros(len(vis), dtype=float)
    for x, v, zz in dets:
        w = np.clip(v, 0.05, 1.0) ** 2
        xy += x * w[:, None]
        vis += v * w
        z += zz * w
        wsum += w
    return xy / wsum[:, None], vis / np.maximum(wsum, 1e-6), z / np.maximum(wsum, 1e-6)


_REQUIRED_IDX = (NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE)


def _confidence(vis: np.ndarray) -> float:
    """Mean visibility of the landmarks required for a usable pose."""
    return float(np.mean(vis[list(_REQUIRED_IDX)]))


def _fuse_or_none(dets: list):
    """Fuse detections, mapping a no-detection result to a single None."""
    fused = _fuse_detections(dets)
    return fused if fused is not None and fused[0] is not None else None


def _character_crop_bbox(dark: np.ndarray,
                         hint: tuple[float, float] | None = None):
    """Normalized (x0, y0, x1, y1) bbox of the character's dark silhouette.

    Reuses the morphological-background dark map from make_variants (variant
    C).  When several dark blobs exist (shadows, other characters, props), an
    optional `hint` = rough body center from the full-frame pass biases the
    component choice; without a hint the largest component wins (the boy is
    normally the dominant dark object in INSIDE frames).
    """
    import cv2
    h, w = dark.shape[:2]
    dark_u8 = np.clip(dark, 0, 255).astype(np.uint8)
    if hint is not None:
        # Focus the segmentation around the predicted hips: on INSIDE frames
        # the boy is connected to the dark floor band, otherwise the largest
        # component is a full-width strip rather than the character.
        hx, hy = int(hint[0] * w), int(hint[1] * h)
        x0 = max(0, hx - int(0.20 * w))
        x1 = min(w, hx + int(0.20 * w))
        y0 = max(0, hy - int(0.20 * h))
        y1 = min(h, hy + int(0.24 * h))
        focus = np.zeros_like(dark_u8)
        focus[y0:y1, x0:x1] = dark_u8[y0:y1, x0:x1]
        dark_u8 = focus
    th = cv2.threshold(dark_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(th, 8)
    best, best_score = -1, -1.0
    for j in range(1, n):
        area = int(stats[j, cv2.CC_STAT_AREA])
        if area < max(80, int(0.0015 * h * w)):
            continue
        score = float(area)
        if hint is not None:
            dx = cent[j][0] / w - hint[0]
            dy = cent[j][1] / h - hint[1]
            # Floor the hint factor so area still dominates when the hint is
            # far away from every component (never let it collapse to noise).
            score *= max(math.exp(-((dx / 0.22) ** 2 + (dy / 0.22) ** 2)), 0.10)
        if score > best_score:
            best_score, best = score, j
    if best < 0:
        return None
    x, y = int(stats[best, cv2.CC_STAT_LEFT]), int(stats[best, cv2.CC_STAT_TOP])
    bw, bh = int(stats[best, cv2.CC_STAT_WIDTH]), int(stats[best, cv2.CC_STAT_HEIGHT])
    return (x / w, y / h, (x + bw) / w, (y + bh) / h)


def _kp_span_bbox(xy: np.ndarray, vis: np.ndarray):
    """Fallback bbox: span of confidently detected landmarks (no dark map)."""
    keep = vis > 0.15
    if not np.any(keep):
        return None
    x0, y0 = xy[keep].min(axis=0)
    x1, y1 = xy[keep].max(axis=0)
    return (float(x0), float(y0), float(x1), float(y1))


def _plausible_person_bbox(bbox) -> bool:
    """Reject landmark spans that clearly cover background instead of a figure."""
    if bbox is None:
        return False
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    return 0.02 < bw < 0.75 and 0.04 < bh < 0.85


def _crop_window(bbox, margin: float = 0.35):
    """Expand a normalized bbox by margin * max(bw, bh) per side, clipped."""
    x0, y0, x1, y1 = bbox
    bw, bh = max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)
    m = margin * max(bw, bh)
    win = (max(0.0, x0 - m), max(0.0, y0 - m), min(1.0, x1 + m), min(1.0, y1 + m))
    if win[2] - win[0] < 0.01 or win[3] - win[1] < 0.01:
        return None
    return win


def estimate_pose(image_path: Path, upscale: int = 2, forced_window=None,
                  want_silhouette: bool = False) -> dict:
    """Return {keypoints, facing, detected, confidence} in normalized image coords.

    `forced_window` = normalized (x0, y0, x1, y1) crop window from a neighbor
    frame; used as a temporal fallback when the full-frame pass finds nothing.
    `want_silhouette=True` adds a non-serializable "silhouette" entry
    ({mask, window}) with MediaPipe's person mask in crop space.
    """
    result = {"keypoints": empty_pose(), "facing": "right", "detected": False, "confidence": 0.0}
    landmarker = _get_landmarker()
    if landmarker is None:
        return result

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")

    # Pass 1: full-frame detection (fast; doubles as the crop hint and the
    # fallback when the crop pass fails).
    variants, dark = make_variants(rgb)
    fused = _fuse_or_none(_detect_variants(landmarker, variants))

    # Pass 2: crop-and-track.  The boy occupies only 60-110 px of a 400x400
    # INSIDE frame -- far below the detector's working resolution.  A tight
    # walker crop (from the full-frame landmarks when they are reliable,
    # otherwise from the dark silhouette) is upscaled so the detector sees a
    # full-size figure, and landmarks are mapped back to full-frame coords.
    crop_info: dict | None = None
    silhouette: dict | None = None
    chosen = fused
    hint = None
    if fused is not None:
        hint = (0.5 * float(fused[0][L_HIP, 0] + fused[0][R_HIP, 0]),
                0.5 * float(fused[0][L_HIP, 1] + fused[0][R_HIP, 1]))
    # Prefer the landmark span: the dark silhouette frequently merges with the
    # dark floor/shadow band into one full-width strip, which used to make the
    # "crop" span the whole frame and defeat the upscale entirely.
    kp_bbox = _kp_span_bbox(fused[0], fused[1]) if fused is not None else None
    if forced_window is not None:
        win = tuple(float(v) for v in forced_window)
        bbox = win
    else:
        if kp_bbox is not None and fused is not None and _confidence(fused[1]) >= 0.35 \
                and _plausible_person_bbox(kp_bbox):
            bbox = kp_bbox
        elif dark is not None:
            bbox = _character_crop_bbox(dark, hint) or kp_bbox
        else:
            bbox = kp_bbox
        win = _crop_window(bbox, margin=0.45) if bbox is not None else None
    if win is not None and (win[2] - win[0]) * (win[3] - win[1]) < 0.95:
        w, h = rgb.size
        px0, py0 = int(round(win[0] * w)), int(round(win[1] * h))
        px1 = max(px0 + 8, int(round(win[2] * w)))
        py1 = max(py0 + 8, int(round(win[3] * h)))
        crop = rgb.crop((px0, py0, px1, py1))
        crop_variants, _ = make_variants(crop)
        crop_dets = _detect_variants(landmarker, crop_variants, want_masks=True)
        cfused = _fuse_or_none([(d[0], d[1], d[2]) for d in crop_dets])
        chosen_mask = None
        if cfused is not None:
            best_m, best_c = None, -1.0
            for d in crop_dets:
                seg = d[3] if len(d) > 3 else None
                if seg is None:
                    continue
                c = _confidence(d[1])
                if c > best_c:
                    best_c, best_m = c, seg
            chosen_mask = best_m
        if cfused is not None:
            cxy, cvis, cz = cfused
            conf_crop = _confidence(cvis)
            conf_full = _confidence(fused[1]) if fused is not None else -1.0
            # Trust the high-resolution crop unless it detected markedly worse
            # than the full-frame pass (guards against a mis-picked bbox).
            if conf_crop >= 0.5 * conf_full:
                sx, sy = (px1 - px0) / w, (py1 - py0) / h
                chosen = (np.column_stack([px0 / w + cxy[:, 0] * sx,
                                           py0 / h + cxy[:, 1] * sy]),
                          cvis, cz)
                crop_info = {
                    "bbox": [round(float(v), 4) for v in bbox],
                    "window": [round(float(v), 4) for v in win],
                    "crop_px": [px1 - px0, py1 - py0],
                    "confidence_crop": round(conf_crop, 3),
                    "confidence_full": round(max(conf_full, 0.0), 3),
                }
                silhouette = ({"mask": chosen_mask, "window": list(win)}
                              if chosen_mask is not None else None)
            else:
                silhouette = None
        else:
            silhouette = None
    else:
        silhouette = None

    if chosen is None:
        return result
    xy, vis, z = chosen

    required = [NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE]
    conf = float(np.mean(vis[required]))
    if conf < 0.25:
        return result

    kp = empty_pose()

    def put(name: str, idx: int, fallback=None):
        if vis[idx] > 0.15:
            kp[name] = [float(xy[idx, 0]), float(xy[idx, 1])]
        elif fallback is not None:
            kp[name] = list(fallback)

    shoulder_mid = (xy[L_SHOULDER] + xy[R_SHOULDER]) * 0.5
    hip_mid = (xy[L_HIP] + xy[R_HIP]) * 0.5
    head_center = (xy[L_EAR] + xy[R_EAR]) * 0.5 if vis[L_EAR] > 0.2 and vis[R_EAR] > 0.2 else xy[NOSE]
    neck = shoulder_mid + (head_center - shoulder_mid) * 0.25
    head_up = head_center - neck
    head_top = head_center + head_up * 0.55

    kp["head_top"] = [float(np.clip(head_top[0], 0, 1)), float(np.clip(head_top[1], 0, 1))]
    kp["head"] = [float(head_center[0]), float(head_center[1])]
    kp["neck"] = [float(neck[0]), float(neck[1])]
    kp["pelvis"] = [float(hip_mid[0]), float(hip_mid[1])]

    put("shoulder_l", L_SHOULDER, shoulder_mid + np.array([0.02, 0.0]))
    put("shoulder_r", R_SHOULDER, shoulder_mid - np.array([0.02, 0.0]))
    put("elbow_l", L_ELBOW, kp["shoulder_l"])
    put("elbow_r", R_ELBOW, kp["shoulder_r"])
    put("wrist_l", L_WRIST, kp["elbow_l"])
    put("wrist_r", R_WRIST, kp["elbow_r"])
    put("hip_l", L_HIP, hip_mid + np.array([0.02, 0.0]))
    put("hip_r", R_HIP, hip_mid - np.array([0.02, 0.0]))
    put("knee_l", L_KNEE, kp["hip_l"] + np.array([0.0, 0.12]))
    put("knee_r", R_KNEE, kp["hip_r"] + np.array([0.0, 0.12]))
    put("ankle_l", L_ANKLE, kp["knee_l"] + np.array([0.0, 0.12]))
    put("ankle_r", R_ANKLE, kp["knee_r"] + np.array([0.0, 0.12]))
    put("toe_l", L_FOOT_INDEX, np.array(kp["ankle_l"]) + np.array([0.04, 0.015]))
    put("toe_r", R_FOOT_INDEX, np.array(kp["ankle_r"]) + np.array([0.04, 0.015]))

    facing = "right" if xy[NOSE, 0] >= (shoulder_mid[0] + hip_mid[0]) * 0.5 - 0.005 else "left"
    # MediaPipe z is relative depth with smaller (more negative) = closer to camera.
    # Torso landmarks are the most reliable depth cue on a 30-50px side view.
    z_l = 0.5 * (float(z[L_SHOULDER]) + float(z[L_HIP]))
    z_r = 0.5 * (float(z[R_SHOULDER]) + float(z[R_HIP]))
    near_side = "r" if z_r < z_l else "l"

    repair_occluded_limbs(kp)
    arm_dark = dark
    if not _dark_usable(dark):
        # Saturated scene: the global dark map cannot anchor anything, but the
        # character's own window still separates him from the haze.  Localized
        # re-thresholding restores the wrist anchor instead of skipping it
        # (skipping left MediaPipe's collapsed wrists stuck to the torso).
        arm_dark = _localize_dark(dark, kp)
    if arm_dark is not None:
        repair_arms_with_silhouette(kp, arm_dark, vis, facing)

    # Prefer RTMPose (ONNX, halpe26) for the actual joint coordinates when its
    # model is installed: MediaPipe remains the person locator / mask provider
    # and fallback, because BlazePose is too weak on this tiny dark character.
    backend = "mediapipe"
    try:
        import pose_rtmpose as _rtm
    except Exception:
        _rtm = None
    if _rtm is not None and _rtm.available():
        w_img, h_img = rgb.size
        mb = None
        if silhouette is not None and silhouette.get("mask") is not None:
            mb = _rtm.bbox_from_crop_mask(silhouette["mask"], silhouette["window"], w_img, h_img)
        if mb is None:
            pts = np.asarray(list(kp.values()), dtype=float)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            bw = max(float(hi[0] - lo[0]), 0.04)
            bh = max(float(hi[1] - lo[1]), 0.04)
            mb = [(lo[0] - 0.06 * bw) * w_img, (lo[1] - 0.06 * bh) * h_img,
                  (hi[0] + 0.06 * bw) * w_img, (hi[1] + 0.06 * bh) * h_img]
        img_rgb = np.asarray(rgb.convert("RGB"), dtype=np.uint8)
        rr = _rtm.estimate(img_rgb, mb)
        if rr is not None:
            kp = rr["keypoints"]
            facing = rr["facing"]
            backend = "rtmpose"

    out = {"keypoints": kp, "facing": facing, "detected": True,
           "confidence": round(conf, 3), "vis": [round(float(v), 3) for v in vis],
           "z": [round(float(v), 4) for v in z], "near_side": near_side,
           "pose_backend": backend,
           "crop": crop_info, "crop_used": crop_info is not None}
    if want_silhouette and silhouette is not None:
        out["silhouette"] = silhouette
    return out


def repair_occluded_limbs(kp: dict) -> None:
    """In side view the far arm/leg is often invisible to MediaPipe.

    If a limb collapsed onto its parent joint, borrow the other side's 2D shape
    with a small horizontal offset so the silhouette stays plausible.
    """
    def dist(a: str, b: str) -> float:
        return float(np.hypot(kp[a][0] - kp[b][0], kp[a][1] - kp[b][1]))

    for s, other, dx in (("l", "r", 0.004), ("r", "l", -0.004)):
        sh, el, wr = f"shoulder_{s}", f"elbow_{s}", f"wrist_{s}"
        osh, oel, owr = f"shoulder_{other}", f"elbow_{other}", f"wrist_{other}"
        if dist(sh, el) < 0.012 or dist(el, wr) < 0.012:
            if dist(osh, oel) > 0.015 and dist(oel, owr) > 0.015:
                kp[el] = [float(kp[osh][0] + (kp[oel][0] - kp[osh][0]) + dx),
                          float(kp[sh][1] + (kp[oel][1] - kp[osh][1]))]
                kp[wr] = [float(kp[osh][0] + (kp[owr][0] - kp[osh][0]) + dx),
                          float(kp[sh][1] + (kp[owr][1] - kp[osh][1]))]
        hp, kn, an = f"hip_{s}", f"knee_{s}", f"ankle_{s}"
        ohp, okn, oan = f"hip_{other}", f"knee_{other}", f"ankle_{other}"
        if dist(hp, kn) < 0.025 or dist(kn, an) < 0.025:
            if dist(ohp, okn) > 0.025 and dist(okn, oan) > 0.025:
                kp[kn] = [float(kp[hp][0] + (kp[okn][0] - kp[ohp][0]) + dx),
                          float(kp[hp][1] + (kp[okn][1] - kp[ohp][1]))]
                kp[an] = [float(kp[hp][0] + (kp[oan][0] - kp[ohp][0]) + dx),
                          float(kp[hp][1] + (kp[oan][1] - kp[ohp][1]))]
                kp[f"toe_{s}"] = [float(kp[an][0] + (kp[f"toe_{other}"][0] - kp[oan][0])),
                                  float(kp[an][1] + (kp[f"toe_{other}"][1] - kp[oan][1]))]


def _dark_usable(dark: np.ndarray | None) -> bool:
    """Whether the dark map can meaningfully segment the character.

    On fog / open-sea frames the morphological background estimate saturates:
    Otsu flags nearly half the frame as foreground, and every silhouette-guided
    correction would chase background texture instead of the boy.
    """
    if dark is None:
        return False
    import cv2
    d8 = dark if dark.dtype == np.uint8 else np.clip(dark, 0, 255).astype(np.uint8)
    th = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return float(np.mean(th > 0)) < 0.45


def _localize_dark(dark: np.ndarray | None, kp: dict) -> np.ndarray | None:
    """Re-cover a usable dark map on saturated scenes by local re-thresholding.

    The global dark map is useless on fog/sea frames, but inside the
    character's own window the boy is still the darkest blob, so a windowed
    Otsu (guarded by a plausible foreground fraction) recovers arm anchors.
    Everything outside the window is zeroed so far-away background texture
    can never pull a wrist.
    """
    if dark is None:
        return None
    import cv2
    H, W = dark.shape[:2]
    pts = [kp[k] for k in ("head_top", "neck", "pelvis", "shoulder_l", "shoulder_r",
                           "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r")]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = int(np.clip((min(xs) - 0.10) * W, 0, W - 24))
    x1 = int(np.clip((max(xs) + 0.10) * W, 24, W))
    y0 = int(np.clip((min(ys) - 0.06) * H, 0, H - 24))
    y1 = int(np.clip((max(ys) + 0.10) * H, 24, H))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    win = dark[y0:y1, x0:x1]
    w8 = win if win.dtype == np.uint8 else np.clip(win, 0, 255).astype(np.uint8)
    th = cv2.threshold(w8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    frac = float(np.mean(th > 0))
    if not 0.02 < frac < 0.60:
        return None
    out = np.zeros_like(dark)
    fg = th > 0
    out[y0:y1, x0:x1][fg] = win[fg]
    return out


def repair_arms_with_silhouette(kp: dict, dark: np.ndarray, vis: np.ndarray, facing: str) -> None:
    """Correct the two most common low-res arm failures using the dark silhouette.

    MediaPipe on 30-50px dark silhouettes places elbows too low (often hanging
    under the chest) and pulls the far wrist back toward the shoulder.  We:
      * recover each arm's front/back swing direction robustly,
      * anchor the wrist to the furthest dark-foreground pixel near the
        MediaPipe wrist (inside the shoulder band, never onto the torso/legs),
      * reconstruct the elbow along shoulder->wrist at the rig's upper/forearm
        ratio with a small bend toward the original MediaPipe elbow.
    """
    H, W = dark.shape
    sh_mid = np.array([(kp["shoulder_l"][0] + kp["shoulder_r"][0]) * 0.5,
                       (kp["shoulder_l"][1] + kp["shoulder_r"][1]) * 0.5])
    torso_h = max(0.03, float(kp["pelvis"][1] - sh_mid[1]))
    body_h = max(0.05, abs(float(kp["head_top"][1]) - (kp["ankle_l"][1] + kp["ankle_r"][1]) * 0.5))
    arm_len = _ARM_LEN_RATIO * body_h
    upper_ratio = _UPPER_ARM_RATIO

    # First pass: recover horizontal swing direction for each arm.
    hdir = {}
    for s in ("l", "r"):
        sh = np.array(kp[f"shoulder_{s}"], dtype=float)
        el = np.array(kp[f"elbow_{s}"], dtype=float)
        wr = np.array(kp[f"wrist_{s}"], dtype=float)
        dx = wr[0] - sh[0]
        if abs(dx) < 0.008:
            dx = el[0] - sh[0]
        hdir[s] = 1.0 if dx >= 0 else -1.0
    # Side-view running/walking: the two arms swing in opposite directions.
    if hdir["l"] == hdir["r"]:
        other = "r" if vis[L_WRIST] < vis[R_WRIST] else "l"
        target = "l" if other == "r" else "r"
        hdir[target] = -hdir[other]

    for s in ("l", "r"):
        sh = np.array(kp[f"shoulder_{s}"], dtype=float)
        el = np.array(kp[f"elbow_{s}"], dtype=float)
        wr = np.array(kp[f"wrist_{s}"], dtype=float)
        sg = hdir[s]
        max_el_drop = 0.28 * torso_h
        max_wr_drop = 0.55 * torso_h

        # Prior wrist direction: near-horizontal swing with a slight downward tilt.
        prior_wr = sh + np.array([sg * arm_len * 0.92, 0.18 * torso_h])
        raw_dx = (wr[0] - sh[0]) * sg
        raw_reach = float(np.linalg.norm(wr - sh))
        if raw_reach > arm_len * 0.55 and raw_dx > 0.008:
            # MediaPipe's swing direction is trustworthy; just lift/correct length.
            v = wr - sh
            n = float(np.linalg.norm(v))
            wr = sh + v / max(n, 1e-6) * float(np.clip(n, arm_len * 0.70, arm_len * 1.20))
            wr[1] = min(wr[1], sh[1] + max_wr_drop)
            wr[0] = sh[0] + sg * max(abs(wr[0] - sh[0]), arm_len * 0.55)
        else:
            wr = prior_wr

        # Silhouette anchor: within a window around the candidate wrist and the
        # shoulder band, choose the foreground pixel furthest from the shoulder
        # along the swing direction (never the torso, which is close to sh).
        x_lo = min(int(wr[0] * W), int(sh[0] * W)) if sg > 0 else max(0, int(wr[0] * W) - int(0.025 * W))
        x_hi = min(W, int(wr[0] * W) + int(0.025 * W) + 1) if sg > 0 else max(int(wr[0] * W), int(sh[0] * W))
        y0 = max(0, int((sh[1] - 0.035) * H))
        y1 = min(H, int((sh[1] + 0.075) * H))
        patch = dark[y0:y1, x_lo:x_hi]
        if patch.size and float(patch.max()) > 8:
            ys, xs = np.where(patch > max(8.0, float(patch.max()) * 0.28))
            if len(xs):
                gx = (x_lo + xs) / W
                gy = (y0 + ys) / H
                reach = (gx - sh[0]) * sg
                valid = (reach > arm_len * 0.40) & (np.abs(gx - wr[0]) < 0.032)
                if np.any(valid):
                    j = int(np.argmax(reach * valid - 0.25 * np.abs(gy - wr[1]) * valid))
                    cand = np.array([gx[j], gy[j]])
                    wr = wr * 0.35 + cand * 0.65

        v = wr - sh
        n = float(np.linalg.norm(v))
        if n > arm_len * 1.30:
            wr = sh + v / n * (arm_len * 1.30)
        elif n < arm_len * 0.65:
            wr = sh + v / max(n, 1e-6) * (arm_len * 0.65)
        wr[1] = min(wr[1], sh[1] + max_wr_drop)

        el_line = sh + (wr - sh) * upper_ratio
        el = el_line * 0.80 + el * 0.20
        el[1] = min(el[1], sh[1] + max_el_drop)
        kp[f"elbow_{s}"] = [float(np.clip(el[0], 0, 1)), float(np.clip(el[1], 0, 1))]
        kp[f"wrist_{s}"] = [float(np.clip(wr[0], 0, 1)), float(np.clip(wr[1], 0, 1))]


def fill_missing_poses(frames: list[dict]) -> None:
    """Copy nearest detected pose into frames where MediaPipe failed."""
    good = [i for i, f in enumerate(frames) if f.get("detected")]
    if not good:
        return
    for i, f in enumerate(frames):
        if f.get("detected"):
            continue
        nearest = min(good, key=lambda j: abs(j - i))
        f["keypoints"] = {k: list(v) for k, v in frames[nearest]["keypoints"].items()}
        f["facing"] = frames[nearest]["facing"]
        f["inherited_from"] = nearest


# Tree edges rooted at pelvis used for 2D bone-length regularization.
# Ratios come from the active recognition prior in reference_rig.py
# (legacy = inside_boy.blend T-pose; table = 1.62 m arms-down canonical skeleton).


def _one_euro(values: np.ndarray, times: np.ndarray, min_cutoff: float = 0.6,
              beta: float = 0.02) -> np.ndarray:
    """Adaptive low-pass: smooth when slow, follow quickly when motion is fast."""
    n = len(values)
    if n < 3:
        return values.copy()
    dt = np.diff(times)
    dt = np.maximum(dt, 1e-3)
    out = values.copy()
    x = float(values[0])
    v = 0.0
    for i in range(1, n):
        d = (float(values[i]) - x) / dt[i - 1]
        r = min(1.0, beta * dt[i - 1])
        v = (1.0 - r) * v + r * d
        cutoff = min_cutoff + beta * abs(v)
        alpha = 1.0 / (1.0 + dt[i - 1] / max(cutoff, 1e-3))
        x = x + alpha * (float(values[i]) - x)
        out[i] = x
    return out


def temporal_refine(frames: list[dict]) -> None:
    """Denoise keypoint trajectories and enforce constant 2D bone lengths."""
    n = len(frames)
    if n < 3:
        return
    times = np.array([f["timestamp_ms"] / 1000.0 for f in frames], dtype=float)
    if np.ptp(times) < 1e-6:
        times = np.arange(n, dtype=float)

    seq = {k: np.array([f["keypoints"][k] for f in frames], dtype=float) for k in KEYPOINTS}

    # 1) Robust glitch suppression: relax points that jump away from the
    # midpoint of their two neighbours.  Iterating lets 2-3 frame RTMPose
    # mis-detections (e.g. a knee that snaps onto the other leg for two
    # frames) settle back onto the surrounding trajectory, while genuine
    # smooth motion (including linear ramps) stays untouched.  The gate
    # scales with the sampling interval so sparse clips are not flattened.
    dt_med = float(np.median(np.diff(times))) if n > 1 else 0.0333
    gate = 0.012 * max(1.0, dt_med / 0.0333)
    for k in KEYPOINTS:
        for c in (0, 1):
            vals = seq[k][:, c].copy()
            for _ in range(4):
                changed = False
                for i in range(1, n - 1):
                    mid = 0.5 * (vals[i - 1] + vals[i + 1])
                    if abs(vals[i] - mid) > gate:
                        vals[i] = mid
                        changed = True
                if not changed:
                    break
            seq[k][:, c] = _one_euro(vals, times)

    # 2) Median 2D bone lengths, clamped by inside_boy rig proportions.
    # Use head_top->pelvis (0.4832 of height) rather than head_top->ankle so
    # airborne / tucked-leg frames do not shrink the scale estimate.
    body_h = float(np.median(np.linalg.norm(seq["head_top"] - seq["pelvis"], axis=1)) / 0.4832)
    lengths = {}
    for a, b, ratio in TREE_EDGES:
        prior = ratio * body_h
        measured = float(np.median(np.linalg.norm(seq[b] - seq[a], axis=1)))
        # Side-view foreshortening legitimately shortens projected limb lengths,
        # so allow a wider band than the strict 3D rest ratio.
        lengths[(a, b)] = float(np.clip(measured, prior * 0.50, prior * 1.30)) if body_h > 0.01 else measured

    children = {}
    for a, b, _ratio in TREE_EDGES:
        children.setdefault(a, []).append(b)

    def project(node: str, pose: dict[str, np.ndarray], lens: dict):
        for child in children.get(node, ()):
            d = pose[child] - pose[node]
            norm = float(np.linalg.norm(d))
            if norm < 1e-6:
                d = np.array([0.0, 1.0])
                norm = 1.0
            pose[child] = pose[node] + d / norm * lens[(node, child)]
            project(child, pose, lens)

    for i in range(n):
        body_h_i = float(np.linalg.norm(seq["head_top"][i] - seq["pelvis"][i])) / 0.4832
        scale_i = float(np.clip(body_h_i / max(body_h, 1e-6), 0.7, 1.35))
        lens_i = {k: v * scale_i for k, v in lengths.items()}
        pose = {k: seq[k][i].copy() for k in KEYPOINTS}
        project("pelvis", pose, lens_i)
        for k in KEYPOINTS:
            frames[i]["keypoints"][k] = [round(float(np.clip(pose[k][0], 0, 1)), 5),
                                         round(float(np.clip(pose[k][1], 0, 1)), 5)]


# ---------------------------------------------------------------------------
# Sequence-level silhouette limb fitting
#
# On 30-80px hazy Inside gameplay, MediaPipe locates the head / neck / pelvis
# reliably but systematically collapses the limbs (both legs merged into one
# direction, elbows dropped below the torso).  The dark foreground silhouette,
# however, is cleanly separable from the grey haze via morphological background
# estimation.  We therefore keep MediaPipe's torso and fit the 8 limb angles of
# the whole sequence jointly against the binary silhouette, with anatomical
# angle limits and a temporal smoothness prior.
# ---------------------------------------------------------------------------

# Bone thickness (radius, fraction of character height) for capsule rendering
_SIL_TH = {
    "torso": 0.048, "head": 0.058, "upper_arm": 0.022, "fore_arm": 0.017,
    "thigh": 0.034, "shin": 0.024, "foot": 0.016,
}
# (upper angle absolute, lower angle RELATIVE to upper) limits in degrees
_SIL_LIMITS = ((-125, 125), (-140, 140), (-125, 125), (-140, 140),
               (-150, 150), (-140, 140), (-150, 150), (-140, 140))


def _mask_matches_body(mask: np.ndarray, kp: dict) -> bool:
    """True when the silhouette actually covers the detected torso/head.

    In dark INSIDE scenes the morphological dark map often merges the boy
    with the dark floor/wall band, returning a full-width strip.  Fitting
    limbs against that strip drags feet/hands into background geometry, so
    such a mask must be discarded instead of trusted.
    """
    import cv2
    size = mask.shape[0]
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return False
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    # A wide, low strip is the dark floor/wall band, not a standing figure.
    if bw > 2.2 * bh:
        return False
    grown = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    hits = 0
    for k in ("head_top", "head", "neck", "pelvis", "shoulder_l", "shoulder_r"):
        x = int(round(float(kp[k][0]) * size))
        y = int(round(float(kp[k][1]) * size))
        x = max(0, min(size - 1, x))
        y = max(0, min(size - 1, y))
        if grown[y, x] > 0:
            hits += 1
    return hits >= 4


def _dark_mask_from_image(path: str | Path, pelvis_hint: tuple[float, float],
                          size: int = 512) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract the dark character silhouette as a binary mask near the pelvis.

    Fails closed on low-contrast scenes (open sea, fog, backlit haze) where the
    global Otsu threshold flags most of the frame as foreground: there it
    retries with a hard percentile threshold inside a hint-centered window
    (the boy is usually the darkest blob there), and returns ``None`` when no
    plausible silhouette remains so every silhouette-guided correction can
    skip the frame instead of fitting limbs to background texture.
    """
    import cv2
    with Image.open(path) as im:
        bgr = cv2.cvtColor(np.asarray(im.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    s = size / max(h, w)
    bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k)
    dark = cv2.GaussianBlur(np.clip(bg - g, 0, 255).astype(np.uint8), (0, 0), 1.0)

    def _pick(th: np.ndarray, hint_px: tuple[float, float], min_area: int):
        n, lab, stats, cent = cv2.connectedComponentsWithStats(th, 8)
        best, best_score = None, -1.0
        for j in range(1, n):
            area = stats[j, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            d = float(np.hypot(cent[j][0] - hint_px[0], cent[j][1] - hint_px[1])) / size
            if d > 0.14:
                continue
            score = area * np.exp(-(d / 0.18) ** 2)
            if score > best_score:
                best_score, best = score, j
        if best is None:
            return None
        mask = (lab == best).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return mask

    hint_px = (float(pelvis_hint[0]) * size, float(pelvis_hint[1]) * size)
    th = cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    mask = _pick(th, hint_px, 200)
    if mask is not None and float(np.mean(mask)) <= 0.50:
        return mask, dark

    # Saturated-scene fallback: hard local percentile threshold around the hint.
    x0 = int(np.clip((pelvis_hint[0] - 0.20) * size, 0, size - 32))
    x1 = int(np.clip((pelvis_hint[0] + 0.20) * size, 32, size))
    y0 = int(np.clip((pelvis_hint[1] - 0.26) * size, 0, size - 32))
    y1 = int(np.clip((pelvis_hint[1] + 0.24) * size, 32, size))
    win = dark[y0:y1, x0:x1]
    if win.size >= 400:
        loc = (win >= max(float(np.percentile(win, 90.0)), 8.0)).astype(np.uint8) * 255
        th2 = np.zeros_like(dark)
        th2[y0:y1, x0:x1] = loc
        m2 = _pick(th2, hint_px, 100)
        if m2 is not None and float(np.mean(m2)) <= 0.50:
            # _pick returns a full-size mask (same shape as th2 / dark): the
            # window is already encoded in th2, so do not paste it into a
            # cropped slice (that raised a broadcast error).
            return m2, dark
    return None, dark


def _sil_build_kp(mp: dict, H: float, facing: str, params: np.ndarray) -> dict[str, np.ndarray]:
    """Build 18 keypoints from MediaPipe torso + 8 PHYSICAL left/right limb angles.

    `params = [aL, bL, aR, bR, gL, dL, gR, dR]`:
      aL/aR = thigh absolute angle (0 = down, + = forward along `facing`)
      bL/bR = shin angle RELATIVE to thigh
      gL/gR = upper-arm absolute angle
      dL/dR = forearm angle RELATIVE to upper arm

    Crucially, front/back is NOT bound to left/right: each physical limb can
    swing forward or backward independently, so a walk/run gait can alternate
    which side leads instead of permanently labelling the front limb as `l`.
    """
    p = params.copy()
    p[1] += p[0]
    p[3] += p[2]
    p[5] += p[4]
    p[7] += p[6]
    aL, bL, aR, bR, gL, dL, gR, dR = p
    sg = 1.0 if facing == "right" else -1.0
    P = np.array(mp["pelvis"], dtype=float)
    N = np.array(mp["neck"], dtype=float)
    S = np.array([(mp["shoulder_l"][0] + mp["shoulder_r"][0]) * 0.5,
                  (mp["shoulder_l"][1] + mp["shoulder_r"][1]) * 0.5])
    HIP = np.array([(mp["hip_l"][0] + mp["hip_r"][0]) * 0.5,
                    (mp["hip_l"][1] + mp["hip_r"][1]) * 0.5])

    def limb(origin, ang1, ang2, l1, l2):
        a1, a2 = np.deg2rad(ang1) * sg, np.deg2rad(ang2) * sg
        j1 = origin + np.array([np.sin(a1), np.cos(a1)]) * l1
        return j1, j1 + np.array([np.sin(a2), np.cos(a2)]) * l2

    # Ratios from inside_boy.blend rest skeleton, normalized by total height 1.1252 m
    L_THIGH, L_SHIN, L_FOOT = 0.2295 * H, 0.2264 * H, 0.0744 * H
    # The gameplay view is slightly 3/4 perspective, so projected arms read
    # ~18% longer than the rest-rig ratio; keep the 2D reach able to touch the
    # visible hands (3D baking still aims the real bone lengths at the target).
    L_UPPER, L_FORE = 0.1502 * H, 0.1456 * H
    knee_l, ankle_l = limb(HIP, aL, bL, L_THIGH, L_SHIN)
    knee_r, ankle_r = limb(HIP, aR, bR, L_THIGH, L_SHIN)
    toe_l = ankle_l + np.array([sg * L_FOOT, 0.015 * H])
    toe_r = ankle_r + np.array([sg * L_FOOT, 0.015 * H])
    el_l, wr_l = limb(S, gL, dL, L_UPPER, L_FORE)
    el_r, wr_r = limb(S, gR, dR, L_UPPER, L_FORE)
    off = np.array([0.006 * H, 0.0])
    return {
        "pelvis": P, "neck": N,
        "head": np.array(mp["head"], dtype=float),
        "head_top": np.array(mp["head_top"], dtype=float),
        "shoulder_l": S + off, "shoulder_r": S - off,
        "hip_l": HIP + off, "hip_r": HIP - off,
        "elbow_l": el_l, "wrist_l": wr_l,
        "elbow_r": el_r, "wrist_r": wr_r,
        "knee_l": knee_l, "ankle_l": ankle_l, "toe_l": toe_l,
        "knee_r": knee_r, "ankle_r": ankle_r, "toe_r": toe_r,
    }


def _sil_render(kp: dict, H: float, size: int) -> np.ndarray:
    import cv2
    c = np.zeros((size, size), dtype=np.uint8)

    def seg(a, b, r):
        cv2.line(c, (int(round(a[0] * size)), int(round(a[1] * size))),
                 (int(round(b[0] * size)), int(round(b[1] * size))), 255,
                 max(1, int(round(2 * r * H * size))), cv2.LINE_8)
        cv2.circle(c, (int(round(a[0] * size)), int(round(a[1] * size))),
                   max(1, int(round(r * H * size))), 255, -1)

    seg(kp["pelvis"], kp["neck"], _SIL_TH["torso"])
    cv2.circle(c, (int(kp["head"][0] * size), int(kp["head"][1] * size)),
               max(1, int(round(_SIL_TH["head"] * H * size))), 255, -1)
    for s in ("l", "r"):
        seg(kp[f"shoulder_{s}"], kp[f"elbow_{s}"], _SIL_TH["upper_arm"])
        seg(kp[f"elbow_{s}"], kp[f"wrist_{s}"], _SIL_TH["fore_arm"])
        seg(kp[f"hip_{s}"], kp[f"knee_{s}"], _SIL_TH["thigh"])
        seg(kp[f"knee_{s}"], kp[f"ankle_{s}"], _SIL_TH["shin"])
        seg(kp[f"ankle_{s}"], kp[f"toe_{s}"], _SIL_TH["foot"])
    return c > 0


def _sil_score(kp: dict, H: float, mask: np.ndarray, mask_dil: np.ndarray | None = None) -> float:
    import cv2
    if mask_dil is None:
        mask_dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    sk = _sil_render(kp, H, mask.shape[0])
    inter = int(np.count_nonzero(sk & mask))
    union = int(np.count_nonzero(sk | mask))
    outside = int(np.count_nonzero(sk & ~mask_dil))
    return (inter / max(union, 1) + 0.15 * inter / max(int(np.count_nonzero(mask)), 1)
            - 1.20 * outside / max(int(np.count_nonzero(sk)), 1))


# Arm angles (upper absolute, forearm RELATIVE to upper) in degrees.  0 = down,
# + = forward along `facing`, - = backward.  Tighter than the generic limb
# limits so a wrist cannot float up beside the head during a running swing.
_ARM_LIMITS = ((-105, 110), (-115, 115), (-105, 110), (-115, 115))
_ARM_STARTS = (
    (70.0, -15.0, -55.0, -10.0),   # front arm forward, back arm trailing
    (90.0, -35.0, -75.0, -25.0),   # wide running swing
)


def _sil_score_arm(kp: dict, H: float, mask: np.ndarray, arm_dil: np.ndarray,
                   dist_arm: np.ndarray, bright: np.ndarray, bright_ref: float,
                   sh_y: float) -> float:
    """Arm score with explicit wrist anchoring to the silhouette and bright hands.

    In Inside the boy's hands are pale and stand out against the grey haze, so
    the local bright blob is a reliable hand cue.  Pure capsule IoU is too flat
    near the wrist (a 0.03 offset barely changes IoU), hence the endpoint
    distance penalty plus bright-hand attraction and an opposite-swing prior.
    """
    size = mask.shape[0]
    sk = _sil_render(kp, H, size)
    inter = int(np.count_nonzero(sk & mask))
    union = int(np.count_nonzero(sk | mask))
    outside = int(np.count_nonzero(sk & ~arm_dil))
    sc = (inter / max(union, 1) + 0.20 * inter / max(int(np.count_nonzero(mask)), 1)
          - 1.45 * outside / max(int(np.count_nonzero(sk)), 1))

    ext = 0.0
    for k in ("elbow_l", "wrist_l", "elbow_r", "wrist_r"):
        x, y = kp[k]
        ix = int(np.clip(x * size, 0, size - 1))
        iy = int(np.clip(y * size, 0, size - 1))
        ext += float(dist_arm[iy, ix])
    sc -= 1.10 * ext / max(H * size, 1.0)

    bh = 0.0
    for k in ("wrist_l", "wrist_r"):
        x, y = kp[k]
        ix = int(np.clip(x * size, 0, size - 1))
        iy = int(np.clip(y * size, 0, size - 1))
        # `bright` is a Gaussian-smoothed local-contrast field, so it gives a
        # continuous gradient towards a hand even 10-20px away.
        bh += min(float(bright[iy, ix]) / 6.0, 2.0)
    sc += 0.45 * bh

    # Hands must stay below the shoulder band and above the lower pelvis band.
    for k in ("wrist_l", "wrist_r"):
        hi = sh_y - 0.015 * H
        lo = kp["pelvis"][1] + 0.14 * H
        if kp[k][1] < hi:
            sc -= 2.50 * (hi - kp[k][1]) / H
        if kp[k][1] > lo:
            sc -= 2.50 * (kp[k][1] - lo) / H
    # Side-view running: the two hands swing to opposite sides of the torso.
    sep = abs(kp["wrist_l"][0] - kp["wrist_r"][0])
    if sep < 0.045:
        sc -= 0.90 * (0.045 - sep) / 0.045
    return sc


def _arm_angle_valid(p: np.ndarray) -> bool:
    """Validate a 4-element arm parameter vector (upper, forearm relative x2)."""
    for j in (0, 2):
        lo, hi = _ARM_LIMITS[j]
        if not (lo <= p[j] <= hi):
            return False
        lo, hi = _ARM_LIMITS[j + 1]
        if not (lo <= p[j + 1] <= hi):
            return False
    return True


# Leg angles: (thigh absolute, shin RELATIVE to thigh) in degrees.
# 0 = straight down, + = forward (facing direction), - = backward.
# In a running gait the knee bends backwards, so the shin cannot swing far
# forward of the thigh, and neither foot should fold up into the chest.
_LEG_LIMITS = ((-125, 100), (-125, 45), (-125, 100), (-125, 45))
_LEG_SHIN_ABS = (-155, 95)
_LEG_STARTS = (
    (10.0, -5.0, -85.0, -20.0),     # front leg down, back leg trailing
    (30.0, -15.0, -95.0, -20.0),    # wide running stride
    (-15.0, -5.0, -105.0, -30.0),   # back leg lifted high
)
_FIT_SIZE = 256


def _sil_score_leg(kp: dict, H: float, mask: np.ndarray, dil: np.ndarray,
                   dist: np.ndarray, dark: np.ndarray, dark_ref: float,
                   y_bot: float) -> float:
    """Silhouette score with strong foot anchoring for leg fitting.

    Uses a tight dilation (7x7), a coverage term (so the trailing leg's dark
    pixels must be covered), soft dark-contrast credit (so faint front-leg
    pixels missed by OTSU still attract the limb), and explicit endpoint
    distance penalties.  A stride-separation term keeps both legs from
    collapsing onto the same side of the body.
    """
    size = mask.shape[0]
    sk = _sil_render(kp, H, size)
    inter = int(np.count_nonzero(sk & mask))
    union = int(np.count_nonzero(sk | mask))
    outside = int(np.count_nonzero(sk & ~dil))
    sc = (inter / max(union, 1) + 0.45 * inter / max(int(np.count_nonzero(mask)), 1)
          - 1.90 * outside / max(int(np.count_nonzero(sk)), 1))
    sc += 0.35 * float(dark[sk].mean()) / max(dark_ref, 1e-3)

    ext = 0.0
    for k in ("ankle_l", "ankle_r", "toe_l", "toe_r"):
        x, y = kp[k]
        ix = int(np.clip(x * size, 0, size - 1))
        iy = int(np.clip(y * size, 0, size - 1))
        ext += float(dist[iy, ix])
    sc -= 1.25 * ext / max(H * size, 1.0)

    # At least one foot should reach the bottom of the character silhouette.
    lowest = max(kp["ankle_l"][1], kp["ankle_r"][1])
    if lowest < y_bot - 0.05 * H:
        sc -= 2.00 * (y_bot - 0.05 * H - lowest) / H
    # Neither foot may fold upward above the hip / into the torso.
    for s in ("l", "r"):
        ceiling = kp["pelvis"][1] - 0.10 * H
        if kp[f"ankle_{s}"][1] < ceiling:
            sc -= 3.50 * (ceiling - kp[f"ankle_{s}"][1]) / H
    # Running gait: the two legs must stay separated in the 2.5D side view.
    knee_sep = abs(kp["knee_l"][0] - kp["knee_r"][0])
    foot_sep = abs(kp["ankle_l"][0] - kp["ankle_r"][0])
    if knee_sep < 0.045:
        sc -= 1.40 * (0.045 - knee_sep) / 0.045
    if foot_sep < 0.060:
        sc -= 0.90 * (0.060 - foot_sep) / 0.060
    return sc


def _leg_angle_valid(p: np.ndarray) -> bool:
    for j in (0, 2):
        lo, hi = _LEG_LIMITS[j]
        if not (lo <= p[j] <= hi):
            return False
        lo, hi = _LEG_LIMITS[j + 1]
        if not (lo <= p[j + 1] <= hi):
            return False
        lo, hi = _LEG_SHIN_ABS
        if not (lo <= p[j] + p[j + 1] <= hi):
            return False
    return True


def _refine_arms_with_silhouette(kp: dict, H: float, mask: np.ndarray) -> None:
    """Reconstruct elbows with 2-bone IK from MediaPipe shoulder/wrist.

    The shoulder->wrist distance fixes the elbow to one of two circle
    intersections; the person mask picks the intersection that lies inside
    the silhouette (e.g. the bent running arm instead of a straight stick).
    """
    import cv2
    size = mask.shape[0]
    inside = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    L1, L2 = 0.1502 * H, 0.1456 * H

    def sample(pt) -> float:
        ix = int(np.clip(pt[0] * size, 0, size - 1))
        iy = int(np.clip(pt[1] * size, 0, size - 1))
        return float(inside[iy, ix])

    for s in ("l", "r"):
        sh = np.array(kp[f"shoulder_{s}"], dtype=float)
        wr = np.array(kp[f"wrist_{s}"], dtype=float)
        v = wr - sh
        d = float(np.linalg.norm(v))
        if d < 1e-4:
            continue
        u = v / d
        if d >= L1 + L2 - 1e-4:
            kp[f"elbow_{s}"] = [float(sh[0] + u[0] * L1), float(sh[1] + u[1] * L1)]
            continue
        a = (L1 * L1 - L2 * L2 + d * d) / (2.0 * d)
        h = math.sqrt(max(L1 * L1 - a * a, 0.0))
        base = sh + u * a
        perp = np.array([-u[1], u[0]])
        c1, c2 = base + perp * h, base - perp * h

        def score(c) -> float:
            m1 = sh + (c - sh) * 0.55
            m2 = c + (wr - c) * 0.55
            return sample(c) + 0.4 * (sample(m1) + sample(m2))

        s1, s2 = score(c1), score(c2)
        mp_el = np.array(kp[f"elbow_{s}"], dtype=float)
        if abs(s1 - s2) < 0.15:
            chosen = c1 if np.linalg.norm(c1 - mp_el) <= np.linalg.norm(c2 - mp_el) else c2
        else:
            chosen = c1 if s1 > s2 else c2
        kp[f"elbow_{s}"] = [float(np.clip(chosen[0], 0, 1)), float(np.clip(chosen[1], 0, 1))]


def silhouette_refine_sequence(frames: list[dict], enable: bool = True) -> None:
    """Jointly fit left/right limb angles to the character silhouette across frames.

    Requires each frame to have a `raw` path and `keypoints`/`facing`.  MediaPipe
    torso/head priors are recalibrated against the silhouette before fitting:
      * head_top/head/neck when the head is dropped,
      * pelvis/hip when MediaPipe drifts vertically (common on hazy running
        frames, where a 0.05 offset makes every leg miss the dark silhouette).
    Legs are then fitted with a multi-start search and foot-anchored scoring;
    arms keep the original silhouette-guided coordinate descent.
    """
    if not enable or len(frames) < 2:
        return
    import cv2

    raw_items = []
    keep: list[int] = []
    for fi, f in enumerate(frames):
        raw = f.get("raw")
        if not raw or not Path(raw).exists():
            return
        if f.get("pose_backend") == "rtmpose":
            # RTMPose joints are already well aligned; do not let the legacy
            # silhouette limb search pull them back toward the torso.
            continue
        mp = f["keypoints"]
        mask, dark = None, None
        mp_mask = f.get("mask")
        if mp_mask and Path(mp_mask).exists():
            try:
                import cv2 as _cv2
                with Image.open(mp_mask) as mim:
                    arr = np.asarray(mim.convert("L"), dtype=np.uint8)
                if arr.shape[0] != 512 or arr.shape[1] != 512:
                    arr = _cv2.resize(arr, (512, 512), interpolation=_cv2.INTER_AREA)
                cand = (arr > 127).astype(np.uint8)
                if int(np.count_nonzero(cand)) >= 200 and _mask_matches_body(cand, mp):
                    mask, dark = cand, arr.astype(np.float32)
            except Exception as exc:
                print(f"[silhouette] load mask failed for frame {fi}: {exc}", file=sys.stderr)
        if mask is None:
            mask, dark = _dark_mask_from_image(raw, (mp["pelvis"][0], mp["pelvis"][1]))
        if mask is None or int(np.count_nonzero(mask)) < 200 \
                or not _mask_matches_body(mask, mp):
            # Saturated / low-contrast scene: leave this frame's detection
            # untouched rather than fitting limbs to background texture.
            continue
        vis = f.get("vis")
        # Snapshot MediaPipe's L/R-labelled limb positions BEFORE the torso
        # recalibration and silhouette overwrite below.  These are the only
        # frame-by-frame cue that tells which physical side is near/leading.
        mp_limbs = {k: list(v) for k, v in mp.items()
                    if k not in ("head_top", "head", "neck", "pelvis")}
        raw_items.append((mp, mp_limbs, vis, f.get("facing", "right"), mask, dark,
                          bool(f.get("crop_used", False))))
        keep.append(fi)
    if not raw_items:
        return

    items = []
    for mp, mp_limbs, vis, facing, mask, dark, crop_used in raw_items:
        ys, xs = np.where(mask > 0)
        size = mask.shape[0]
        y_top = float(ys.min() / size)
        y_bot = float(ys.max() / size)

        # Correct MediaPipe's occasional head drop -- but only when the pose
        # came from the low-quality full-frame fallback.  Crop-and-track frames
        # carry a trustworthy head: the silhouette top there routinely lands on
        # background geometry (wreckage, furniture corners) that would drag
        # the rebuilt head up and off the boy.
        head_x = float(mp["head_top"][0])
        near_head = np.abs(xs / size - head_x) < 0.025
        y_top_head = float(ys[near_head].min() / size) if np.any(near_head) else y_top
        gap = mp["head_top"][1] - y_top_head
        head_like = False
        top_band = np.empty(0, dtype=xs.dtype)
        if not crop_used and 0.025 < gap < 0.10:
            band_top = int(ys[near_head].min()) if np.any(near_head) else int(ys.min())
            top_band = xs[ys < band_top + max(2, int(0.015 * size))]
        if len(top_band):
            band_w = (float(top_band.max()) - float(top_band.min())) / size
            band_cx = (float(top_band.max()) + float(top_band.min())) / (2.0 * size)
            body_h = max(float(y_bot) - y_top_head, 0.05)
            head_like = band_w < 0.30 * body_h and abs(band_cx - head_x) < 0.045
        if head_like:
            hx = float(np.median(top_band) / size)
            up = np.array(mp["neck"], dtype=float) - np.array(mp["pelvis"], dtype=float)
            up /= max(float(np.linalg.norm(up)), 1e-6)
            H_est = float(np.clip(y_bot - y_top_head, 0.12, 0.30))
            new_top = np.array([hx, y_top_head])
            new_head = new_top - up * (0.101 / 1.1252 * H_est)
            new_neck = new_top - up * (0.225 / 1.1252 * H_est)
            mp["head_top"] = [float(new_top[0]), float(new_top[1])]
            mp["head"] = [float(new_head[0]), float(new_head[1])]
            mp["neck"] = [float(new_neck[0]), float(new_neck[1])]

        # Character height from silhouette: head_top -> lowest dark foot pixel.
        # Running strides shorten this to ~0.92 of the rest height.
        head_top_y = float(mp["head_top"][1])
        H = float(np.clip((y_bot - head_top_y) / 0.92, 0.12, 0.32))
        # Pelvis sits at 0.4832 of the rest height below head_top.  MediaPipe
        # can drift 0.05-0.08 downward on hazy frames; correct it here so the
        # leg chains originate from the actual hip of the silhouette.
        pelvis_target = head_top_y + 0.4832 * H
        err = float(np.clip(pelvis_target - mp["pelvis"][1], -0.09, 0.09))
        if abs(err) > 0.012:
            for k in ("pelvis", "hip_l", "hip_r"):
                mp[k][1] = float(np.clip(mp[k][1] + 0.85 * err, 0, 1))

        if size != _FIT_SIZE:
            mask = cv2.resize(mask, (_FIT_SIZE, _FIT_SIZE), interpolation=cv2.INTER_NEAREST)
            dark = cv2.resize(dark, (_FIT_SIZE, _FIT_SIZE), interpolation=cv2.INTER_AREA)
        # Local bright contrast isolates the boy's pale hands from the grey haze.
        with Image.open(raw) as im:
            gray = cv2.cvtColor(np.asarray(im.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray = cv2.resize(gray, (_FIT_SIZE, _FIT_SIZE), interpolation=cv2.INTER_AREA)
        bright = cv2.GaussianBlur(np.clip(gray - cv2.GaussianBlur(gray, (0, 0), 3.0), 0, 255), (0, 0), 1.0)
        shx = 0.5 * (mp["shoulder_l"][0] + mp["shoulder_r"][0])
        shy = 0.5 * (mp["shoulder_l"][1] + mp["shoulder_r"][1])
        yy, xx = np.mgrid[0:_FIT_SIZE, 0:_FIT_SIZE].astype(np.float32) / _FIT_SIZE
        # Mask out the head/face highlight and the torso's bright rim so only
        # genuine hand blobs outside the body core remain as hand cues.
        bright[(xx > shx - 0.012) & (yy < shy + 0.025)] = 0.0
        bright[(xx > shx - 0.030) & (xx < shx + 0.025) & (yy > shy + 0.020)] = 0.0
        pel_y = float(mp["pelvis"][1])
        bright[(yy < shy - 0.035) | (yy > pel_y + 0.18)] = 0.0
        zone = bright[(yy > shy + 0.025) & (yy < pel_y + 0.12)]
        bright_ref = max(float(np.percentile(zone, 98)) if zone.size else 0.0, 8.0)

        # Suppress distant horizontal background haze/shadow bands so they
        # cannot pull a leg away from the character's own silhouette.
        torso_x = 0.5 * (mp["neck"][0] + mp["pelvis"][0])
        x_norm = np.arange(_FIT_SIZE, dtype=np.float32) / _FIT_SIZE
        x_win = np.exp(-((x_norm - torso_x) / 0.16) ** 2)
        dark = dark * x_win[None, :]
        leg_mask = (mask * (x_win > 0.20)[None, :]).astype(np.uint8)
        dist = cv2.distanceTransform((1 - leg_mask).astype(np.uint8), cv2.DIST_L2, 3)
        dil = cv2.dilate(leg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        # The pale hands are often brighter than the OTSU dark threshold, so
        # they fall outside the binary silhouette.  Treat strong bright blobs
        # as foreground support too, otherwise the wrist gets pulled off the
        # visible hand back onto the dark torso.
        support = ((mask > 0) | (bright > max(4.5, 0.18 * bright_ref))).astype(np.uint8)
        arm_dil = cv2.dilate(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        dist_arm = cv2.distanceTransform((1 - support).astype(np.uint8), cv2.DIST_L2, 3)
        bright_smooth = cv2.GaussianBlur(bright, (0, 0), 4.0)
        dark_ref = max(float(dark[leg_mask > 0].mean()), 1e-3)
        items.append((mp, mp_limbs, vis, H, facing, leg_mask, dist, dil, arm_dil, dist_arm,
                      bright_smooth, bright_ref, dark, dark_ref, y_bot, shy))

    n = len(items)
    ALL_LIMITS = np.array([
        _LEG_LIMITS[0], _LEG_LIMITS[1], _LEG_LIMITS[2], _LEG_LIMITS[3],
        _ARM_LIMITS[0], _ARM_LIMITS[1], _ARM_LIMITS[2], _ARM_LIMITS[3],
    ], dtype=float)
    arm_lam = 0.008
    leg_lam = 0.012

    def _ang(vec: np.ndarray, sg: float) -> float:
        return float(np.rad2deg(np.arctan2(float(vec[0]) * sg, float(vec[1]))))

    def _build_anchors(item, swap: bool):
        """MediaPipe L/R anchor angles + visibility-derived trust weights.

        `swap=True` tests the global hypothesis that MediaPipe's left/right
        labels are inverted relative to the character's physical limbs.  The
        silhouette score itself is symmetric under L<->R swap, so comparing the
        two hypotheses uses MediaPipe's depth/visibility as the tie-breaker.
        """
        _mp, mp_limbs, vis, _H, facing, *_ = item
        sg = 1.0 if facing == "right" else -1.0
        s, o = ("r", "l") if swap else ("l", "r")

        def chain(origin, mid, end):
            a1 = _ang(np.array(mp_limbs[mid]) - np.array(mp_limbs[origin]), sg)
            a2 = _ang(np.array(mp_limbs[end]) - np.array(mp_limbs[mid]), sg) - a1
            return a1, a2

        aL, bL = chain(f"hip_{s}", f"knee_{s}", f"ankle_{s}")
        aR, bR = chain(f"hip_{o}", f"knee_{o}", f"ankle_{o}")
        gL, dL = chain(f"shoulder_{s}", f"elbow_{s}", f"wrist_{s}")
        gR, dR = chain(f"shoulder_{o}", f"elbow_{o}", f"wrist_{o}")
        anchor = np.clip(np.array([aL, bL, aR, bR, gL, dL, gR, dR], dtype=float),
                         ALL_LIMITS[:, 0], ALL_LIMITS[:, 1])

        def w(idx):
            if vis is None:
                return 0.6
            return float(np.clip((float(vis[idx]) - 0.12) / 0.55, 0.0, 1.0))

        weights = np.array([w(L_KNEE), w(L_ANKLE), w(R_KNEE), w(R_ANKLE),
                            0.4 * w(L_ELBOW), w(L_WRIST),
                            0.4 * w(R_ELBOW), w(R_WRIST)], dtype=float)
        if swap:
            weights = weights[[2, 3, 0, 1, 6, 7, 4, 5]]
        return anchor, weights

    def _gait_pen(p: np.ndarray) -> float:
        """Soft anti-phase + contra-lateral swing prior (L/R-swap invariant).

        A walk/run has left/right legs 180 deg out of phase (aL + aR ~ 0) and
        each arm swinging opposite to the same-side leg (gL + aL ~ 0).  These
        priors let the alternation propagate through frames where MediaPipe
        loses one of the limbs, without overriding non-gait poses.
        """
        return (0.10 * ((p[0] + p[2]) / 60.0) ** 2
                + 0.06 * ((p[4] + p[6]) / 60.0) ** 2
                + 0.05 * (((p[4] + p[0]) / 70.0) ** 2
                          + ((p[6] + p[2]) / 70.0) ** 2))

    def _rel_evidence(item, swap: bool):
        """MediaPipe's L/R forwardness (deg) + visibility confidence.

        Positive means the `s` side leads.  Both ankles/knees are usually
        visible even on hazy frames, so this is the most reliable cue for which
        physical leg is swinging forward as the gait alternates.
        """
        _mp, mp_limbs, vis, _H, facing, *_ = item
        sg = 1.0 if facing == "right" else -1.0
        s, o = ("r", "l") if swap else ("l", "r")

        def w(idx):
            if vis is None:
                return 0.6
            return float(np.clip((float(vis[idx]) - 0.12) / 0.55, 0.0, 1.0))

        wl = min(w(L_KNEE), w(L_ANKLE))
        wr = min(w(R_KNEE), w(R_ANKLE))
        d_leg = 0.5 * ((mp_limbs[f"knee_{s}"][0] - mp_limbs[f"knee_{o}"][0])
                       + (mp_limbs[f"ankle_{s}"][0] - mp_limbs[f"ankle_{o}"][0]))
        return float(np.clip(d_leg * sg * 700.0, -70.0, 70.0)), min(1.0, wl + wr)

    def _smooth_evidence(raw: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        vals = np.array([v for v, _ in raw], dtype=float)
        conf = np.array([c for _, c in raw], dtype=float)
        out = np.zeros(n, dtype=float)
        for i in range(n):
            acc, wsum = 0.0, 0.0
            for j, k in ((i - 1, 1.0), (i, 2.0), (i + 1, 1.0)):
                if 0 <= j < n:
                    ww = k * max(conf[j], 0.05)
                    acc += ww * vals[j]
                    wsum += ww
            out[i] = acc / max(wsum, 1e-6)
        return out, conf

    def _prior_pen(p: np.ndarray, old_p: np.ndarray, anchor: np.ndarray,
                   weights: np.ndarray, is_leg: bool, rel_target: float,
                   rel_conf: float) -> float:
        pen = 0.30 * float(np.sum(weights * ((p - anchor) / 45.0) ** 2))
        pen += _gait_pen(p)
        # MediaPipe L/R forwardness drives the alternating phase; contra-lateral
        # coupling transfers the same phase to the arms.
        pen += 0.55 * rel_conf * (((p[0] - p[2]) - rel_target) / 45.0) ** 2
        pen += 0.22 * rel_conf * (((p[4] - p[6]) + rel_target) / 45.0) ** 2
        idx = range(4) if is_leg else range(4, 8)
        lam = leg_lam if is_leg else arm_lam
        pen += lam * float(np.sum((p[list(idx)] - old_p[list(idx)]) ** 2)) / 100.0
        return pen

    def _fit_phase(swap: bool):
        anchors, weights = zip(*[_build_anchors(it, swap) for it in items])
        rel_target, rel_conf = _smooth_evidence([_rel_evidence(it, swap) for it in items])
        P = np.array([a.copy() for a in anchors], dtype=float)

        def arm_score(i: int, p: np.ndarray, old_p: np.ndarray) -> float:
            mp, _mpl, _vis, H, facing, mask, _dist, _dil, arm_dil, dist_arm, bright, bright_ref, \
                _dark, _dark_ref, _y_bot, sh_y = items[i]
            sc = _sil_score_arm(_sil_build_kp(mp, H, facing, p), H, mask, arm_dil,
                                dist_arm, bright, bright_ref, sh_y)
            return sc - _prior_pen(p, old_p, anchors[i], weights[i], False,
                                   rel_target[i], rel_conf[i])

        def leg_score(i: int, p: np.ndarray, old_p: np.ndarray) -> float:
            mp, _mpl, _vis, H, facing, mask, dist, dil, _arm_dil, _dist_arm, _bright, _bright_ref, \
                dark, dark_ref, y_bot, _sh_y = items[i]
            sc = _sil_score_leg(_sil_build_kp(mp, H, facing, p), H, mask, dil, dist, dark, dark_ref, y_bot)
            return sc - _prior_pen(p, old_p, anchors[i], weights[i], True,
                                   rel_target[i], rel_conf[i])

        # Arms come from the high-resolution MediaPipe crop detection (pale
        # hands/forearms are strong cues); the side-view capsule IoU fit used
        # to pull both wrists onto the torso.  Only legs are searched here;
        # elbows are reconstructed afterward with a silhouette-aware 2-bone IK.
        for _outer in range(2):
            for direction in (1, -1):
                order = range(n) if direction == 1 else range(n - 1, -1, -1)
                for i in order:
                    old_p = P[i - direction] if 0 <= i - direction < n else P[i]
                    starts = [anchors[i][:4].copy(), np.array(_LEG_STARTS[0], dtype=float)]
                    if direction == -1 or i > 0:
                        starts.append(old_p[:4].copy())
                    best_leg, best_sc = None, -1e9
                    for st in starts:
                        cand = P[i].copy()
                        cand[:4] = st
                        if not _leg_angle_valid(cand[:4]):
                            continue
                        for rng, stp in ((42, 9), (15, 6)):
                            for j in range(4):
                                lo, hi = _LEG_LIMITS[j]
                                grid = np.linspace(max(lo, cand[j] - rng), min(hi, cand[j] + rng), stp)
                                bv, bs = cand[j], leg_score(i, cand, old_p)
                                for v in grid:
                                    cand[j] = v
                                    if not _leg_angle_valid(cand[:4]):
                                        continue
                                    sc = leg_score(i, cand, old_p)
                                    if sc > bs:
                                        bs, bv = sc, float(v)
                                cand[j] = bv
                        sc = leg_score(i, cand, old_p)
                        if sc > best_sc:
                            best_sc, best_leg = sc, cand[:4].copy()
                    if best_leg is not None:
                        P[i, :4] = best_leg
        total = sum(leg_score(i, P[i], P[i]) for i in range(n))
        return total, P

    # Keep MediaPipe's world-space L/R labels as the baseline (its z/visibility
    # are internally consistent with them).  A global L/R flip is available as
    # an explicit user override, since a pure side view cannot resolve it alone.
    total0, P0 = _fit_phase(False)
    P = P0
    for f in frames:
        f["side_phase_swapped"] = False

    for row, (mp, _mpl, _vis, H, facing, *_rest) in enumerate(items):
        kp = _sil_build_kp(mp, H, facing, P[row])
        out = frames[keep[row]]["keypoints"]
        # torso/head were recalibrated in-place on mp == out; arms keep the
        # high-resolution MediaPipe shoulder/wrist (the capsule fit pulled
        # wrists onto the torso).  Only legs are replaced by the silhouette fit.
        for k in ("hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r", "toe_l", "toe_r"):
            out[k] = [round(float(np.clip(kp[k][0], 0, 1)), 5),
                      round(float(np.clip(kp[k][1], 0, 1)), 5)]
        _refine_arms_with_silhouette(out, H, items[row][5])

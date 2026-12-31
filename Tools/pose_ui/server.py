"""Minimal local Web UI for InsideBoy video->Blender pose retargeting.

Run:
    python Tools/pose_ui/server.py
Then open http://127.0.0.1:8766 in a browser.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

TOOLS_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = TOOLS_DIR.parent
UI_DIR = Path(__file__).resolve().parent
WORK_ROOT = UI_DIR / "work"
UPLOAD_DIR = WORK_ROOT / "uploads"
LEGACY_SOURCE_BLEND = PROJECT_DIR / "Assets" / "Characters" / "InsideBoy" / "inside_boy.blend"
DEFAULT_BLEND = PROJECT_DIR / "Assets" / "Characters" / "InsideBoy" / "inside_boy_v2.blend"
CREATE_CHARACTER_SCRIPT = TOOLS_DIR / "create_character_for_rig.py"
DEFAULT_HEIGHT = 1.6
BLENDER_EXE = Path("D:/Software/Blender-5.2/blender.exe")

sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(UI_DIR))
from extract_frames import extract_exact_frames, draw_grid, probe_fps, probe_frame_pts  # noqa: E402
from preview_poses import draw_pose, sanity_check  # noqa: E402
from pose_common import KEYPOINTS, empty_pose, validate_poses_data  # noqa: E402
import pose_estimate  # noqa: E402
import pose_rtmpose  # noqa: E402
import pose3d  # noqa: E402

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"


def parse_time_ms(text: str) -> float:
    """Parse '00:00:03.623', '00:03.147', '03.147', '3.623s', '3623ms', '3623'."""
    s = str(text).strip()
    if not s:
        raise ValueError("时间不能为空")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*ms", s, re.I)
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*s", s, re.I)
    if m:
        return float(m.group(1)) * 1000.0
    parts = s.split(":")
    if len(parts) == 1:
        val = float(parts[0])
        return val * 1000.0 if "." in parts[0] else val  # 3.147 -> sec, 3623 -> ms
    if len(parts) == 2:
        return (int(parts[0]) * 60 + float(parts[1])) * 1000.0
    if len(parts) == 3:
        return (int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])) * 1000.0
    raise ValueError(f"无法解析时间: {text}")


def clip_id_for(video: Path) -> str:
    # Strip the upload timestamp prefix so uploaded and absolute-path copies of
    # the same clip share one working directory (and keep the same video_url).
    stem = re.sub(r"^\d+_", "", video.stem)
    return re.sub(r"[^A-Za-z0-9_-]", "_", stem)[:48]


def safe_path(base: Path, rel: str) -> Path:
    p = (base / rel).resolve()
    if not str(p).startswith(str(base.resolve())):
        raise ValueError("path outside workspace")
    return p


def resolve_video(video_arg: str) -> Path:
    if isinstance(video_arg, str) and video_arg.startswith("/work/"):
        return safe_path(WORK_ROOT, urllib.parse.unquote(video_arg[len("/work/"):]))
    return Path(video_arg)


def _save_frame_silhouette(sil: dict, path: Path) -> bool:
    """Composite a crop-space MediaPipe person mask into a 512x512 frame mask."""
    try:
        import cv2
        mask = np.asarray(sil["mask"], dtype=np.float32)
        x0, y0, x1, y1 = sil["window"]
        size = 512
        canvas = np.zeros((size, size), dtype=np.float32)
        ix0, iy0 = int(round(x0 * size)), int(round(y0 * size))
        ix1 = min(size, max(ix0 + 1, int(round(x1 * size))))
        iy1 = min(size, max(iy0 + 1, int(round(y1 * size))))
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        m = cv2.resize(mask, (ix1 - ix0, iy1 - iy0), interpolation=cv2.INTER_AREA)
        canvas[iy0:iy1, ix0:ix1] = m
        Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8)).save(path)
        return True
    except Exception as exc:
        print(f"[silhouette] save mask failed: {exc}", file=sys.stderr)
        return False


def retry_undetected_with_neighbor_crop(frames: list[dict]) -> None:
    """Re-run the detector on undetected frames using a neighbor's person crop.

    Full-frame MediaPipe can miss the tiny dark INSIDE figure on some frames,
    while the zoomed crop window of an adjacent detected frame usually still
    contains him.  This raises the recognized-frame rate without inventing pose.
    """
    good = [f for f in frames if f.get("detected")]
    if not good:
        return
    for f in frames:
        if f.get("detected"):
            continue
        raw = f.get("raw")
        if not raw or not Path(raw).exists():
            continue
        ref = min(good, key=lambda g: abs(g["index"] - f["index"]))
        pts = np.asarray([ref["keypoints"][k] for k in ref["keypoints"]], dtype=float)
        bbox = pose_estimate._kp_span_bbox(pts, np.ones(len(pts)))
        win = pose_estimate._crop_window(bbox, margin=0.45) if bbox is not None else None
        if win is None:
            continue
        try:
            est = pose_estimate.estimate_pose(Path(raw), forced_window=win)
        except Exception:
            continue
        if not est.get("detected"):
            continue
        for k in ("keypoints", "facing", "confidence", "vis", "z", "near_side", "pose_backend"):
            f[k] = est.get(k)
        f["detected"] = True
        f["crop_used"] = bool(est.get("crop"))
        f["crop_retry_from"] = ref["index"]


def run_extract(video: Path, start_ms: float, end_ms: float, count: int,
                auto_pose: bool, scale: int = 4, video_url: str = "",
                silhouette_fit: bool = True) -> dict:
    if not video.exists():
        raise FileNotFoundError(video)
    if not video_url:
        try:
            rel = video.resolve().relative_to(UPLOAD_DIR.resolve())
            video_url = "/work/uploads/" + urllib.parse.quote(rel.as_posix())
        except ValueError:
            pass
    if count < 1 or count > 200:
        raise ValueError("抽帧个数需在 1..200 之间")
    if end_ms < start_ms:
        raise ValueError("结束时间不能早于开始时间")

    work = WORK_ROOT / clip_id_for(video)
    work.mkdir(parents=True, exist_ok=True)
    if count == 1:
        times = [start_ms]
    else:
        # Dense sampling: when enough frames are requested to cover the source
        # frames inside [start, end], take every real source PTS in the range.
        # Evenly spaced target times snapped to "latest PTS <= t" used to
        # duplicate a frame and skip its neighbour, which read as a hitch.
        times = None
        try:
            pts_ms = [round(p * 1000.0, 3) for p in probe_frame_pts(video)]
            pre = [t for t in pts_ms if t <= start_ms + 0.5]
            avail = ([pre[-1]] if pre else []) + [t for t in pts_ms
                                                  if start_ms + 0.5 < t <= end_ms + 0.5]
        except Exception:
            avail = []
        if avail and count >= len(avail):
            times = avail
        elif avail:
            # Spread the requested count evenly over the real source frames.
            idx = [round(i * (len(avail) - 1) / (count - 1)) for i in range(count)]
            times = [avail[j] for j in idx]
        if not times:
            times = [start_ms + (end_ms - start_ms) * i / (count - 1) for i in range(count)]
    extracted = extract_exact_frames(video, times, work)
    frames = []
    for i, (raw, actual_ms) in enumerate(extracted):
        t_ms = actual_ms
        with Image.open(raw) as im:
            w, h = im.size
            up = im.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
        grid = draw_grid(up, t_ms, i)
        grid.save(work / f"frame_{i:02d}_grid.png")
        est = pose_estimate.estimate_pose(raw, want_silhouette=True) if auto_pose else {
            "keypoints": empty_pose(), "facing": "right", "detected": False, "confidence": 0.0}
        sil = est.pop("silhouette", None) if isinstance(est, dict) else None
        mask_path = None
        if sil is not None:
            cand = work / f"mask_{i:02d}.png"
            if _save_frame_silhouette(sil, cand):
                mask_path = str(cand)
        entry = {
            "index": i,
            "timestamp_ms": round(t_ms, 3),
            "raw": str(raw),
            "grid": str(work / f"frame_{i:02d}_grid.png"),
            "overlay": str(work / f"preview_{i:02d}.png"),
            "size": [w, h],
            "grid_size": list(up.size),
            "keypoints": est["keypoints"],
            "facing": est["facing"],
            "detected": est["detected"],
            "confidence": est.get("confidence", 0.0),
            "vis": est.get("vis"),
            "z": est.get("z"),
            "near_side": est.get("near_side"),
            "crop_used": bool(est.get("crop")),
            "pose_backend": est.get("pose_backend", "mediapipe"),
            "mask": mask_path,
        }
        frames.append(entry)
        draw_pose(up, entry["keypoints"], entry["facing"]).save(entry["overlay"])

    if auto_pose:
        retry_undetected_with_neighbor_crop(frames)
        pose_estimate.fill_missing_poses(frames)
        # Side-view leg labels must alternate consistently over the whole clip;
        # resolve them with a sequence-level pass before smoothing / 3D solve.
        if any(f.get("pose_backend") == "rtmpose" for f in frames):
            pose_rtmpose.correct_gait_leg_sides_sequence(frames)
        pose_estimate.silhouette_refine_sequence(frames, enable=silhouette_fit)
        pose_estimate.temporal_refine(frames)
        for entry in frames:
            with Image.open(entry["grid"]) as gim:
                draw_pose(gim, entry["keypoints"], entry["facing"]).save(entry["overlay"])
            entry["warnings"] = sanity_check(entry["keypoints"])
            if "inherited_from" in entry:
                entry["warning"] = f"未检测到，沿用第 {entry['inherited_from']} 帧"

    # Solve fixed-bone-length 3D joints with one shared camera scale for the clip.
    solved3d = pose3d.solve_3d_sequence(frames, in_place=True) if auto_pose else []
    if auto_pose:
        pose3d.smooth_solved_sequence(solved3d)
        # Temporally smoothing the raw solve pulls the hip sockets back to a
        # square hip line (its PBD re-symmetrizes hips each iteration), so the
        # stride-driven pelvis yaw is re-applied on the smoothed sequence.
        for item in solved3d:
            P = pose3d.dict_to_joints(item["joints"])
            P = pose3d.apply_pelvis_yaw(P)
            P[:, 0] -= P[pose3d._JIDX["pelvis"], 0]
            item["joints"] = pose3d.joint_dict(P)
            item["bone_error"] = round(pose3d.max_bone_error(P), 6)
    for entry, p3 in zip(frames, solved3d):
        entry["pose3d"] = p3
        entry["keypoints3d"] = p3["joints"]
        # The 3D solver enforces fixed rig bone lengths, so its exact 2D
        # projection differs a few percent from the raw 2D detector joints.
        # Use that projection as the stored 2D pose so the 2D and 3D
        # skeletons overlap pixel-for-pixel (also fixes derived head, which
        # used to lag at chest x).  Manual edits still keep their own 2D.
        proj = pose3d.project_3d_to_2d(p3["joints"], p3)
        if proj:
            entry["keypoints"] = {
                k: [round(float(proj[k][0]), 5), round(float(proj[k][1]), 5)]
                for k in entry["keypoints"] if k in proj
            }
        entry["warnings"] = sanity_check(entry["keypoints"])
        if auto_pose:
            with Image.open(entry["grid"]) as gim:
                draw_pose(gim, entry["keypoints"], entry["facing"]).save(entry["overlay"])

    poses = {
        "video": str(video),
        "video_url": video_url,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "count": len(frames),
        "fps": probe_fps(video) or 24,
        "near_side": frames[0].get("near_side") if frames else None,
        "rig3d": pose3d.rig_info(),
        # Keep every per-frame field (confidence, vis, z, near_side, crop_used,
        # warnings...): later API calls re-read poses.json and rely on them,
        # e.g. silhouette_refine_sequence skips head re-anchoring on crop frames.
        "frames": [dict(f) for f in frames],
    }
    (work / "poses.json").write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "manifest.json").write_text(json.dumps({"frames": [
        {"index": f["index"], "timestamp_ms": f["timestamp_ms"], "raw": f["raw"],
         "grid": f["grid"], "size": f["size"], "grid_size": f["grid_size"]}
        for f in frames]}, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "work_dir": str(work),
        "poses_path": str(work / "poses.json"),
        "video_url": video_url,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "frames": [
            {"index": f["index"], "timestamp_ms": f["timestamp_ms"],
             "detected": f["detected"], "confidence": f.get("confidence", 0.0),
             "facing": f["facing"], "warnings": f.get("warnings", []),
             "warning": f.get("warning", ""),
             "pose_backend": f.get("pose_backend", "mediapipe"),
             "raw_url": f"/work/{work.name}/frame_{f['index']:02d}.png",
             "size": f["size"],
             "grid_url": f"/work/{work.name}/frame_{f['index']:02d}_grid.png",
            "overlay_url": f"/work/{work.name}/preview_{f['index']:02d}.png",
            "keypoints": f["keypoints"],
            "pose3d": f.get("pose3d"), "keypoints3d": f.get("keypoints3d")}
            for f in frames
        ],
    }


def solve_3d_for_frame(keypoints: dict, facing: str, meta: dict | None,
                       first_pelvis_u: float, preserve: dict | None = None) -> dict:
    """Solve 3D for one edited 2D frame, keeping the clip's shared scale if known."""
    if meta and meta.get("scale"):
        ground_v = pose3d._ground_v(keypoints, float(meta["scale"]))
        P, _err = pose3d._solve_3d_fixed_scale(
            keypoints, float(meta["scale"]), facing, 0.0,
            float(meta.get("u0", first_pelvis_u)), ground_v,
            preserve=preserve)
        P[:, 0] -= P[pose3d._JIDX["pelvis"], 0]
        return {
            "joints": pose3d.joint_dict(P),
            "scale": float(meta["scale"]),
            # Per-frame pelvis u keeps 2D <-> 3D back-projection consistent.
            "u0": round(float(keypoints["pelvis"][0]), 5),
            "ground_v": round(ground_v, 5),
            "facing": facing,
            "bone_error": round(pose3d.max_bone_error(P), 6),
        }
    return pose3d.solve_3d_from_2d(keypoints, facing, in_place=True,
                                   first_pelvis_u=float(keypoints["pelvis"][0]))


def load_work_result(work: Path) -> dict:
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    if not poses.get("rig3d"):
        poses["rig3d"] = pose3d.rig_info()
    if any(not pf.get("keypoints3d") for pf in poses["frames"]):
        solved = pose3d.solve_3d_sequence(
            [{"keypoints": pf["keypoints"], "facing": pf.get("facing", "right")}
             for pf in poses["frames"]], in_place=True)
        for pf, p3 in zip(poses["frames"], solved):
            if not pf.get("keypoints3d"):
                pf["pose3d"] = p3
                pf["keypoints3d"] = p3["joints"]
        poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
    frames = []
    for pf in poses["frames"]:
        i = pf["index"]
        kp = pf["keypoints"]
        if pf.get("keypoints3d") and pf.get("pose3d"):
            try:
                proj = pose3d.project_3d_to_2d(pf["keypoints3d"], pf["pose3d"])
                if "head" in proj:
                    kp = dict(kp)
                    kp["head"] = proj["head"]
            except Exception:
                pass
        frames.append({
            "index": i, "timestamp_ms": pf["timestamp_ms"],
            "detected": pf.get("detected", True), "confidence": pf.get("confidence", 1.0),
            "vis": pf.get("vis"), "z": pf.get("z"), "near_side": pf.get("near_side"),
            "crop_used": bool(pf.get("crop_used", False)),
            "pose_backend": pf.get("pose_backend", "mediapipe"),
            "facing": pf.get("facing", "right"), "warnings": sanity_check(kp),
            "warning": "", "raw_url": f"/work/{work.name}/frame_{i:02d}.png",
            "grid_url": f"/work/{work.name}/frame_{i:02d}_grid.png",
            "overlay_url": f"/work/{work.name}/preview_{i:02d}.png",
            "keypoints": kp,
            "pose3d": pf.get("pose3d"), "keypoints3d": pf.get("keypoints3d"),
        })
    video_url = poses.get("video_url", "")
    if not video_url and poses.get("video"):
        src = Path(poses["video"])
        for cand in UPLOAD_DIR.glob("*_" + src.name):
            video_url = "/work/uploads/" + urllib.parse.quote(cand.name)
            break
    return {"work_dir": str(work), "poses_path": str(work / "poses.json"),
            "video_url": video_url,
            "last_polish": poses.get("last_polish"),
            "manual_edits": poses.get("manual_edits", {}),
            "start_ms": poses.get("start_ms", frames[0]["timestamp_ms"] if frames else 0),
            "end_ms": poses.get("end_ms", frames[-1]["timestamp_ms"] if frames else 0),
            "frames": frames}


def swap_lr_2d(kp: dict) -> dict:
    """Swap every left/right 2D keypoint pair."""
    out = {}
    for k, v in kp.items():
        if k.endswith("_l"):
            out[k[:-2] + "_r"] = list(v)
        elif k.endswith("_r"):
            out[k[:-2] + "_l"] = list(v)
        else:
            out[k] = list(v)
    return out


def swap_sides(work: Path, scope: str = "frame", index: int = 0) -> dict:
    """Flip the global left/right interpretation of one frame or the whole clip."""
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    frames = poses["frames"]
    if not frames:
        raise ValueError("no frames")
    targets = range(len(frames)) if scope == "all" else [index]
    first_u = float(frames[0]["keypoints"]["pelvis"][0])
    for i in targets:
        if i < 0 or i >= len(frames):
            raise ValueError("frame index out of range")
        pf = frames[i]
        kp = swap_lr_2d(pf["keypoints"])
        solved = solve_3d_for_frame(kp, pf["facing"], pf.get("pose3d"), first_u)
        proj = pose3d.project_3d_to_2d(solved["joints"], solved)
        if "head" in proj:
            kp["head"] = proj["head"]
        pf["keypoints"] = kp
        pf["pose3d"] = solved
        pf["keypoints3d"] = solved["joints"]
        with Image.open(work / f"frame_{i:02d}_grid.png") as im:
            draw_pose(im, kp, pf["facing"]).save(work / f"preview_{i:02d}.png")
    # Left/right identity flips, so old hand-edit protection no longer applies.
    manual = poses.get("manual_edits", {})
    if scope == "all":
        poses["manual_edits"] = {}
    else:
        manual.pop(str(index), None)
    poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"swapped": list(targets), "frames": len(frames)}


def save_pose_and_overlay(work: Path, index: int, keypoints: dict | None, facing: str,
                          keypoints3d: dict | None = None, mode: str = "2d",
                          lock_bones: bool = True, edited: list[str] | None = None) -> dict:
    """Persist a 2D or 3D edit and keep the other representation synchronized."""
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    if index < 0 or index >= len(poses["frames"]):
        raise ValueError("frame index out of range")
    pf = poses["frames"][index]
    meta = pf.get("pose3d")
    first_u = float(poses["frames"][0]["keypoints"]["pelvis"][0])
    # Hips the user already positioned by hand must not snap back when the
    # opposite hip or another keypoint is edited in a later request.
    prev_manual = set(pose3d.expand_edit_keys(poses.get("manual_edits", {}).get(str(index), ())))
    edited3 = set(pose3d.expand_edit_keys(edited or []))
    prev_J3 = pf.get("keypoints3d")
    preserve_hips = [k for k in ("hip_l", "hip_r")
                     if k in prev_manual and k not in edited3 and prev_J3 and k in prev_J3]
    hip_edited = [k for k in ("hip_l", "hip_r") if k in edited3]
    hip_limited = False

    if mode == "3d":
        if not keypoints3d:
            raise ValueError("3D 模式缺少 keypoints3d")
        desired = dict(keypoints3d)
        pin_hips = list(preserve_hips)
        if hip_edited and prev_J3:
            desired = pose3d.constrain_hip_drag(prev_J3, desired, hip_edited, preserve=preserve_hips)
            hip_limited = any(
                float(np.linalg.norm(np.asarray(desired[k]) - np.asarray(keypoints3d[k]))) > 1e-4
                for k in ("hip_l", "hip_r", "pelvis"))
            other = "hip_r" if hip_edited[0] == "hip_l" else "hip_l"
            if other not in pin_hips:
                pin_hips.append(other)  # keep the coupled opposite hip exact
        J3 = (pose3d.enforce_bone_lengths(desired, edited, preserve=pin_hips)
              if lock_bones else desired)
        if not meta:
            meta = {"scale": 3.7, "u0": first_u, "ground_v": 0.7, "facing": facing}
        meta = dict(meta)
        meta["facing"] = facing
        J2 = pose3d.project_3d_to_2d(J3, meta)
        pf["keypoints3d"] = J3
        pf["pose3d"] = meta
        pf["keypoints"] = J2
        keypoints = J2
    else:
        if not keypoints:
            raise ValueError("2D 模式缺少 keypoints")
        missing = [k for k in KEYPOINTS if k not in keypoints]
        if missing:
            raise ValueError(f"missing keypoints: {missing}")
        pf["keypoints"] = keypoints
        preserve_pos = {k: prev_J3[k] for k in preserve_hips}
        solved = solve_3d_for_frame(keypoints, facing, meta, first_u, preserve=preserve_pos)
        J3 = solved["joints"]
        if hip_edited and prev_J3:
            desired = pose3d.constrain_hip_drag(prev_J3, J3, hip_edited, preserve=preserve_hips)
            hip_limited = any(
                float(np.linalg.norm(np.asarray(desired[k]) - np.asarray(J3[k]))) > 1e-4
                for k in ("hip_l", "hip_r", "pelvis"))
            pin_hips = list(preserve_hips)
            other = "hip_r" if hip_edited[0] == "hip_l" else "hip_l"
            if other not in pin_hips:
                pin_hips.append(other)
            # Keep exact bone lengths with the body-limited hips pinned, then
            # re-project so the 2D/3D representations stay in sync.
            J3 = pose3d.enforce_bone_lengths(desired, edited=sorted(edited3),
                                             preserve=pin_hips)
            meta = dict(solved)
            keypoints = pose3d.project_3d_to_2d(J3, meta)
            pf["keypoints"] = keypoints
        pf["pose3d"] = solved
        pf["keypoints3d"] = J3
        meta = solved
        if "head" not in edited3:
            j2 = pose3d.project_3d_to_2d(J3, solved)
            if "head" in j2:
                kp_synced = dict(pf.get("keypoints") or keypoints)
                kp_synced["head"] = j2["head"]
                pf["keypoints"] = kp_synced
                keypoints = kp_synced

    pf["facing"] = facing
    pf["detected"] = True
    if edited:
        # Remember which points the user deliberately dragged/typed so the
        # post-edit polish can freeze them exactly (2D and 3D namespaces).
        manual = poses.setdefault("manual_edits", {})
        keys = set(manual.get(str(index), [])) | pose3d.expand_edit_keys(edited)
        manual[str(index)] = sorted(keys)
    poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")

    with Image.open(work / f"frame_{index:02d}_grid.png") as im:
        draw_pose(im, keypoints, facing).save(work / f"preview_{index:02d}.png")
    return {"warnings": sanity_check(keypoints),
            "overlay_url": f"/work/{work.name}/preview_{index:02d}.png",
            "keypoints": keypoints, "keypoints3d": J3, "pose3d": meta,
            "bone_error": pose3d.max_bone_error(J3), "hip_limited": hip_limited}


def restore_pose(work: Path, index: int, keypoints: dict,
                 keypoints3d: dict | None = None, pose3d_meta: dict | None = None,
                 facing: str | None = None, manual_keys: list[str] | None = None) -> dict:
    """Exact snapshot restore for a manual-edit undo (2D and 3D together).

    Unlike save_pose_and_overlay, this does not re-solve or re-project, so the
    frame returns byte-for-byte to the state captured before the drag.
    """
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    if index < 0 or index >= len(poses["frames"]):
        raise ValueError("frame index out of range")
    pf = poses["frames"][index]
    pf["keypoints"] = keypoints
    if keypoints3d is not None:
        pf["keypoints3d"] = keypoints3d
    if pose3d_meta is not None:
        pf["pose3d"] = pose3d_meta
    if facing is not None:
        pf["facing"] = facing
    pf["detected"] = True
    manual = poses.setdefault("manual_edits", {})
    if manual_keys:
        manual[str(index)] = sorted(set(manual_keys))
    else:
        manual.pop(str(index), None)
    poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")

    grid = work / f"frame_{index:02d}_grid.png"
    if grid.exists():
        with Image.open(grid) as im:
            draw_pose(im, keypoints, pf.get("facing", "right")).save(work / f"preview_{index:02d}.png")
    J3 = pf.get("keypoints3d")
    return {"warnings": sanity_check(keypoints),
            "overlay_url": f"/work/{work.name}/preview_{index:02d}.png",
            "keypoints": keypoints, "keypoints3d": J3, "pose3d": pf.get("pose3d"),
            "bone_error": pose3d.max_bone_error(J3) if J3 else 0.0}


def _redraw_previews(work: Path, frames: list[dict], indices=None) -> None:
    for i in (range(len(frames)) if indices is None else indices):
        grid = work / f"frame_{i:02d}_grid.png"
        if grid.exists():
            with Image.open(grid) as im:
                draw_pose(im, frames[i]["keypoints"],
                          frames[i].get("facing", "right")).save(work / f"preview_{i:02d}.png")


def polish_poses(work: Path, scope: str = "all", strength: str = "conservative",
                 index: int = 0, freeze_all_2d: bool = False) -> dict:
    """Post-manual-edit polish with automatic backup and one-click undo."""
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    src = poses["frames"]
    if not src:
        raise ValueError("没有可微调的帧")
    if scope not in ("all", "frame"):
        raise ValueError(f"未知微调范围: {scope}")
    if strength not in ("conservative", "standard"):
        raise ValueError(f"未知微调强度: {strength}")
    if scope == "frame" and not (0 <= index < len(src)):
        raise ValueError("frame index out of range")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = work / f"poses_polish_backup_{stamp}.json"
    n = 1
    while backup.exists():
        backup = work / f"poses_polish_backup_{stamp}_{n}.json"
        n += 1
    shutil.copy2(poses_path, backup)

    solved_frames, report = pose3d.polish_sequence(
        [{"keypoints": f["keypoints"], "keypoints3d": f["keypoints3d"],
          "pose3d": f.get("pose3d"), "facing": f.get("facing", "right")}
         for f in src],
        manual_edits=poses.get("manual_edits", {}),
        strength=strength, scope=scope, index=index,
        freeze_all_2d=freeze_all_2d)

    for pf, sf in zip(src, solved_frames):
        pf["keypoints"] = sf["keypoints"]
        pf["keypoints3d"] = sf["keypoints3d"]
        pf["pose3d"] = sf["pose3d"]
        pf["warnings"] = sanity_check(sf["keypoints"])

    notes = []
    report["freeze_all_2d"] = freeze_all_2d
    report["manual_frames"] = sorted(int(k) for k in poses.get("manual_edits", {}))
    if not poses.get("manual_edits") and not freeze_all_2d:
        notes.append("尚无手工编辑记录；若有升级前已调好的点，请勾选「冻结全部 2D 点」或点「回退微调」")
    if report["bone_error_after"] > 0.001 and poses.get("manual_edits"):
        notes.append("残余骨长误差由手工锁定的关节造成，已优先保留手工意图")
    if report["jump_fixes"]:
        notes.append("已修正未手工编辑关节的孤立跳变")
    report["notes"] = notes

    poses["last_polish"] = {
        "backup": backup.name,
        "at": stamp,
        "scope": scope,
        "strength": strength,
        "report": report,
    }
    poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
    _redraw_previews(work, src, report["changed_frames"])
    return {"report": report, "backup": backup.name, "last_polish": poses["last_polish"]}


def _next_polish_backup(work: Path, poses_path: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = work / f"poses_polish_backup_{stamp}.json"
    n = 1
    while backup.exists():
        backup = work / f"poses_polish_backup_{stamp}_{n}.json"
        n += 1
    shutil.copy2(poses_path, backup)
    return backup, stamp


def anatomy_polish(work: Path, scope: str = "all", strength: str = "standard",
                   index: int = 0, freeze_all_2d: bool = False,
                   allow_manual: bool = False, categories: Any = None,
                   max_manual_shift: float = 0.02) -> dict:
    """Human-body consistency polish (shoulder/head/leg proportions, X/O legs,
    arm swing) with the same backup / chained-undo contract as polish_poses."""
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    src = poses["frames"]
    if not src:
        raise ValueError("没有可微调的帧")
    if scope not in ("all", "frame"):
        raise ValueError(f"未知微调范围: {scope}")
    if strength not in ("conservative", "standard"):
        raise ValueError(f"未知微调强度: {strength}")
    if scope == "frame" and not (0 <= index < len(src)):
        raise ValueError("frame index out of range")

    backup, stamp = _next_polish_backup(work, poses_path)
    solved_frames, report = pose3d.anatomy_polish_sequence(
        [{"keypoints": f["keypoints"], "keypoints3d": f["keypoints3d"],
          "pose3d": f.get("pose3d"), "facing": f.get("facing", "right")}
         for f in src],
        manual_edits=poses.get("manual_edits", {}),
        strength=strength, scope=scope, index=index,
        freeze_all_2d=freeze_all_2d, allow_manual=allow_manual,
        categories=categories, max_manual_shift=max_manual_shift)

    for pf, sf in zip(src, solved_frames):
        pf["keypoints"] = sf["keypoints"]
        pf["keypoints3d"] = sf["keypoints3d"]
        pf["pose3d"] = sf["pose3d"]
        pf["warnings"] = sanity_check(sf["keypoints"])

    notes = []
    if freeze_all_2d and not allow_manual:
        notes.append("已冻结全部 2D 点：仅修正深度 Y 与派生关节，2D 上的甩臂幅度不会改变")
    if allow_manual:
        notes.append(f"人体约束优先：手工点允许限幅修正（3D ≤{max_manual_shift}m / 2D ≤0.012），可一键回退")
    if not poses.get("manual_edits") and not freeze_all_2d:
        notes.append("尚无手工编辑记录；升级前已调好的点请勾选「冻结全部 2D 点」")
    if report["after"]["knee_lateral_max"]["max"] > 0.02:
        notes.append("仍有较大 X/O 腿侧偏，可改用「标准」强度或全段范围")
    report["notes"] = notes

    poses["last_polish"] = {
        "backup": backup.name, "at": stamp, "mode": "anatomy",
        "scope": scope, "strength": strength, "report": report,
    }
    poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
    _redraw_previews(work, src, report["changed_frames"])
    return {"report": report, "backup": backup.name, "last_polish": poses["last_polish"]}


def swap_name_lr(name: str) -> str:
    """Swap the _l/_r suffix of a 2D keypoint or 3D joint (centerline unchanged)."""
    if name.endswith("_l"):
        return name[:-2] + "_r"
    if name.endswith("_r"):
        return name[:-2] + "_l"
    return name


def mirror_3d_joints(joints: dict[str, Any]) -> dict[str, Any]:
    """Reflect a pose across the sagittal plane (Y -> -Y) and swap L/R names.

    Reflection is an isometry, so all fixed bone lengths are preserved exactly.
    """
    return {swap_name_lr(k): [float(v[0]), -float(v[1]), float(v[2])]
            for k, v in joints.items()}


def mirror_half_cycle(work: Path, start_frame: int | None = None) -> dict:
    """Generate the second half of a half-cycle symmetric motion from the first half.

    Works for any left/right alternating cycle (running, walking, climbing, ...).
    For 10 frames (start_frame=5), frames 0..4 generate 5..9: 2D keypoints swap
    their left/right identity without flipping the image (the subject keeps facing
    the same way), while 3D joints reflect across the sagittal plane (Y -> -Y)
    and swap L/R names.  With an odd frame count the exact center frame is kept.
    Uses the shared polish backup so 「回退微调」 restores the previous state.
    """
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    frames = poses["frames"]
    n = len(frames)
    if n < 2:
        raise ValueError("至少需要 2 帧才能做半周期对称")
    dst_start = n - n // 2 if start_frame is None else int(start_frame)
    if not (1 <= dst_start <= n - 1):
        raise ValueError(f"后半段起始帧需在 1..{n - 1} 之间")
    src_count = n - dst_start

    backup, stamp = _next_polish_backup(work, poses_path)
    first_u = float(frames[0]["keypoints"]["pelvis"][0])
    changed = []
    manual = poses.setdefault("manual_edits", {})
    max_bone_error = 0.0
    for i in range(src_count):
        src, dst = frames[i], frames[dst_start + i]
        kp = swap_lr_2d(src["keypoints"])
        src_j3 = src.get("keypoints3d")
        if src_j3:
            J3 = mirror_3d_joints(src_j3)
            meta = dict(src.get("pose3d") or {})
            if meta:
                meta["u0"] = round(float(kp["pelvis"][0]), 5)
                meta["facing"] = src.get("facing", meta.get("facing", "right"))
        else:
            facing = src.get("facing", "right")
            solved = solve_3d_for_frame(kp, facing, src.get("pose3d"), first_u)
            J3, meta = solved["joints"], solved
        max_bone_error = max(max_bone_error, pose3d.max_bone_error(J3))
        dst["keypoints"] = kp
        dst["keypoints3d"] = J3
        dst["pose3d"] = meta
        dst["facing"] = src.get("facing", dst.get("facing", "right"))
        dst["detected"] = True
        dst["warnings"] = sanity_check(kp)
        # Freeze generated points so later programmatic polish preserves symmetry.
        manual[str(dst_start + i)] = sorted(set(KEYPOINTS) | set(J3))
        changed.append(dst_start + i)

    poses["last_polish"] = {
        "backup": backup.name,
        "at": stamp,
        "mode": "mirror_half",
        "start_frame": dst_start,
        "source_frames": [0, src_count - 1],
        "target_frames": [dst_start, n - 1],
    }
    poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
    _redraw_previews(work, frames, changed)
    return {
        "backup": backup.name,
        "frames": n,
        "start_frame": dst_start,
        "source_frames": list(range(src_count)),
        "target_frames": changed,
        "center_frame": dst_start - 1 if src_count < dst_start else None,
        "bone_error": round(max_bone_error, 6),
        "last_polish": poses["last_polish"],
    }


def smooth_poses(work: Path, strength: str = "standard") -> dict:
    """Temporally smooth noisy 3D annotations with the shared polish undo chain."""
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    src = poses["frames"]
    if len(src) < 3:
        raise ValueError("时序平滑至少需要 3 帧")
    backup, stamp = _next_polish_backup(work, poses_path)
    solved, report = pose3d.smooth_sequence(
        [{"keypoints": f["keypoints"], "keypoints3d": f["keypoints3d"],
          "pose3d": f.get("pose3d"), "facing": f.get("facing", "right")}
         for f in src], strength=strength)
    for pf, sf in zip(src, solved):
        pf["keypoints"] = sf["keypoints"]
        pf["keypoints3d"] = sf["keypoints3d"]
        pf["pose3d"] = sf["pose3d"]
        pf["warnings"] = sanity_check(sf["keypoints"])
    poses["last_polish"] = {
        "backup": backup.name, "at": stamp, "mode": "smooth",
        "strength": strength, "report": report,
    }
    poses_path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
    _redraw_previews(work, src)
    return {"report": report, "backup": backup.name, "last_polish": poses["last_polish"]}


def undo_polish(work: Path) -> dict:
    """Restore the exact poses.json from the last polish backup."""
    poses_path = work / "poses.json"
    poses = json.loads(poses_path.read_text(encoding="utf-8"))
    last = poses.get("last_polish")
    if not last or not last.get("backup"):
        raise ValueError("没有可回退的微调记录")
    backup = work / last["backup"]
    if not backup.is_file():
        raise FileNotFoundError(f"微调备份不存在: {backup.name}")
    restored = json.loads(backup.read_text(encoding="utf-8"))
    poses_path.write_text(json.dumps(restored, ensure_ascii=False, indent=2), encoding="utf-8")
    _redraw_previews(work, restored["frames"])
    prev = restored.get("last_polish")
    return {"restored_from": backup.name,
            "remaining_undo": bool(prev and prev.get("backup")),
            "last_polish": prev}


def create_character_blend(folder: Path, height: float,
                           source_blend: Path = LEGACY_SOURCE_BLEND) -> tuple[Path, float, str]:
    """Adapt the original inside_boy.blend meshes onto the simplified 19-bone rig at `height`."""
    if not (0.6 <= height <= 2.5):
        raise ValueError("人物身高需在 0.6..2.5 m 之间")
    if not source_blend.is_file():
        raise FileNotFoundError(f"骨架源 blend 不存在: {source_blend}")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"inside_boy_{height:g}m.blend"
    if out.exists():
        backup = out.with_name(out.stem + "_before_regen.blend")
        shutil.copy2(out, backup)
    cmd = [
        str(BLENDER_EXE), "--background", str(source_blend),
        "--python", str(CREATE_CHARACTER_SCRIPT),
        "--", "--height", f"{height:.6f}", "--out", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
    text = proc.stdout + "\n" + proc.stderr
    # Blender returns 0 even when a --python script raises, so check the marker too.
    if proc.returncode != 0 or "Character blend saved" not in proc.stdout or "Traceback" in text:
        raise RuntimeError("生成人物模型失败:\n" + "\n".join(text.splitlines()[-25:]))
    m = re.search(r"^SCALE=([0-9.]+)\s*$", proc.stdout, re.M)
    if not m:
        raise RuntimeError("生成人物模型时未返回骨架缩放比例")
    return out, float(m.group(1)), "\n".join(text.splitlines()[-20:])


def validate_poses_for_bake(work: Path) -> None:
    pose_data = json.loads((work / "poses.json").read_text(encoding="utf-8"))
    validate_poses_data(pose_data)
    for i, pf in enumerate(pose_data["frames"]):
        if pf.get("keypoints3d"):
            continue
        kp = pf["keypoints"]
        h = abs(kp["head_top"][1] - (kp["ankle_l"][1] + kp["ankle_r"][1]) * 0.5)
        if h < 0.02:
            raise ValueError(f"第 {i} 帧关键点无效（头-踝高度 {h:.3f}），请先拖拽修正或复制相邻帧")


def build_bake_cmd(poses_path: Path, out_blend: Path, fps: float, action_name: str,
                   in_place: bool, hand_pose: str, scale: float, source_blend: Path) -> list[str]:
    cmd = [
        str(BLENDER_EXE), "--background", str(source_blend),
        "--python", str(TOOLS_DIR / "bake_poses_to_blender.py"),
        "--",
        "--poses", str(poses_path),
        "--out", str(out_blend),
        "--fps", str(fps),
        "--action-name", action_name,
        "--root-motion" if not in_place else "--in-place",
        "--hand-pose", hand_pose,
        # Torso lean in the source is real animation (RTMPose ~27-35 deg forward
        # lean); the old physiological clamp pinned Pelvis/Spine/Chest to a
        # constant 18/20/28 deg, freezing the upper body in the GLB preview.
        "--no-torso-limit",
        # Limb direction limits are also wrong here: the 3D joints already
        # come from a fixed-bone-length solve, and clamping deflections from
        # rest (or knee/elbow hinge angles) distorted limbs and flattened the
        # leg swing.  Directions are now taken straight from the target joints.
        "--no-limb-limit",
        # 3D crouch/bounce moves the pelvis up to ~0.24 m below rest height;
        # the old 0.15 m clamp distorted Pelvis pitch and killed vertical bounce.
        "--root-shift-max", "0.40",
    ]
    if abs(scale - 1.0) > 1e-6:
        cmd += ["--scale", f"{scale:.8f}"]
    return cmd


def run_bake(work: Path, action_name: str, in_place: bool, fps: float,
             blend_path: Path, hand_pose: str = "none", scale: float = 1.0) -> dict:
    if not blend_path.exists():
        raise FileNotFoundError(f"blend 不存在: {blend_path}")
    validate_poses_for_bake(work)

    # One-time backup before touching the user's .blend
    backup = blend_path.with_name(blend_path.stem + "_before_pose_ui.blend")
    if not backup.exists():
        shutil.copy2(blend_path, backup)

    cmd = build_bake_cmd(work / "poses.json", blend_path, fps, action_name,
                         in_place, hand_pose, scale, blend_path)
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
    lines = (proc.stdout + "\n" + proc.stderr).splitlines()
    ok = proc.returncode == 0 and "Action '" in proc.stdout and "Traceback" not in proc.stdout + "\n" + proc.stderr
    return {"ok": ok, "returncode": proc.returncode, "log": "\n".join(lines[-40:]),
            "blend_path": str(blend_path), "backup": str(backup), "action_name": action_name}


GLB_EXPORT_EXPR = """
import bpy, sys
out = sys.argv[sys.argv.index('--') + 1]
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_animations=True,
    export_animation_mode='ACTIVE_ACTIONS', export_force_sampling=True,
    export_frame_range=True, export_yup=True, export_skins=True, export_materials='EXPORT')
print('GLB_EXPORTED', out)
"""


def preview_glb(work: Path, action_name: str, in_place: bool, fps: float,
                blend_path: Path, hand_pose: str = "none", scale: float = 1.0) -> dict:
    """Bake with the exact same pipeline into a temporary .blend, export animated GLB.

    `blend_path` is only read, never modified; the user can preview in the browser
    before committing via /api/bake.
    """
    if not blend_path.exists():
        raise FileNotFoundError(f"blend 不存在: {blend_path}")
    validate_poses_for_bake(work)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = WORK_ROOT / "previews" / f"{work.name}_{stamp}"
    n = 1
    while out_dir.exists():
        out_dir = WORK_ROOT / "previews" / f"{work.name}_{stamp}_{n}"
        n += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    baked = out_dir / "preview.blend"
    glb = out_dir / "preview.glb"

    cmd = build_bake_cmd(work / "poses.json", baked, fps, action_name,
                         in_place, hand_pose, scale, blend_path)
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=180)
    lines = (proc.stdout + "\n" + proc.stderr).splitlines()
    if proc.returncode != 0 or "Action '" not in proc.stdout or "Traceback" in proc.stdout + "\n" + proc.stderr:
        raise RuntimeError("预览烘焙失败:\n" + "\n".join(lines[-25:]))

    exp = subprocess.run([str(BLENDER_EXE), "--background", str(baked),
                          "--python-expr", GLB_EXPORT_EXPR, "--", str(glb)],
                         capture_output=True, text=True, errors="replace", timeout=180)
    if not glb.is_file() or "GLB_EXPORTED" not in exp.stdout:
        raise RuntimeError("GLB 导出失败:\n" + "\n".join((exp.stdout + "\n" + exp.stderr).splitlines()[-25:]))
    # Keep only the 5 most recent preview folders so GLB caches don't pile up.
    previews_root = WORK_ROOT / "previews"
    old = sorted([p for p in previews_root.iterdir() if p.is_dir() and p != out_dir],
                 key=lambda p: p.stat().st_mtime, reverse=True)
    for p in old[4:]:
        shutil.rmtree(p, ignore_errors=True)
    return {"ok": True, "glb_url": "/work/previews/" + urllib.parse.quote(out_dir.name) + "/preview.glb",
            "blend_path": str(blend_path), "action_name": action_name,
            "log": "\n".join(lines[-15:])}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[ui] " + (fmt % args) + "\n")

    def _send(self, code: int, data: bytes, ctype: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(n) if n else b""

    def _json_body(self) -> dict:
        return json.loads(self._body().decode("utf-8"))

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, (UI_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if url.path == "/api/last":
            dirs = sorted([p for p in WORK_ROOT.iterdir() if p.is_dir() and (p / "poses.json").exists()],
                          key=lambda p: p.stat().st_mtime, reverse=True)
            if not dirs:
                self._json({"frames": []})
            else:
                self._json(load_work_result(dirs[0]))
            return
        if url.path == "/api/rig3d":
            self._json(pose3d.rig_info())
            return
        if url.path.startswith("/vendor/"):
            rel = urllib.parse.unquote(url.path[len("/vendor/"):])
            try:
                p = safe_path(UI_DIR / "vendor", rel)
                if not p.is_file():
                    self._json({"error": "not found"}, 404)
                    return
                ctype = "text/javascript; charset=utf-8" if p.suffix == ".js" else "application/octet-stream"
                self._send(200, p.read_bytes(), ctype)
            except Exception as exc:
                self._json({"error": str(exc)}, 400)
            return
        if url.path == "/api/status":
            rtm_ok = bool(pose_rtmpose.available())
            self._json({
                "blend": str(DEFAULT_BLEND),
                "blend_exists": DEFAULT_BLEND.exists(),
                "blender": str(BLENDER_EXE),
                "blender_exists": BLENDER_EXE.exists(),
                "pose_model": pose_estimate.MODEL_PATH.exists(),
                "pose_backend": "RTMPose" if rtm_ok else "MediaPipe",
                "rtmpose_model": str(pose_rtmpose.model_path() or ""),
                "ffmpeg": FFMPEG,
            })
            return
        if url.path.startswith("/work/"):
            rel = urllib.parse.unquote(url.path[len("/work/"):])
            try:
                p = safe_path(WORK_ROOT, rel)
                if not p.is_file():
                    self._json({"error": "not found"}, 404)
                    return
                ctype = ("video/mp4" if p.suffix.lower() == ".mp4" else
                         "image/png" if p.suffix.lower() == ".png" else
                         "model/gltf-binary" if p.suffix.lower() == ".glb" else
                         "application/octet-stream")
                data = p.read_bytes()
                rng = self.headers.get("Range", "")
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng.startswith("bytes=") else None
                if m:
                    start = int(m.group(1)) if m.group(1) else 0
                    end = min(int(m.group(2)) if m.group(2) else len(data) - 1, len(data) - 1)
                    chunk = data[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self._send(200, data, ctype)
            except Exception as exc:
                self._json({"error": str(exc)}, 400)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        try:
            if url.path == "/api/upload":
                name = urllib.parse.unquote(self.headers.get("X-Filename", "video.mp4"))
                name = re.sub(r"[^A-Za-z0-9._\u4e00-\u9fff-]", "_", name)
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                dest = UPLOAD_DIR / f"{int(time.time())}_{name}"
                dest.write_bytes(self._body())
                self._json({"video": str(dest), "name": name, "size": dest.stat().st_size,
                            "fps": round(probe_fps(dest) or 30.0, 3),
                            "video_url": f"/work/uploads/{dest.name}"})
                return

            if url.path == "/api/extract":
                b = self._json_body()
                pose_estimate.set_enhance(bool(b.get("enhance", True)))
                res = run_extract(resolve_video(b["video"]), parse_time_ms(b["start"]),
                                  parse_time_ms(b["end"]), int(b["count"]),
                                  bool(b.get("auto_pose", True)), int(b.get("scale", 4)),
                                  str(b.get("video_url", "")),
                                  bool(b.get("silhouette_fit", True)))
                self._json(res)
                return

            if url.path == "/api/update_pose":
                b = self._json_body()
                res = save_pose_and_overlay(
                    Path(b["work_dir"]), int(b["index"]),
                    b.get("keypoints"), b.get("facing", "right"),
                    keypoints3d=b.get("keypoints3d"),
                    mode=b.get("mode", "2d"),
                    lock_bones=bool(b.get("lock_bones", True)),
                    edited=b.get("edited"))
                self._json(res)
                return

            if url.path == "/api/restore_pose":
                b = self._json_body()
                res = restore_pose(
                    Path(b["work_dir"]), int(b["index"]), b["keypoints"],
                    keypoints3d=b.get("keypoints3d"),
                    pose3d_meta=b.get("pose3d"),
                    facing=b.get("facing"),
                    manual_keys=b.get("manual_keys"))
                self._json(res)
                return

            if url.path == "/api/swap_sides":
                b = self._json_body()
                res = swap_sides(Path(b["work_dir"]), b.get("scope", "frame"),
                                 int(b.get("index", 0)))
                self._json(res)
                return

            if url.path == "/api/mirror_half":
                b = self._json_body()
                start = b.get("start_frame")
                res = mirror_half_cycle(Path(b["work_dir"]),
                                        None if start is None else int(start))
                self._json(res)
                return

            if url.path == "/api/polish":
                b = self._json_body()
                res = polish_poses(Path(b["work_dir"]), b.get("scope", "all"),
                                   b.get("strength", "conservative"), int(b.get("index", 0)),
                                   bool(b.get("freeze_all_2d", False)))
                self._json(res)
                return

            if url.path == "/api/smooth":
                b = self._json_body()
                res = smooth_poses(Path(b["work_dir"]), b.get("strength", "standard"))
                self._json(res)
                return

            if url.path == "/api/polish_undo":
                b = self._json_body()
                res = undo_polish(Path(b["work_dir"]))
                self._json(res)
                return

            if url.path == "/api/anatomy_audit":
                b = self._json_body()
                poses = json.loads((Path(b["work_dir"]) / "poses.json").read_text(encoding="utf-8"))
                self._json(pose3d.anatomy_audit(poses["frames"]))
                return

            if url.path == "/api/anatomy_polish":
                b = self._json_body()
                res = anatomy_polish(
                    Path(b["work_dir"]), b.get("scope", "all"),
                    b.get("strength", "standard"), int(b.get("index", 0)),
                    bool(b.get("freeze_all_2d", False)),
                    bool(b.get("allow_manual", False)),
                    b.get("categories"), float(b.get("max_manual_shift", 0.02)))
                self._json(res)
                return

            if url.path in ("/api/preview_glb", "/api/bake"):
                b = self._json_body()
                raw_path = str(b.get("blend_path") or "").strip()
                target = Path(raw_path) if raw_path else DEFAULT_BLEND
                # A folder path (or a non-existent path without .blend suffix)
                # means: adapt the original meshes to the simplified rig there first.
                is_folder = target.is_dir() or (not target.exists() and target.suffix.lower() != ".blend")
                height = float(b.get("character_height") or DEFAULT_HEIGHT)
                scale = 1.0
                created = None
                create_log = ""
                if is_folder:
                    target, scale, create_log = create_character_blend(target, height)
                    created = str(target)
                fn = preview_glb if url.path == "/api/preview_glb" else run_bake
                res = fn(Path(b["work_dir"]), b.get("action_name", "InsideBoy_VideoMotion"),
                         bool(b.get("in_place", True)), float(b.get("fps", 24)),
                         target, b.get("hand_pose", "none"), scale=scale)
                res["created_blend"] = created
                res["character_height"] = height if is_folder else None
                res["rig_scale"] = scale
                if create_log:
                    res["create_log"] = create_log
                self._json(res)
                return

            self._json({"error": "not found"}, 404)
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 400)


def main():
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    port = int(os.environ.get("POSE_UI_PORT", "8766"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"InsideBoy Pose UI: http://127.0.0.1:{port}")
    print(f"Target blend: {DEFAULT_BLEND}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

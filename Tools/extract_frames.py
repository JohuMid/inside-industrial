"""Extract N evenly-spaced frames from a video segment for InsideBoy pose annotation.

Usage:
    python Tools/extract_frames.py --video <path> --start-ms 12000 --end-ms 12500 \
        --count 8 --out-dir Tools/work/clip01

Outputs:
    frame_00.png ...          original resolution frames
    frame_00_grid.png ...     upscaled frames with normalized 0..1 coordinate grid
    manifest.json             frame timestamps, sizes, and grid metadata
    contact_sheet.png         overview of all extracted frames
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"


def probe_fps(video: Path) -> float | None:
    """Read the video stream's nominal frame rate from ffmpeg banner."""
    try:
        proc = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video.resolve())],
                              capture_output=True, text=True, errors="replace")
        for line in proc.stderr.splitlines():
            if "Video:" in line and " fps" in line:
                fps = line.split(" fps", 1)[0].rsplit(" ", 1)[-1]
                return float(fps)
    except Exception:
        pass
    return None


def probe_duration_ms(video: Path) -> float | None:
    """Use ffprobe if available, otherwise fall back to ffmpeg stderr parsing."""
    try:
        cmd = [FFMPEG, "-hide_banner", "-i", str(video)]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        text = proc.stderr
        for line in text.splitlines():
            if "Duration:" in line:
                part = line.split("Duration:", 1)[1].split(",")[0].strip()
                h, m, s = part.split(":")
                return (int(h) * 3600 + int(m) * 60 + float(s)) * 1000.0
    except Exception:
        pass
    return None


_PTS_CACHE: dict[tuple[str, int, int], list[float]] = {}


def probe_frame_pts(video: Path) -> list[float]:
    """Return sorted unique stream PTS (seconds) of every video frame.

    Stream PTS includes the container start offset (e.g. 0.033333s for a 30fps
    MP4 whose first frame is at PTS 1/30), which matches the HTML5 <video>
    presentation timeline: at currentTime=t the browser displays the frame with
    the largest PTS <= t.  Using those exact PTS avoids ffmpeg's input `-ss`
    keyframe/B-frame drift (2 frames late on H.264 clips with start offset).
    """
    video = video.resolve()
    st = video.stat()
    key = (str(video), st.st_mtime_ns, st.st_size)
    if key in _PTS_CACHE:
        return _PTS_CACHE[key]
    cmd = [FFMPEG, "-hide_banner", "-copyts", "-i", str(video),
           "-vf", "showinfo", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    pts = sorted({round(float(line.split("pts_time:", 1)[1].split()[0]), 6)
                  for line in proc.stderr.splitlines() if "pts_time:" in line})
    if not pts:
        raise RuntimeError(f"cannot probe frame timestamps for {video}: {proc.stderr[-400:]}")
    _PTS_CACHE[key] = pts
    return pts


def _select_exact(video: Path, targets: list[float], out_dir: Path) -> list[Path]:
    """Decode once and select the exact frames whose PTS matches `targets`."""
    pts = probe_frame_pts(video)
    min_gap = min((b - a for a, b in zip(pts, pts[1:])), default=1.0 / 30.0)
    tol = min(0.0005, 0.25 * min_gap)
    expr = "+".join(f"lt(abs(t-{p:.6f}),{tol:.6f})" for p in targets)
    tmp = out_dir / "_exact_%03d.png"
    for old in out_dir.glob("_exact_*.png"):
        old.unlink(missing_ok=True)
    base = [FFMPEG, "-hide_banner", "-loglevel", "error", "-copyts", "-i", str(video),
            "-vf", f"select='{expr}'"]
    for sync in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
        proc = subprocess.run(base + sync + ["-y", str(tmp)],
                              capture_output=True, text=True, errors="replace")
        if proc.returncode == 0:
            break
    else:
        raise RuntimeError(f"ffmpeg exact select failed: {proc.stderr.strip()}")
    return sorted(out_dir.glob("_exact_*.png"))


def extract_exact_frames(video: Path, times_ms: list[float], out_dir: Path,
                         prefix: str = "frame_") -> list[tuple[Path, float]]:
    """Extract frames matching the HTML5 <video> timeline at each time.

    Returns [(out_png, actual_timestamp_ms), ...] in the same order as times_ms.
    The actual timestamp is the selected frame's real PTS, so the UI label and
    the video position agree exactly.
    """
    video = video.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pts = probe_frame_pts(video)
    targets = []
    for t_ms in times_ms:
        t = t_ms / 1000.0
        candidates = [p for p in pts if p <= t + 1e-6]
        targets.append(candidates[-1] if candidates else pts[0])
    selected = _select_exact(video, sorted(set(targets)), out_dir)
    by_pts = {}
    for p, path in zip(sorted(set(targets)), selected):
        by_pts[round(p, 6)] = path
    result = []
    for i, (t_ms, target) in enumerate(zip(times_ms, targets)):
        dst = out_dir / f"{prefix}{i:02d}.png"
        src = by_pts.get(round(target, 6))
        if src is not None:
            if src != dst:
                dst.write_bytes(src.read_bytes())
        else:
            _extract_one_ffmpeg(video, target * 1000.0, dst)
        result.append((dst, round(target * 1000.0, 3)))
    for p in out_dir.glob("_exact_*.png"):
        p.unlink(missing_ok=True)
    return result


def _extract_one_ffmpeg(video: Path, t_ms: float, out_png: Path) -> None:
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error",
        "-ss", f"{t_ms / 1000.0:.4f}",
        "-i", str(video),
        "-frames:v", "1",
        "-y", str(out_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"ffmpeg failed at {t_ms:.1f}ms: {proc.stderr.strip()}")


def extract_one(video: Path, t_ms: float, out_png: Path) -> None:
    """Extract a single frame at `t_ms` using exact browser-matching PTS."""
    pairs = extract_exact_frames(video, [t_ms], out_png.parent, prefix=out_png.stem + "_tmp_")
    pairs[0][0].replace(out_png)


def draw_grid(up: Image.Image, t_ms: float, index: int, step: float = 0.1) -> Image.Image:
    """Draw a normalized coordinate grid directly on the upscaled image (no padding)."""
    out = up.copy().convert("RGBA")
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    w, h = out.size

    n = int(round(1.0 / step))
    for i in range(1, n):
        u = i * step
        x = int(round(u * w))
        y = int(round(u * h))
        major = (i % 5 == 0)
        color = (255, 220, 60, 150) if major else (255, 220, 60, 70)
        width = 2 if major else 1
        d.line([(x, 0), (x, h)], fill=color, width=width)
        d.line([(0, y), (w, y)], fill=color, width=width)
        if major or i % 2 == 0:
            label = f"{u:.1f}"
            d.text((x + 3, 3), label, fill=(255, 230, 80, 230))
            d.text((3, y + 3), label, fill=(255, 230, 80, 230))

    # Border
    d.rectangle([(0, 0), (w - 1, h - 1)], outline=(255, 220, 60, 220), width=2)
    label = f"#{index:02d}  t={t_ms:.1f}ms  (u right, v down)"
    d.rectangle([(0, h - 22), (w, h)], fill=(0, 0, 0, 175))
    d.text((5, h - 18), label, fill=(255, 255, 255, 255))
    return Image.alpha_composite(out, overlay).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--start-ms", required=True, type=float)
    ap.add_argument("--end-ms", required=True, type=float)
    ap.add_argument("--count", required=True, type=int, help="number of frames to extract")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--scale", type=int, default=4, help="upscale factor for grid images")
    ap.add_argument("--grid-step", type=float, default=0.1)
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.exists():
        raise FileNotFoundError(video)
    if args.count < 1:
        raise ValueError("--count must be >= 1")
    if args.end_ms < args.start_ms:
        raise ValueError("--end-ms must be >= --start-ms")

    duration_ms = probe_duration_ms(video)
    if duration_ms is not None and args.end_ms > duration_ms:
        print(f"[warn] end-ms {args.end_ms:.1f} exceeds video duration {duration_ms:.1f}", file=sys.stderr)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    times = (
        [args.start_ms]
        if args.count == 1
        else [args.start_ms + (args.end_ms - args.start_ms) * i / (args.count - 1)
              for i in range(args.count)]
    )

    extracted = extract_exact_frames(video, times, out_dir)
    entries = []
    for i, (raw, actual_ms) in enumerate(extracted):
        t_ms = actual_ms
        with Image.open(raw) as im:
            w, h = im.size
            up = im.resize((w * args.scale, h * args.scale), Image.Resampling.LANCZOS)
        grid = draw_grid(up, t_ms, i, args.grid_step)
        grid_path = out_dir / f"frame_{i:02d}_grid.png"
        grid.save(grid_path)
        entries.append({
            "index": i,
            "timestamp_ms": round(t_ms, 3),
            "raw": str(raw),
            "grid": str(grid_path),
            "size": [w, h],
            "grid_size": list(up.size),
        })
        print(f"[{i:02d}] t={t_ms:8.2f}ms  {w}x{h} -> {grid_path.name}")

    manifest = {
        "video": str(video),
        "start_ms": args.start_ms,
        "end_ms": args.end_ms,
        "count": args.count,
        "scale": args.scale,
        "grid_step": args.grid_step,
        "frames": entries,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Contact sheet (3 columns)
    thumbs = []
    for e in entries:
        with Image.open(e["raw"]) as im:
            tw = 360
            th = int(round(im.height * tw / im.width))
            thumbs.append(im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS))
    cols = min(3, len(thumbs))
    rows = math.ceil(len(thumbs) / cols)
    tw, th = thumbs[0].size
    sheet = Image.new("RGB", (cols * tw, rows * (th + 20)), (20, 20, 20))
    sd = ImageDraw.Draw(sheet)
    for i, th_im in enumerate(thumbs):
        r, c = divmod(i, cols)
        x, y = c * tw, r * (th + 20)
        sheet.paste(th_im, (x, y + 20))
        sd.text((x + 4, y + 3), f"#{i:02d}  {entries[i]['timestamp_ms']:.1f}ms", fill=(255, 230, 80))
    sheet.save(out_dir / "contact_sheet.png")
    print(f"Done: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Render annotated pose overlays for visual verification before baking.

Usage:
    python Tools/preview_poses.py --work-dir Tools/work/clip01 --poses Tools/work/clip01/poses.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_common import KEYPOINTS, SKELETON_EDGES  # noqa: E402

COLORS = {
    "l": (80, 220, 255),
    "r": (255, 130, 90),
    "c": (255, 230, 80),
}


def side_of(name: str) -> str:
    if name.endswith("_l"):
        return "l"
    if name.endswith("_r"):
        return "r"
    return "c"


def draw_pose(img: Image.Image, kp: dict, facing: str = "right") -> Image.Image:
    out = img.copy().convert("RGB")
    d = ImageDraw.Draw(out)
    w, h = out.size
    # faint grid
    for i in range(1, 10):
        u = i / 10
        x, y = int(round(u * w)), int(round(u * h))
        c = (70, 70, 70) if i % 5 == 0 else (45, 45, 45)
        d.line([(x, 0), (x, h)], fill=c, width=1)
        d.line([(0, y), (w, y)], fill=c, width=1)

    pts = {k: (kp[k][0] * w, kp[k][1] * h) for k in KEYPOINTS}
    for a, b in SKELETON_EDGES:
        col = COLORS[side_of(b)] if side_of(a) == "c" else COLORS[side_of(a)]
        d.line([pts[a], pts[b]], fill=col, width=max(2, w // 160))
    for k, (x, y) in pts.items():
        r = max(3, w // 120)
        col = COLORS[side_of(k)]
        d.ellipse([(x - r, y - r), (x + r, y + r)], fill=col, outline=(0, 0, 0), width=1)
        if k in ("head_top", "pelvis", "wrist_l", "wrist_r", "ankle_l", "ankle_r"):
            d.text((x + r + 2, y - r), k, fill=(255, 255, 255))
    return out


def sanity_check(kp: dict) -> list[str]:
    warns = []
    def dist(a: str, b: str) -> float:
        return math.hypot(kp[a][0] - kp[b][0], kp[a][1] - kp[b][1])

    # head_top -> pelvis is 0.4832 of total height; using ankle height breaks
    # whenever the character is airborne with both legs tucked.
    h_body = math.hypot(kp["head_top"][0] - kp["pelvis"][0],
                        kp["head_top"][1] - kp["pelvis"][1]) / 0.4832
    if h_body <= 0.01:
        warns.append("body height too small")
        return warns
    for s in ("l", "r"):
        upper = dist(f"shoulder_{s}", f"elbow_{s}")
        lower = dist(f"elbow_{s}", f"wrist_{s}")
        thigh = dist(f"hip_{s}", f"knee_{s}")
        shin = dist(f"knee_{s}", f"ankle_{s}")
        for label, val, ref in ((f"upperarm_{s}", upper, h_body * 0.13),
                                (f"forearm_{s}", lower, h_body * 0.13),
                                (f"thigh_{s}", thigh, h_body * 0.24),
                                (f"shin_{s}", shin, h_body * 0.24)):
            if not (ref * 0.45 <= val <= ref * 1.8):
                warns.append(f"{label}={val:.3f} vs expected~{ref:.3f}")
    return warns


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--poses", required=True, type=Path)
    args = ap.parse_args()

    work = args.work_dir.resolve()
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    poses = json.loads(args.poses.resolve().read_text(encoding="utf-8"))
    frames = manifest["frames"]
    pose_frames = poses["frames"]
    if len(frames) != len(pose_frames):
        raise ValueError(f"manifest has {len(frames)} frames but poses has {len(pose_frames)}")

    thumbs = []
    for i, (mf, pf) in enumerate(zip(frames, pose_frames)):
        with Image.open(mf["raw"]) as im:
            scale = manifest.get("scale", 4)
            up = im.resize((im.width * scale, im.height * scale), Image.Resampling.LANCZOS)
        overlay = draw_pose(up, pf["keypoints"], pf.get("facing", "right"))
        out_path = work / f"preview_{i:02d}.png"
        overlay.save(out_path)
        warns = sanity_check(pf["keypoints"])
        tag = "  [!] " + ", ".join(warns) if warns else ""
        print(f"#{i:02d} facing={pf.get('facing', 'right')}{tag}")
        tw = 360
        th = int(round(overlay.height * tw / overlay.width))
        thumbs.append(overlay.resize((tw, th), Image.Resampling.LANCZOS))

    cols = min(3, len(thumbs))
    rows = math.ceil(len(thumbs) / cols)
    tw, th = thumbs[0].size
    sheet = Image.new("RGB", (cols * tw, rows * (th + 20)), (18, 18, 18))
    sd = ImageDraw.Draw(sheet)
    for i, th_im in enumerate(thumbs):
        r, c = divmod(i, cols)
        x, y = c * tw, r * (th + 20)
        sheet.paste(th_im, (x, y + 20))
        sd.text((x + 4, y + 3), f"#{i:02d}  {frames[i]['timestamp_ms']:.1f}ms", fill=(255, 230, 80))
    sheet.save(work / "preview_sheet.png")
    print(f"Preview sheet: {work / 'preview_sheet.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

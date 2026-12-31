"""Extract the shared Unity `bones/Logic/Root/...` rest hierarchy from a level.

Unity 5.0.4f1 levels store scene Transform localRotation/localPosition for the
character skeleton. The rotation conventions are shared by all humanoid
characters in INSIDE, so we combine those rest rotations with the boy's
per-clip local position offsets to reconstruct the boy's exact rest skeleton.

Usage:
    python Tools/extract_unity_rest.py --out Tools/work/unity_clips/unity_rest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_unity_clips import Reader, read_object_table  # noqa: E402

DEFAULT_LEVEL = Path(r"D:\Game-Collect\INSIDE.CHS.Green-3DM\INSIDE\INSIDE_Data\level3")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", type=Path, default=DEFAULT_LEVEL)
    ap.add_argument("--out", type=Path, default=Path("Tools/work/unity_clips/unity_rest.json"))
    args = ap.parse_args()

    d, objects = read_object_table(args.level)
    gos = {}
    trs = {}
    go_to_tr = {}
    for pid, bs, sz, tid, cid, sti, stripped in objects:
        if cid == 1:  # GameObject
            r = Reader(d, bs)
            n = r.i32()
            for _ in range(n):
                r.i32(); r.i32(); r.i64()
            r.i32()
            gos[pid] = r.aligned_str()
        elif cid == 4:  # Transform
            r = Reader(d, bs)
            r.i32(); gpid = r.i64()
            rot = r.quat(); pos = r.vec3(); scl = r.vec3()
            n = r.i32()
            children = [(r.i32(), r.i64()) for _ in range(n)]
            r.i32(); fpid = r.i64()
            trs[pid] = {"go": gpid, "rot": rot, "pos": pos, "scl": scl,
                        "children": children, "father": fpid}
            go_to_tr[gpid] = pid

    # Find the longest `Logic` hierarchy that has SpineA + LeftHip.
    candidates = []
    for lpid, lname in gos.items():
        if lname != "Logic":
            continue
        tpid = go_to_tr.get(lpid)
        if tpid is None:
            continue
        nodes = {}
        stack = [tpid]
        while stack:
            cur = stack.pop()
            t = trs[cur]
            nm = gos.get(t["go"], "")
            nodes[nm] = t
            for _, c in t["children"]:
                stack.append(c)
        if "SpineA" in nodes and "LeftHip" in nodes:
            candidates.append((len(nodes), nodes))
    if not candidates:
        raise SystemExit("no skeleton found")
    _, nodes = max(candidates, key=lambda x: x[0])

    out = {}
    for nm, t in nodes.items():
        out[nm] = {"rot": t["rot"], "pos": t["pos"], "scl": t["scl"],
                   "children": [gos.get(trs[c]["go"], "") for _, c in t["children"] if c in trs]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"extracted {len(out)} bones from {args.level.name} -> {args.out}")
    print("bones:", ", ".join(sorted(out)))


if __name__ == "__main__":
    main()

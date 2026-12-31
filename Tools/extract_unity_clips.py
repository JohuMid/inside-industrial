"""Extract Unity 5.0.4f1 legacy AnimationClip keyframes from INSIDE_Data.

Reads SerializedFile format v15 (big-endian header, little-endian metadata,
stripped TypeTree) and decodes m_CompressedRotationCurves / m_RotationCurves /
m_PositionCurves / m_ScaleCurves / m_FloatCurves using the same field layout as
AssetStudio's AnimationClip reader for Unity 5.0.x.

Output: JSON with per-bone keyframes in Unity local space (x, y, z, w),
times in seconds. No files from the game are modified.

Usage:
    python Tools/extract_unity_clips.py --out Tools/work/unity_clips
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path

DEFAULT_DATA_DIR = Path(r"D:\Game-Collect\INSIDE.CHS.Green-3DM\INSIDE\INSIDE_Data")
SAMPLES = ("IdleA", "RunA", "WalkA", "ClimbUpA")
BOY_SIGNATURE = b"bones/Logic/Root/SpineA"


class Reader:
    def __init__(self, data: bytes, pos: int = 0):
        self.b = data
        self.p = pos

    def u8(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def u16(self) -> int:
        v = struct.unpack_from("<H", self.b, self.p)[0]
        self.p += 2
        return v

    def i16(self) -> int:
        v = struct.unpack_from("<h", self.b, self.p)[0]
        self.p += 2
        return v

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.b, self.p)[0]
        self.p += 4
        return v

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.b, self.p)[0]
        self.p += 4
        return v

    def i64(self) -> int:
        v = struct.unpack_from("<q", self.b, self.p)[0]
        self.p += 8
        return v

    def f32(self) -> float:
        v = struct.unpack_from("<f", self.b, self.p)[0]
        self.p += 4
        return v

    def align4(self) -> None:
        self.p = (self.p + 3) & ~3

    def cstr(self) -> str:
        end = self.b.find(b"\0", self.p)
        if end < 0:
            raise ValueError("unterminated cstring")
        s = self.b[self.p:end].decode("utf8", "replace")
        self.p = end + 1
        return s

    def aligned_str(self) -> str:
        n = self.i32()
        if not (0 <= n < 4096):
            raise ValueError(f"bad aligned string length {n} at {self.p - 4}")
        s = self.b[self.p:self.p + n].decode("utf8", "replace")
        self.p += n
        self.align4()
        return s

    def vec3(self) -> list[float]:
        return [self.f32(), self.f32(), self.f32()]

    def quat(self) -> list[float]:
        return [self.f32(), self.f32(), self.f32(), self.f32()]


# ---------------------------------------------------------------------------
# SerializedFile v15 (Unity 5.0.4f1)
# ---------------------------------------------------------------------------

def read_object_table(path: Path):
    d = path.read_bytes()
    meta_size, file_size, version, data_offset = struct.unpack_from(">IIII", d, 0)
    if version != 15 or d[16] != 0:
        raise ValueError(f"unsupported SerializedFile {path.name}: version={version}, endian={d[16]}")
    r = Reader(d, 20)
    unity_version = r.cstr()
    r.u32()  # targetPlatform
    enable_tt = r.u8()
    if enable_tt:
        raise ValueError(f"unexpected TypeTree in {path.name}")
    type_count = r.u32()
    for _ in range(type_count):
        cid = r.i32()
        if cid < 0:
            r.p += 16  # scriptID
        r.p += 16  # oldTypeHash
    obj_count = r.u32()
    objects = []
    for _ in range(obj_count):
        r.align4()
        path_id = r.i64()
        byte_start = r.u32() + data_offset
        byte_size = r.u32()
        type_id = r.i32()
        class_id = r.u16()
        script_type_index = r.i16()
        stripped = r.u8()
        objects.append((path_id, byte_start, byte_size, type_id, class_id, script_type_index, stripped))
    return d, objects


# ---------------------------------------------------------------------------
# Packed vector decoders (AssetStudio compatible)
# ---------------------------------------------------------------------------

def read_bits(data: bytes, index_pos: int, bit_pos: int, bit_size: int) -> tuple[int, int, int]:
    x = 0
    bits = 0
    while bits < bit_size:
        x |= (data[index_pos] >> bit_pos) << bits
        num = min(bit_size - bits, 8 - bit_pos)
        bit_pos += num
        bits += num
        if bit_pos == 8:
            index_pos += 1
            bit_pos = 0
    return x, index_pos, bit_pos


def unpack_packed_int(r: Reader) -> list[int]:
    num_items = r.u32()
    num_data = r.i32()
    data = r.b[r.p:r.p + num_data]
    r.p += num_data
    r.align4()
    bit_size = r.u8()
    r.align4()
    out = []
    ip = bp = 0
    mask = (1 << bit_size) - 1
    for _ in range(num_items):
        x, ip, bp = read_bits(data, ip, bp, bit_size)
        out.append(x & mask)
    return out


def unpack_packed_quat(r: Reader) -> list[list[float]]:
    num_items = r.u32()
    num_data = r.i32()
    data = r.b[r.p:r.p + num_data]
    r.p += num_data
    r.align4()
    out = []
    ip = bp = 0
    for _ in range(num_items):
        flags, ip, bp = read_bits(data, ip, bp, 3)
        flags &= 7
        q = [0.0, 0.0, 0.0, 0.0]
        total_sq = 0.0
        for j in range(4):
            if (flags & 3) != j:
                bit_size = 9 if ((flags & 3) + 1) % 4 == j else 10
                x, ip, bp = read_bits(data, ip, bp, bit_size)
                x &= (1 << bit_size) - 1
                val = x / (0.5 * ((1 << bit_size) - 1)) - 1.0
                q[j] = val
                total_sq += val * val
        last = flags & 3
        q[last] = (max(0.0, 1.0 - total_sq)) ** 0.5
        if flags & 4:
            q[last] = -q[last]
        out.append(q)
    return out


def unpack_packed_float(r: Reader) -> tuple[float, float, int, list[float]]:
    num_items = r.u32()
    v_range = r.f32()
    v_start = r.f32()
    num_data = r.i32()
    data = r.b[r.p:r.p + num_data]
    r.p += num_data
    r.align4()
    bit_size = r.u8()
    r.align4()
    scale = 1.0 / v_range if v_range != 0 else 0.0
    denom = scale * ((1 << bit_size) - 1)
    out = []
    ip = bp = 0
    for _ in range(num_items):
        x, ip, bp = read_bits(data, ip, bp, bit_size)
        x &= (1 << bit_size) - 1
        out.append(x / denom + v_start if denom else v_start)
    return v_range, v_start, bit_size, out


# ---------------------------------------------------------------------------
# AnimationCurve<T> (Unity 5.0.x)
# ---------------------------------------------------------------------------

def read_curve(r: Reader, component_count: int):
    n = r.i32()
    keys = []
    stride = (1 + 3 * component_count) * 4
    for _ in range(n):
        vals = struct.unpack_from("<" + "f" * (1 + 3 * component_count), r.b, r.p)
        r.p += stride
        keys.append({
            "t": vals[0],
            "v": list(vals[1:1 + component_count]),
            "in": list(vals[1 + component_count:1 + 2 * component_count]),
            "out": list(vals[1 + 2 * component_count:1 + 3 * component_count]),
        })
    pre = r.i32()
    post = r.i32()
    return keys, pre, post


def parse_animation_clip(d: bytes, bs: int, size: int) -> dict:
    r = Reader(d, bs)
    r.align4()
    name = r.aligned_str()
    legacy = bool(r.u8())
    compressed = bool(r.u8())
    high_quality = bool(r.u8())
    r.align4()

    result = {
        "name": name,
        "legacy": legacy,
        "compressed": compressed,
        "highQualityCurve": high_quality,
        "rotations": {},
        "compressedRotations": {},
        "positions": {},
        "scales": {},
        "floats": {},
        "end": None,
    }

    n_rot = r.i32()
    for _ in range(n_rot):
        keys, pre, post = read_curve(r, 4)
        path = r.aligned_str()
        result["rotations"][path] = {"pre": pre, "post": post, "keys": keys}

    n_comp = r.i32()
    for _ in range(n_comp):
        path = r.aligned_str()
        times = unpack_packed_int(r)
        quats = unpack_packed_quat(r)
        slopes = unpack_packed_float(r)
        pre = r.i32()
        post = r.i32()
        t = 0
        keys = []
        for i, dt in enumerate(times):
            t += dt
            keys.append({"t": t * 0.01, "v": quats[i]})
        result["compressedRotations"][path] = {
            "pre": pre, "post": post,
            "slopes": {"range": slopes[0], "start": slopes[1], "bitSize": slopes[2]},
            "keys": keys,
        }

    n_pos = r.i32()
    for _ in range(n_pos):
        keys, pre, post = read_curve(r, 3)
        path = r.aligned_str()
        result["positions"][path] = {"pre": pre, "post": post, "keys": keys}

    n_scale = r.i32()
    for _ in range(n_scale):
        keys, pre, post = read_curve(r, 3)
        path = r.aligned_str()
        result["scales"][path] = {"pre": pre, "post": post, "keys": keys}

    n_float = r.i32()
    for _ in range(n_float):
        keys, pre, post = read_curve(r, 1)
        attribute = r.aligned_str()
        path = r.aligned_str()
        class_id = r.i32()
        r.p += 8  # PPtr<MonoScript> (fileID int32 + pathID int32 for v15)
        result["floats"][f"{path}:{attribute}"] = {
            "classID": class_id, "pre": pre, "post": post, "keys": keys,
        }

    n_ptr = r.i32()
    if n_ptr:
        raise ValueError(f"unexpected {n_ptr} PPtrCurves in {name}")

    result["sampleRate"] = r.f32()
    result["wrapMode"] = r.i32()
    result["bounds"] = {"center": r.vec3(), "extent": r.vec3()}
    result["end"] = r.p - bs
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path("Tools/work/unity_clips"))
    ap.add_argument("--names", nargs="+", default=list(SAMPLES))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    wanted = set(args.names)
    found = {}

    for path in sorted(args.data_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            d, objects = read_object_table(path)
        except ValueError:
            continue
        for obj in objects:
            pid, bs, sz, tid, cid, sti, stripped = obj
            if cid != 74:
                continue
            n = struct.unpack_from("<i", d, bs)[0]
            if not (0 < n < 200):
                continue
            name = d[bs + 4:bs + 4 + n].decode("utf8", "replace")
            if name not in wanted:
                continue
            blob = d[bs:bs + sz]
            if BOY_SIGNATURE not in blob:
                continue
            clip = parse_animation_clip(d, bs, sz)
            key = (name, path.name)
            found[key] = clip
            out_path = args.out / f"{name}__{path.stem}__{pid}.json"
            out_path.write_text(json.dumps(clip, ensure_ascii=False, indent=1), encoding="utf8")
            rot = clip["compressedRotations"]
            duration = max((k["t"] for c in rot.values() for k in c["keys"]), default=0.0)
            print(f"{name:10s} {path.name:24s} sampleRate={clip['sampleRate']:5.1f} "
                  f"bones={len(rot):2d} duration={duration:.2f}s end={clip['end']}/{sz} -> {out_path.name}")

    if not found:
        raise SystemExit("no matching clips found")
    print(f"extracted {len(found)} clips")


if __name__ == "__main__":
    main()

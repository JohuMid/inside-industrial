"""Build a fresh, animation-ready INSIDE-style character from scratch.

Visual reference: front/side turnaround of the INSIDE protagonist
(Assets/Characters/InsideBoy/inside_boy.blend used only as a conceptual anchor).
Nothing from the old model is reused: geometry, topology, weights, materials,
armature and secondary cloth bones are all generated here.

Key design goals:
  * Faceless, de-individualised, clean low-detail silhouette matching the
    reference turnaround (large rounded head, jagged fringe, small ears, narrow
    shoulders, loose long-sleeve shirt with puffed/gathered cuffs, wide straight
    cropped trousers, simple dark low-top shoes)
  * Matte low-saturation palette sampled from the reference, no textures / UV / PBR
  * Animation-safe: body and clothing share one analytical smooth weight field;
    sleeve/pant rings share exact body ring spacing with uniform clearance so
    subdivision and deformation stay in lockstep (no twisting / poke-through)
  * 19 primary bones named & hierarchical-compatible with Tools/pose_common.py,
    plus 8 Cloth_Secondary bones (hem / cuffs) for inertia follow-through
  * Character faces Blender +X, up +Z, left +Y, soles on Z=0, height ~1.65m

Run:
    blender --background --python Tools/build_inside_boy_v2.py
"""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Assets" / "Characters" / "InsideBoy" / "inside_boy_v2.blend"


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def smoothstep(a, b, x):
    if abs(b - a) < 1e-8:
        return 0.0 if x < a else 1.0
    t = clamp((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def spow(v, e):
    return math.copysign(abs(v) ** e, v)


def lerp(a, b, t):
    return a + (b - a) * t


def interp_profile(profile, z):
    if z <= profile[0][0]:
        return profile[0][1:]
    if z >= profile[-1][0]:
        return profile[-1][1:]
    for i in range(len(profile) - 1):
        z0, z1 = profile[i][0], profile[i + 1][0]
        if z <= z1:
            t = smoothstep(z0, z1, z)
            return tuple(lerp(a, b, t) for a, b in zip(profile[i][1:], profile[i + 1][1:]))
    return profile[-1][1:]


# ---------------------------------------------------------------------------
# Mesh building
# ---------------------------------------------------------------------------

class MeshBuilder:
    def __init__(self):
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, ...]] = []
        self.regions: list[str] = []

    def ring_z(self, z, cx, rx_f, rx_b, ry, cy=0.0, n=28, exp_x=0.92, exp_y=0.96,
               wobble=0.0, wobble_phase=0.0, z_mod=None):
        pts = []
        for i in range(n):
            th = 2.0 * math.pi * i / n
            c, s = math.cos(th), math.sin(th)
            rx = rx_f if c >= 0 else rx_b
            w = 1.0 + wobble * math.sin(3.0 * th + wobble_phase) if wobble else 1.0
            x = cx + rx * spow(c, exp_x) * w
            y = cy + ry * spow(s, exp_y) * w
            pts.append((x, y, z + (z_mod(th) if z_mod else 0.0)))
        return pts

    def ring_y(self, cy, cx, cz, rx, rz, side=1, n=20, exp_x=0.95, exp_z=0.95):
        """Ring in XZ plane for arms. u=+X, v=-side*Z so u x v points along loft."""
        pts = []
        for i in range(n):
            th = 2.0 * math.pi * i / n
            c, s = math.cos(th), math.sin(th)
            x = cx + rx * spow(c, exp_x)
            z = cz - side * rz * spow(s, exp_z)
            pts.append((x, cy, z))
        return pts

    def ring_x(self, cx, cy, cz, ry, rz, n=20, flat_bottom=True):
        """Ring in YZ plane for shoes. u=+Y, v=+Z, u x v = +X."""
        pts = []
        for i in range(n):
            th = 2.0 * math.pi * i / n
            c, s = math.cos(th), math.sin(th)
            y = cy + ry * spow(c, 0.85)
            if flat_bottom and s < 0:
                z = cz - rz * (abs(s) ** 0.50)
            else:
                z = cz + rz * spow(s, 0.90)
            pts.append((cx, y, z))
        return pts

    def add_loft(self, rings, region, cap_start=True, cap_end=True, flip=False):
        if not rings:
            return
        n = len(rings[0])
        base = len(self.verts)
        for ring in rings:
            assert len(ring) == n
            self.verts.extend(ring)
            self.regions.extend([region] * n)
        for r in range(len(rings) - 1):
            for i in range(n):
                j = (i + 1) % n
                a, b = base + r * n + i, base + r * n + j
                c, d = base + (r + 1) * n + j, base + (r + 1) * n + i
                self.faces.append((a, d, c, b) if flip else (a, b, c, d))
        for is_start, ring in ((True, rings[0]), (False, rings[-1])):
            if not (cap_start if is_start else cap_end):
                continue
            center = tuple(sum(p[k] for p in ring) / n for k in range(3))
            ci = len(self.verts)
            self.verts.append(center)
            self.regions.append(region)
            off = base if is_start else base + (len(rings) - 1) * n
            for i in range(n):
                j = (i + 1) % n
                a, b = off + i, off + j
                self.faces.append((ci, b, a) if (flip ^ is_start) else (ci, a, b))

    def to_mesh(self, name):
        mesh = bpy.data.meshes.new(name + "_Mesh")
        mesh.from_pydata(self.verts, [], self.faces)
        mesh.update()
        for p in mesh.polygons:
            p.use_smooth = True
        return mesh


# ---------------------------------------------------------------------------
# Analytical smooth skinning (shared by body & clothing)
# ---------------------------------------------------------------------------

def chain_weights(coord, centers):
    """Smooth 2-bone blend between consecutive (name, coord) centers (ascending)."""
    if coord <= centers[0][1]:
        return {centers[0][0]: 1.0}
    for i in range(len(centers) - 1):
        c0, c1 = centers[i][1], centers[i + 1][1]
        if coord <= c1:
            t = smoothstep(c0, c1, coord)
            return {centers[i][0]: 1.0 - t, centers[i + 1][0]: t}
    return {centers[-1][0]: 1.0}


TORSO_CHAIN = [
    ("Pelvis", 0.88), ("Spine", 1.05), ("Chest", 1.21), ("Neck", 1.29), ("Head", 1.44),
]
ARM_CHAIN = [
    ("Chest", 0.02), ("Clavicle", 0.115), ("UpperArm", 0.245),
    ("Forearm", 0.415), ("Hand", 0.555),
]
LEG_CHAIN = [  # ascending z
    ("Toe", 0.05), ("Shin", 0.27), ("Thigh", 0.64), ("Pelvis", 0.87),
]


def normalize_top(weights, limit=4):
    items = sorted(((k, v) for k, v in weights.items() if v > 1e-4),
                   key=lambda kv: -kv[1])[:limit]
    if not items:
        return {"Pelvis": 1.0}
    total = sum(v for _, v in items)
    return {k: v / total for k, v in items}


def add_scaled(dst, src, factor):
    for k, v in src.items():
        dst[k] = dst.get(k, 0.0) + v * factor


def side_suffix(side):
    return "L" if side > 0 else "R"


def leg_core_weights(x, y, z, suf, fade_center=True):
    """Shared hip/leg field. Only crotch/pelvis shells fade toward Pelvis near y=0."""
    w = chain_weights(z, [(n if n == "Pelvis" else f"{n}.{suf}", c) for n, c in LEG_CHAIN])
    if not fade_center:
        return w
    center_t = smoothstep(0.012, 0.058, abs(y))
    side_sum = sum(v for k, v in w.items() if k.endswith((".L", ".R")))
    w = {k: (v * center_t if k.endswith((".L", ".R")) else 0.0) for k, v in w.items()}
    w["Pelvis"] = w.get("Pelvis", 0.0) + (1.0 - center_t * side_sum)
    return w


def compute_weights(pos, region):
    x, y, z = pos
    side = 1 if y >= 0 else -1
    suf = side_suffix(side)

    if region in ("head", "hair"):
        if region == "hair":
            return {"Head": 1.0}
        t = smoothstep(1.28, 1.36, z)
        return {"Neck": 1.0 - t, "Head": t}

    if region.startswith("arm") or region.startswith("sleeve"):
        u = abs(y)
        w = chain_weights(u, [(n if n in ("Chest",) else f"{n}.{suf}", c)
                              for n, c in ARM_CHAIN])
        if region.startswith("sleeve"):
            cuff = smoothstep(0.455, 0.525, u) * 0.18
            if cuff > 1e-4:
                add_scaled(w, {f"SleeveCuff.{suf}": 1.0}, cuff)
                for k in list(w):
                    if k != f"SleeveCuff.{suf}":
                        w[k] *= (1.0 - cuff)
        return w

    if region.startswith("leg") or region.startswith("pants") or region.startswith("shoe"):
        w = leg_core_weights(x, y, z, suf, fade_center=(region == "pants"))
        if region.startswith("pants"):
            cuff = (1.0 - smoothstep(0.240, 0.320, z)) * 0.06
            if cuff > 1e-4:
                add_scaled(w, {f"PantsCuff.{suf}": 1.0}, cuff)
                for k in list(w):
                    if k != f"PantsCuff.{suf}":
                        w[k] *= (1.0 - cuff)
        return w

    w = chain_weights(z, TORSO_CHAIN)
    # Body hips share the exact pants/leg hip field to avoid poke-through.
    if region == "torso" and z < 0.94:
        t = 1.0 - smoothstep(0.78, 0.94, z)
        leg_w = leg_core_weights(x, y, z, suf)
        for k in list(w):
            w[k] *= (1.0 - t)
        add_scaled(w, leg_w, t)
    # Shoulder: blend toward the exact arm-chain field used by sleeves.
    d_sh = math.sqrt((x - 0.0) ** 2 + (abs(y) - 0.145) ** 2 + (z - 1.245) ** 2)
    arm_t = (1.0 - smoothstep(0.040, 0.125, d_sh)) * smoothstep(0.055, 0.135, abs(y)) * 0.94
    if arm_t > 1e-4:
        arm_w = chain_weights(abs(y), [(n if n in ("Chest",) else f"{n}.{suf}", c)
                                        for n, c in ARM_CHAIN])
        for k in list(w):
            w[k] *= (1.0 - arm_t)
        add_scaled(w, arm_w, arm_t)

    if region == "shirt":
        hem_t = (1.0 - smoothstep(0.805, 0.955, z)) * 0.42
        if hem_t > 1e-4:
            th = math.atan2(y, x)
            lobes = {
                "Hem.Front": max(0.0, math.cos(th)) ** 2,
                "Hem.Left": max(0.0, math.sin(th)) ** 2,
                "Hem.Back": max(0.0, -math.cos(th)) ** 2,
                "Hem.Right": max(0.0, -math.sin(th)) ** 2,
            }
            s = sum(lobes.values()) or 1.0
            for k in list(w):
                w[k] *= (1.0 - hem_t)
            for k, v in lobes.items():
                if v > 1e-4:
                    w[k] = hem_t * v / s
    return w


# ---------------------------------------------------------------------------
# Armature (19 pipeline-compatible primary bones + 8 cloth secondary bones)
# ---------------------------------------------------------------------------

PRIMARY_BONES = [
    ("Pelvis",     (0.000,  0.000, 0.850), (0.000,  0.000, 0.960), None),
    ("Spine",      (0.000,  0.000, 0.960), (0.000,  0.000, 1.120), "Pelvis"),
    ("Chest",      (0.000,  0.000, 1.120), (0.000,  0.000, 1.285), "Spine"),
    ("Neck",       (0.000,  0.000, 1.285), (0.000,  0.000, 1.345), "Chest"),
    ("Head",       (0.000,  0.000, 1.345), (0.000,  0.000, 1.650), "Neck"),
]
for _suf, _sy in (("L", 1), ("R", -1)):
    PRIMARY_BONES += [
        (f"Clavicle.{_suf}", (0.000, _sy * 0.022, 1.235), (0.000, _sy * 0.145, 1.222), "Chest"),
        (f"UpperArm.{_suf}", (0.000, _sy * 0.145, 1.222), (0.000, _sy * 0.325, 1.213), f"Clavicle.{_suf}"),
        (f"Forearm.{_suf}",  (0.000, _sy * 0.325, 1.213), (0.000, _sy * 0.510, 1.213), f"UpperArm.{_suf}"),
        (f"Hand.{_suf}",     (0.000, _sy * 0.510, 1.213), (0.000, _sy * 0.605, 1.210), f"Forearm.{_suf}"),
        (f"Thigh.{_suf}",    (-0.004, _sy * 0.066, 0.840), (-0.010, _sy * 0.075, 0.455), "Pelvis"),
        (f"Shin.{_suf}",     (-0.010, _sy * 0.075, 0.455), (-0.015, _sy * 0.078, 0.085), f"Thigh.{_suf}"),
        (f"Toe.{_suf}",      (-0.015, _sy * 0.078, 0.085), (0.125, _sy * 0.078, 0.030), f"Shin.{_suf}"),
    ]

SECONDARY_BONES = [
    ("Hem.Front", (0.100,  0.000, 0.825), (0.120,  0.000, 0.730), "Pelvis", None, 0.0, 0.45),
    ("Hem.Back",  (-0.100, 0.000, 0.825), (-0.120, 0.000, 0.730), "Pelvis", None, 0.0, 0.45),
    ("Hem.Left",  (0.000,  0.145, 0.825), (0.000,  0.165, 0.730), "Pelvis", None, 0.0, 0.45),
    ("Hem.Right", (0.000, -0.145, 0.825), (0.000, -0.165, 0.730), "Pelvis", None, 0.0, 0.45),
]
for _suf, _sy in (("L", 1), ("R", -1)):
    SECONDARY_BONES += [
        (f"SleeveCuff.{_suf}", (0.000, _sy * 0.470, 1.218), (0.000, _sy * 0.540, 1.214),
         f"Forearm.{_suf}", f"UpperArm.{_suf}", 0.14, 0.30),
        (f"PantsCuff.{_suf}",  (-0.013, _sy * 0.077, 0.310), (-0.014, _sy * 0.078, 0.235),
         f"Shin.{_suf}", f"Thigh.{_suf}", 0.09, 0.22),
    ]


def build_armature():
    arm_data = bpy.data.armatures.new("InsideBoy_Armature_Data")
    arm_obj = bpy.data.objects.new("InsideBoy_Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_data.edit_bones
    for name, head, tail, parent in PRIMARY_BONES:
        eb = ebs.new(name)
        eb.head, eb.tail = head, tail
        eb.roll = 0.0
        eb.use_deform = True
        if parent:
            eb.parent = ebs[parent]
    for name, head, tail, parent, _, _, _ in SECONDARY_BONES:
        eb = ebs.new(name)
        eb.head, eb.tail = head, tail
        eb.roll = 0.0
        eb.use_deform = True
        eb.parent = ebs[parent]
    bpy.ops.object.mode_set(mode="OBJECT")

    coll = arm_data.collections.new("Cloth_Secondary")
    for name, _, _, _, _, _, _ in SECONDARY_BONES:
        coll.assign(arm_data.bones[name])
        arm_data.bones[name].color.palette = 'THEME04'

    for name, _, _, _, driver, influence, limit in SECONDARY_BONES:
        pb = arm_obj.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        if driver and influence > 0:
            c = pb.constraints.new("COPY_ROTATION")
            c.name = "Inertia_Coupling"
            c.target = arm_obj
            c.subtarget = driver
            c.owner_space = "LOCAL"
            c.target_space = "LOCAL"
            c.mix_mode = "ADD"
            c.influence = influence
        lc = pb.constraints.new("LIMIT_ROTATION")
        lc.name = "Cloth_Limit"
        lc.owner_space = "LOCAL"
        lim = math.radians(limit * 30.0)
        lc.use_limit_x = lc.use_limit_y = lc.use_limit_z = True
        lc.min_x, lc.max_x = -lim, lim
        lc.min_y, lc.max_y = -lim, lim
        lc.min_z, lc.max_z = -lim, lim
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return arm_obj


# ---------------------------------------------------------------------------
# Geometry profiles (matched to reference turnaround)
# ---------------------------------------------------------------------------

TORSO_PROFILE = [
    # z, cx, rx_front, rx_back, ry  (natural slim human taper)
    (0.780, 0.000, 0.055, 0.060, 0.080),
    (0.840, 0.004, 0.076, 0.080, 0.108),
    (0.940, 0.003, 0.072, 0.076, 0.098),
    (1.020, 0.002, 0.070, 0.072, 0.096),
    (1.120, 0.006, 0.082, 0.078, 0.112),
    (1.200, 0.010, 0.090, 0.082, 0.128),
    (1.255, 0.006, 0.084, 0.080, 0.132),
    (1.285, 0.006, 0.056, 0.058, 0.075),
    (1.305, 0.010, 0.038, 0.040, 0.039),
    (1.345, 0.012, 0.038, 0.040, 0.039),
]

HEAD_PROFILE = [
    # z, cx, rx_front, rx_back, ry  (rounded boy head: narrow jaw, full cranium)
    (1.340, 0.028, 0.038, 0.045, 0.040),
    (1.365, 0.026, 0.062, 0.070, 0.072),
    (1.405, 0.022, 0.082, 0.092, 0.098),
    (1.450, 0.018, 0.092, 0.108, 0.118),
    (1.495, 0.012, 0.090, 0.110, 0.120),
    (1.535, 0.006, 0.082, 0.100, 0.110),
    (1.570, 0.002, 0.068, 0.082, 0.090),
    (1.600, 0.000, 0.046, 0.056, 0.062),
    (1.620, 0.000, 0.024, 0.028, 0.032),
    (1.630, 0.000, 0.006, 0.006, 0.006),
]

ARM_PROFILE = [
    # |y|, cx, cz, rx(depth X), rz(height Z)
    (0.090, 0.000, 1.222, 0.040, 0.041),
    (0.145, 0.000, 1.222, 0.038, 0.039),
    (0.225, 0.000, 1.218, 0.034, 0.035),
    (0.290, 0.000, 1.215, 0.029, 0.030),
    (0.325, 0.000, 1.213, 0.027, 0.028),
    (0.385, 0.000, 1.212, 0.028, 0.029),
    (0.455, 0.000, 1.212, 0.023, 0.024),
    (0.510, 0.000, 1.213, 0.019, 0.020),
    (0.530, 0.002, 1.213, 0.023, 0.014),
    (0.568, 0.003, 1.211, 0.025, 0.012),
    (0.595, 0.003, 1.210, 0.021, 0.010),
    (0.608, 0.002, 1.210, 0.012, 0.007),
]

LEG_PROFILE = [
    # z, cx, rx, ry (body leg; pants uses identical rings + clearance)
    (0.065, -0.013, 0.026, 0.026),
    (0.115, -0.013, 0.027, 0.027),
    (0.185, -0.012, 0.030, 0.030),
    (0.240, -0.011, 0.036, 0.036),
    (0.320, -0.010, 0.040, 0.040),
    (0.390, -0.010, 0.041, 0.041),
    (0.455, -0.010, 0.044, 0.043),
    (0.550, -0.007, 0.050, 0.049),
    (0.660, -0.004, 0.056, 0.055),
    (0.780, -0.001, 0.061, 0.060),
    (0.855, 0.000, 0.060, 0.059),
]

SHIRT_PROFILE = [
    # z, cx, rx_front, rx_back, ry  (relaxed drape, wider than trouser waist)
    (0.805, 0.006, 0.108, 0.112, 0.158),
    (0.855, 0.006, 0.102, 0.106, 0.148),
    (0.950, 0.005, 0.094, 0.096, 0.132),
    (1.040, 0.005, 0.095, 0.096, 0.130),
    (1.130, 0.008, 0.103, 0.100, 0.142),
    (1.210, 0.010, 0.110, 0.104, 0.152),
    (1.245, 0.008, 0.106, 0.100, 0.148),
    (1.262, 0.008, 0.096, 0.092, 0.138),
    (1.280, 0.008, 0.078, 0.078, 0.096),
    (1.293, 0.010, 0.062, 0.064, 0.068),
    (1.303, 0.011, 0.054, 0.056, 0.056),
]

SLEEVE_CLEARANCE = 0.013
SLEEVE_PROFILE = [(0.048, 0.000, 1.210, 0.050, 0.050),
                  (0.090, 0.000, 1.222, 0.050, 0.050)] + [
    (u, cx, cz, rx + SLEEVE_CLEARANCE, rz + SLEEVE_CLEARANCE)
    for (u, cx, cz, rx, rz) in ARM_PROFILE if 0.090 <= u <= 0.510
] + [
    (0.518, 0.000, 1.214, 0.038, 0.039),  # soft gathered cuff
    (0.526, 0.001, 1.214, 0.030, 0.031),  # turned-in rim
]

PANTS_WAIST_PROFILE = [
    (0.790, 0.001, 0.074, 0.080, 0.128),
    (0.840, 0.002, 0.082, 0.088, 0.130),
    (0.900, 0.003, 0.088, 0.092, 0.132),
    (0.960, 0.003, 0.088, 0.090, 0.128),
    (1.000, 0.002, 0.084, 0.086, 0.120),
]

def pant_clearance(z):
    """Wider clearance at the cropped calf, tighter at the hip to stay under the shirt."""
    return lerp(0.024, 0.010, smoothstep(0.455, 0.855, z))


PANTS_LEG_PROFILE = [
    (z, cx, rx + pant_clearance(z), ry + pant_clearance(z))
    for (z, cx, rx, ry) in LEG_PROFILE if z >= 0.240
]

SHOE_PROFILE = [
    # x, cy, cz, ry, rz  (low-profile rounded sneaker, ~0.28m long)
    (-0.072, 0.0, 0.040, 0.028, 0.032),
    (-0.055, 0.0, 0.046, 0.042, 0.046),
    (-0.018, 0.0, 0.050, 0.046, 0.050),
    ( 0.025, 0.0, 0.045, 0.046, 0.045),
    ( 0.075, 0.0, 0.036, 0.045, 0.036),
    ( 0.130, 0.0, 0.028, 0.043, 0.028),
    ( 0.172, 0.0, 0.022, 0.035, 0.022),
    ( 0.190, 0.0, 0.016, 0.020, 0.016),
    ( 0.196, 0.0, 0.013, 0.005, 0.007),
]

SOLE_PROFILE = [
    (-0.074, 0.0, 0.008, 0.035, 0.008),
    (-0.052, 0.0, 0.008, 0.048, 0.008),
    ( 0.030, 0.0, 0.008, 0.049, 0.008),
    ( 0.130, 0.0, 0.008, 0.046, 0.008),
    ( 0.180, 0.0, 0.008, 0.030, 0.008),
    ( 0.199, 0.0, 0.008, 0.006, 0.006),
]


def leg_center_y(z):
    """Slightly narrower hip stance so the trouser crotch closes cleanly."""
    return lerp(0.075, 0.066, smoothstep(0.65, 0.855, z))


def z_rings(profile, n=28, start=None, end=None, **kw):
    prof = profile if start is None else [p for p in profile if start <= p[0] <= end]
    return [MeshBuilder().ring_z(p[0], p[1], p[2], p[3], p[4], n=n, **kw) for p in prof]


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------

def build_body():
    b = MeshBuilder()
    # Torso + neck + featureless head (one continuous smooth loft)
    rings = z_rings(TORSO_PROFILE, n=28) + z_rings(HEAD_PROFILE, n=28)[1:]
    b.add_loft(rings, "torso")

    # Small rounded ears, partly tucked under the hair
    for side in (1, -1):
        ear_rings = []
        for t, r in enumerate([0.003, 0.011, 0.014, 0.010, 0.003]):
            z = 1.390 + t * 0.013
            ear_rings.append(b.ring_z(z, 0.008, r, r, r * 0.75,
                                      cy=side * (0.102 + 0.008 * math.sin(t / 4 * math.pi)), n=12))
        b.add_loft(ear_rings, "head")

    # Arms, palm and individual fingers + thumb (proportional hand length ~0.095m)
    for side in (1, -1):
        suf = side_suffix(side)
        rings = [b.ring_y(side * u, cx, cz, rx, rz, side=side, n=20)
                 for (u, cx, cz, rx, rz) in ARM_PROFILE]
        b.add_loft(rings, f"arm_{suf}")
        for x_off, length, rad in ((0.014, 0.038, 0.0056), (0.005, 0.043, 0.0060),
                                   (-0.005, 0.041, 0.0056), (-0.014, 0.032, 0.0050)):
            fr = []
            for t, r in enumerate([rad, rad * 0.92, rad * 0.76, rad * 0.40]):
                u = 0.568 + length * (t / 3)
                fr.append(b.ring_y(side * u, x_off, 1.211 - 0.002 * t, r, r,
                                   side=side, n=10))
            b.add_loft(fr, f"arm_{suf}")
        thumb = []
        for ox, oy, oz, r in ((0.018, 0.535, 1.212, 0.0080),
                              (0.028, 0.552, 1.209, 0.0072),
                              (0.033, 0.568, 1.206, 0.0055),
                              (0.034, 0.578, 1.204, 0.0034)):
            center = Vector((ox, side * oy, oz))
            d = Vector((0.45, side * 0.86, -0.22)).normalized()
            u = Vector((0.0, 0.0, 1.0))
            v = d.cross(u).normalized()
            u = v.cross(d).normalized()
            thumb.append([tuple(center + r * (math.cos(2 * math.pi * i / 10) * u
                                              + math.sin(2 * math.pi * i / 10) * v))
                          for i in range(10)])
        b.add_loft(thumb, f"arm_{suf}")

    # Legs
    for side in (1, -1):
        suf = side_suffix(side)
        rings = [b.ring_z(z, cx, rx, rx, ry, cy=side * leg_center_y(z), n=20)
                 for (z, cx, rx, ry) in LEG_PROFILE]
        b.add_loft(rings, f"leg_{suf}")
    return b


def build_hair():
    """Short dark hair with an asymmetric side-swept fringe (INSIDE boy style)."""
    b = MeshBuilder()
    n = 64
    steps = 12
    rings = []
    for j in range(steps):
        v = j / (steps - 1)
        ring = []
        for i in range(n):
            th = 2.0 * math.pi * i / n
            c, s = math.cos(th), math.sin(th)
            back_w = (1.0 - c) * 0.5
            front_w = smoothstep(-0.15, 0.55, c)
            # Diagonal side-swept fringe: lower over one brow, higher over the other
            sweep = -0.032 * s * front_w
            locks = -0.036 * front_w * (max(0.0, math.sin(3.5 * th + 0.8)) ** 2.2)
            zh = (1.470 - 0.095 * back_w + 0.004 * math.sin(2.0 * th - 0.4)
                  + sweep + locks)
            tuft = 0.004 * max(0.0, math.sin(th - 1.1)) * smoothstep(1.545, 1.595, zh)
            if v <= 0.72:
                z = lerp(zh, 1.600, v / 0.72)
                cx, rxf, rxb, ry = interp_profile(HEAD_PROFILE, z)
                thick = 0.005 + 0.003 * (1.0 - smoothstep(1.550, 1.600, z)) + tuft
                rx = (rxf if c >= 0 else rxb) + thick
                ry_tot = ry + thick
            else:
                # Smooth shallow hemispherical crown (no conical peak)
                phi = (v - 0.72) / 0.28 * (math.pi * 0.5)
                cx, rxf, rxb, ry = interp_profile(HEAD_PROFILE, 1.600)
                thick = 0.005 + tuft * 0.4
                rx = ((rxf if c >= 0 else rxb) + thick) * math.cos(phi)
                ry_tot = (ry + thick) * math.cos(phi)
                z = 1.600 + 0.026 * math.sin(phi)
            x = cx + rx * spow(c, 0.93)
            y = ry_tot * spow(s, 0.96)
            ring.append((x, y, z))
        rings.append(ring)
    b.add_loft(rings, "hair", cap_start=False, cap_end=True)
    # Turned-in rim so the fringe/nape edge has real thickness
    inner = []
    for i in range(n):
        p = Vector(rings[0][i])
        center = Vector((0.012, 0.0, p.z))
        p = center + (p - center) * 0.93
        inner.append((p.x, p.y, p.z - 0.003))
    b.add_loft([rings[0], inner], "hair", cap_start=False, cap_end=False, flip=True)
    return b


def build_shirt():
    b = MeshBuilder()
    rings = z_rings(SHIRT_PROFILE, n=28, wobble=0.008, wobble_phase=0.4)
    rings[0] = b.ring_z(0.805, 0.006, 0.108, 0.112, 0.158, n=28,
                        z_mod=lambda th: -0.010 * (math.cos(th) ** 2))
    b.add_loft(rings, "shirt", cap_start=False, cap_end=False)
    for side in (1, -1):
        suf = side_suffix(side)
        rings = [b.ring_y(side * u, cx, cz, rx, rz, side=side, n=20)
                 for (u, cx, cz, rx, rz) in SLEEVE_PROFILE]
        b.add_loft(rings, f"sleeve_{suf}", cap_start=False, cap_end=False)
    return b


def build_pants():
    b = MeshBuilder()
    rings = z_rings(PANTS_WAIST_PROFILE, n=28)
    rings[0] = b.ring_z(0.790, 0.001, 0.074, 0.080, 0.128, n=28,
                        z_mod=lambda th: -0.045 * (math.cos(th) ** 2))
    b.add_loft(rings, "pants", cap_start=False, cap_end=False)
    for side in (1, -1):
        suf = side_suffix(side)
        rings = [b.ring_z(z, cx, rx, rx, ry, cy=side * leg_center_y(z), n=20,
                          wobble=0.004 if z < 0.50 else 0.0, wobble_phase=0.8)
                 for (z, cx, rx, ry) in PANTS_LEG_PROFILE]
        b.add_loft(rings, f"pants_{suf}", cap_start=False, cap_end=False)
    return b


def build_shoes():
    b = MeshBuilder()
    for side in (1, -1):
        suf = side_suffix(side)
        rings = [b.ring_x(x, side * 0.078, cz, ry, rz, n=20)
                 for (x, _, cz, ry, rz) in SHOE_PROFILE]
        b.add_loft(rings, f"shoe_{suf}")
        sole = [b.ring_x(x, side * 0.078, cz, ry, rz, n=20)
                for (x, _, cz, ry, rz) in SOLE_PROFILE]
        b.add_loft(sole, f"shoe_{suf}")
    return b


# ---------------------------------------------------------------------------
# Materials (matte, sampled from reference turnaround; no textures)
# ---------------------------------------------------------------------------

def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def mat_from_srgb(name, rgb, roughness=0.95, specular=0.08):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.get("Material Output") or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    lin = tuple(srgb_to_linear(v / 255.0) for v in rgb)
    bsdf.inputs["Base Color"].default_value = (*lin, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    return mat


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def finalize_object(builder, name, material, arm_obj, subsurf=1):
    mesh = builder.to_mesh(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)

    all_bones = [s[0] for s in PRIMARY_BONES] + [s[0] for s in SECONDARY_BONES]
    vgs = {bn: obj.vertex_groups.new(name=bn) for bn in all_bones}
    for i, (p, region) in enumerate(zip(builder.verts, builder.regions)):
        w = normalize_top(compute_weights(p, region), limit=4)
        for bn, val in w.items():
            if val > 1e-5:
                vgs[bn].add([i], val, "REPLACE")

    if subsurf > 0:
        mod = obj.modifiers.new("Smooth_Form", "SUBSURF")
        mod.levels = subsurf
        mod.render_levels = subsurf
    mod = obj.modifiers.new("Skin", "ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True
    mod.use_deform_preserve_volume = True

    obj.parent = arm_obj
    obj.matrix_parent_inverse.identity()
    return obj


def setup_preview():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("INSIDE_Preview_World")
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
        out = nt.nodes.get("World Output") or nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (0.503, 0.503, 0.503, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    scene.world = world
    ld = bpy.data.lights.new("Soft_Key", "AREA")
    ld.energy = 180
    ld.size = 4.0
    light = bpy.data.objects.new("Soft_Key", ld)
    scene.collection.objects.link(light)
    light.location = (2.0, -1.6, 2.6)
    light.rotation_euler = (Vector((0, 0, 0.9)) - light.location).to_track_quat("-Z", "Y").to_euler()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_preview()
    arm = build_armature()

    mats = {
        "skin":  mat_from_srgb("M_GreySkin",  (132, 127, 122), 0.94, 0.06),
        "hair":  mat_from_srgb("M_HairBlack", (22, 22, 24), 0.96, 0.05),
        "shirt": mat_from_srgb("M_ShirtOxblood", (70, 44, 44), 0.96, 0.06),
        "pants": mat_from_srgb("M_PantsCharcoal", (36, 36, 37), 0.96, 0.05),
        "shoes": mat_from_srgb("M_ShoesDarkGrey", (62, 62, 62), 0.93, 0.08),
    }

    finalize_object(build_body(), "InsideBoy_Body", mats["skin"], arm)
    finalize_object(build_hair(), "InsideBoy_Hair", mats["hair"], arm)
    finalize_object(build_shirt(), "InsideBoy_Shirt", mats["shirt"], arm)
    finalize_object(build_pants(), "InsideBoy_Pants", mats["pants"], arm)
    finalize_object(build_shoes(), "InsideBoy_Shoes", mats["shoes"], arm)

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    zmin, zmax = 1e9, -1e9
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            ev = obj.evaluated_get(deps)
            me = ev.to_mesh()
            for v in me.vertices:
                zmin = min(zmin, v.co.z)
                zmax = max(zmax, v.co.z)
            print(f"  {obj.name}: base={len(obj.data.vertices)}v/{len(obj.data.polygons)}f "
                  f"eval={len(me.vertices)}v/{len(me.polygons)}f")
            ev.to_mesh_clear()
    print(f"Height Z: {zmin:.4f} .. {zmax:.4f} ({zmax - zmin:.4f}m)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT))
    print("Saved ->", OUT)


if __name__ == "__main__":
    main()

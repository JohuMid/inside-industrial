"""Reconstruct the inside_boy.blend character on brand-new topology & rig.

Workflow:
  1. Read Assets/Characters/InsideBoy/inside_boy.blend in neutral rest pose and
     sample its world-space surface geometry (shape only).
  2. Reset to an empty Blender scene so NO old mesh, topology, UV, weight,
     material, armature or Action datablock survives.
  3. Rebuild each part on fresh uniform quad topology using Voxel Remesh +
     light smoothing, scaled to 1.65m with soles on Z=0.
  4. Apply the current animation-safe setup: analytic smooth weight field shared
     by body & clothing, 19 pipeline-compatible primary bones + 8 Cloth_Secondary
     inertia bones, matte low-saturation materials, Armature preserve-volume.
  5. Save to Assets/Characters/InsideBoy/inside_boy_v2.blend.

Character faces Blender +X, up +Z, left +Y.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_inside_boy_v2 as cur  # current version's helpers & material setup

SRC = ROOT / "Assets" / "Characters" / "InsideBoy" / "inside_boy.blend"
OUT = ROOT / "Assets" / "Characters" / "InsideBoy" / "inside_boy_v2.blend"
TARGET_HEIGHT = 1.65

PARTS = [
    ("Boy_Body",  "InsideBoy_Body",  "skin"),
    ("Boy_Hair",  "InsideBoy_Hair",  "hair"),
    ("Boy_Shirt", "InsideBoy_Shirt", "shirt"),
    ("Boy_Pants", "InsideBoy_Pants", "pants"),
    ("Boy_Shoes", "InsideBoy_Shoes", "shoes"),
]


# ---------------------------------------------------------------------------
# Step 1: sample source surface geometry in rest pose
# ---------------------------------------------------------------------------

def sample_source():
    bpy.ops.wm.open_mainfile(filepath=str(SRC))
    arm = bpy.data.objects["InsideBoy_Armature"]
    arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    raw = {}
    all_v = []
    for src_name, _, _ in PARTS:
        obj = bpy.data.objects[src_name]
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        mw = obj.matrix_world
        vs = [mw @ v.co for v in me.vertices]
        fs = [tuple(p.vertices) for p in me.polygons]
        ev.to_mesh_clear()
        raw[src_name] = (vs, fs)
        all_v.extend(vs)

    zmin = min(v.z for v in all_v)
    zmax = max(v.z for v in all_v)
    scale = TARGET_HEIGHT / (zmax - zmin)
    print(f"Source height {zmax - zmin:.4f}m -> scale {scale:.5f}, zmin {zmin:.4f}")

    # Scale & normalise height; convert to plain Python data (no Blender datablocks)
    geom = {}
    for src_name, vs, fs in ((k, v[0], v[1]) for k, v in raw.items()):
        geom[src_name] = (
            [(v.x * scale, v.y * scale, (v.z - zmin) * scale) for v in vs],
            fs,
        )
    return geom, scale


# ---------------------------------------------------------------------------
# Step 4: analytic smooth skinning (aligned to the original's scaled joints)
# ---------------------------------------------------------------------------

# Joint-centred cumulative smoothstep fields (sum = 1 everywhere, C1 smooth).
# Torso (z): Pelvis 0.86 -> Spine 1.04 -> Chest 1.21 -> Neck 1.29 -> Head 1.40
def torso_field(z):
    t1 = cur.smoothstep(0.90, 1.05, z)   # Pelvis -> Spine
    t2 = cur.smoothstep(1.10, 1.24, z)   # Spine -> Chest
    t3 = cur.smoothstep(1.24, 1.30, z)   # Chest -> Neck
    t4 = cur.smoothstep(1.28, 1.40, z)   # Neck -> Head
    return {
        "Pelvis": 1 - t1,
        "Spine": t1 * (1 - t2),
        "Chest": t2 * (1 - t3),
        "Neck": t3 * (1 - t4),
        "Head": t4,
    }


# Arm (u = |y|, z height): Chest -> Clavicle -> UpperArm -> Forearm -> Hand
# Shoulder joint u=0.129, z=1.225; elbow u=0.331; wrist u=0.527.
# Vertical bias: shoulder cap above the joint stays with the clavicle (no
# collar-side dent on arm raise), while the armpit below follows the arm
# (no gap when the arm lowers, no bulge when it raises).
def arm_field(u, suf, z=1.225):
    u_eff = max(0.0, u + 0.22 * (z - 1.225))
    t1 = cur.smoothstep(0.020, 0.105, u_eff)  # Chest -> Clavicle
    t2 = cur.smoothstep(0.075, 0.185, u_eff)  # Clavicle -> UpperArm (upper arm rotates rigidly)
    t3 = cur.smoothstep(0.295, 0.370, u)      # UpperArm -> Forearm (elbow 0.331)
    t4 = cur.smoothstep(0.520, 0.555, u)      # Forearm -> Hand (bend starts at wrist 0.527)
    return {
        "Chest": 1 - t1,
        f"Clavicle.{suf}": t1 * (1 - t2),
        f"UpperArm.{suf}": t2 * (1 - t3),
        f"Forearm.{suf}": t3 * (1 - t4),
        f"Hand.{suf}": t4,
    }


# Leg (z): Toe -> Shin -> Thigh -> Pelvis
# Ankle z=0.098, knee z=0.458, hip z=0.822
def leg_field(z, suf):
    t1 = cur.smoothstep(0.060, 0.140, z)   # Toe -> Shin (ankle 0.098)
    t2 = cur.smoothstep(0.405, 0.510, z)   # Shin -> Thigh (knee 0.458, tight bend)
    t3 = cur.smoothstep(0.730, 0.910, z)   # Thigh -> Pelvis (hip 0.822)
    return {
        f"Toe.{suf}": 1 - t1,
        f"Shin.{suf}": t1 * (1 - t2),
        f"Thigh.{suf}": t2 * (1 - t3),
        "Pelvis": t3,
    }


def leg_core_weights(x, y, z, suf, fade_center=True):
    w = leg_field(z, suf)
    if not fade_center:
        return w
    # Only the crotch/pelvis shell fades side bones into Pelvis near y=0
    center_t = cur.smoothstep(0.010, 0.055, abs(y))
    side_sum = sum(v for k, v in w.items() if k.endswith((".L", ".R")))
    w = {k: (v * center_t if k.endswith((".L", ".R")) else 0.0) for k, v in w.items()}
    w["Pelvis"] = w.get("Pelvis", 0.0) + (1.0 - center_t * side_sum)
    return w


def weights_for(pos, region):
    x, y, z = pos
    side = 1 if y >= 0 else -1
    suf = cur.side_suffix(side)

    if region == "hair":
        return {"Head": 1.0}
    if region == "head":
        t = cur.smoothstep(1.27, 1.35, z)
        return {"Neck": 1.0 - t, "Head": t}

    if region.startswith("arm") or region.startswith("sleeve"):
        u = abs(y)
        w = arm_field(u, suf, z)
        if region.startswith("sleeve"):
            cuff = cur.smoothstep(0.415, 0.465, u) * 0.18
            if cuff > 1e-4:
                cur.add_scaled(w, {f"SleeveCuff.{suf}": 1.0}, cuff)
                for k in list(w):
                    if k != f"SleeveCuff.{suf}":
                        w[k] *= (1.0 - cuff)
        return w

    if region.startswith("leg") or region.startswith("pants") or region.startswith("shoe"):
        w = leg_core_weights(x, y, z, suf, fade_center=(region == "pants"))
        if region.startswith("pants"):
            cuff = (1.0 - cur.smoothstep(0.244, 0.320, z)) * 0.06
            if cuff > 1e-4:
                cur.add_scaled(w, {f"PantsCuff.{suf}": 1.0}, cuff)
                for k in list(w):
                    if k != f"PantsCuff.{suf}":
                        w[k] *= (1.0 - cuff)
        return w

    # Torso / shirt core: wide smooth shoulder handoff to the EXACT arm field
    w = torso_field(z)
    # Shirt hem and trouser waist share the same pelvis field so torso twists
    # never open a gap between the two garments.
    if region == "shirt" and z < 0.96:
        t = 1.0 - cur.smoothstep(0.86, 0.96, z)
        leg_w = leg_core_weights(x, y, z, suf)
        for k in list(w):
            w[k] *= (1.0 - t)
        cur.add_scaled(w, leg_w, t)
    if region == "torso" and z < 0.91:
        t = 1.0 - cur.smoothstep(0.78, 0.91, z)
        leg_w = leg_core_weights(x, y, z, suf)
        for k in list(w):
            w[k] *= (1.0 - t)
        cur.add_scaled(w, leg_w, t)
    # Collar follows the exact same Neck/Head field as the body neck
    if region == "shirt" and z > 1.245 and abs(y) < 0.14:
        t = cur.smoothstep(1.245, 1.285, z) * (1.0 - cur.smoothstep(0.10, 0.14, abs(y)))
        hn = cur.smoothstep(1.27, 1.35, z)
        neck_w = {"Neck": 1.0 - hn, "Head": hn}
        for k in list(w):
            w[k] *= (1.0 - t)
        cur.add_scaled(w, neck_w, t)
    d_sh = math.sqrt((x - 0.0) ** 2 + (abs(y) - 0.129) ** 2 + (z - 1.225) ** 2)
    arm_t = (1.0 - cur.smoothstep(0.030, 0.185, d_sh)) * cur.smoothstep(0.020, 0.085, abs(y))
    if arm_t > 1e-4:
        arm_w = arm_field(abs(y), suf, z)
        for k in list(w):
            w[k] *= (1.0 - arm_t)
        cur.add_scaled(w, arm_w, arm_t)

    if region == "shirt":
        hem_t = (1.0 - cur.smoothstep(0.862, 1.005, z)) * 0.24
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


def region_for(part_key, p):
    x, y, z = p
    suf = cur.side_suffix(1 if y >= 0 else -1)
    if part_key == "hair":
        return "hair"
    if part_key == "shoes":
        return f"shoe_{suf}"
    if part_key == "shirt":
        return f"sleeve_{suf}" if abs(y) > 0.195 else "shirt"
    if part_key == "pants":
        return "pants" if z > 0.80 else f"pants_{suf}"
    # body
    if z > 1.31 and abs(y) < 0.145:
        return "head"
    if abs(y) > 0.115 and z > 1.02:
        return f"arm_{suf}"
    if z < 0.78 and abs(y) > 0.015:
        return f"leg_{suf}"
    return "torso"


# ---------------------------------------------------------------------------
# Step 4: new armature (original's scaled joint layout + cloth secondary bones)
# ---------------------------------------------------------------------------

S = 1.4133  # TARGET_HEIGHT / original height (1.167m)

PRIMARY_BONES = [
    ("Pelvis",     (0.001*S, 0.002*S, 0.610*S), (0.001*S, 0.002*S, 0.732*S), None),
    ("Spine",      (0.001*S, 0.002*S, 0.732*S), (0.001*S, 0.002*S, 0.864*S), "Pelvis"),
    ("Chest",      (0.001*S, 0.002*S, 0.864*S), (0.001*S, 0.002*S, 0.901*S), "Spine"),
    ("Neck",       (0.001*S, 0.002*S, 0.901*S), (0.001*S, 0.002*S, 0.942*S), "Chest"),
    ("Head",       (0.001*S, 0.002*S, 0.942*S), (0.001*S, 0.002*S, 1.154*S), "Neck"),
]
for _suf, _sy in (("L", 1), ("R", -1)):
    PRIMARY_BONES += [
        (f"Clavicle.{_suf}", (-0.005*S, _sy*0.091*S, 0.864*S), (-0.005*S, _sy*0.091*S, 0.871*S), "Chest"),
        (f"UpperArm.{_suf}", (-0.005*S, _sy*0.091*S, 0.871*S), (-0.005*S, _sy*0.234*S, 0.868*S), f"Clavicle.{_suf}"),
        (f"Forearm.{_suf}",  (-0.005*S, _sy*0.234*S, 0.868*S), (-0.005*S, _sy*0.373*S, 0.865*S), f"UpperArm.{_suf}"),
        (f"Hand.{_suf}",     (-0.005*S, _sy*0.373*S, 0.865*S), (-0.005*S, _sy*0.430*S, 0.862*S), f"Forearm.{_suf}"),
        (f"Thigh.{_suf}",    (-0.002*S, _sy*0.054*S, 0.582*S), (-0.014*S, _sy*0.065*S, 0.324*S), "Pelvis"),
        (f"Shin.{_suf}",     (-0.014*S, _sy*0.065*S, 0.324*S), (-0.020*S, _sy*0.083*S, 0.069*S), f"Thigh.{_suf}"),
        (f"Toe.{_suf}",      (-0.020*S, _sy*0.083*S, 0.069*S), (0.074*S, _sy*0.090*S, 0.032*S), f"Shin.{_suf}"),
    ]

# Cloth inertia bones: hem parented to Pelvis (natural lag), cuffs with gentle coupling
SECONDARY_BONES = [
    ("Hem.Front", (0.155,  0.000, 0.865), (0.175,  0.000, 0.770), "Pelvis", None, 0.0, 0.45),
    ("Hem.Back",  (-0.145, 0.000, 0.865), (-0.165, 0.000, 0.770), "Pelvis", None, 0.0, 0.45),
    ("Hem.Left",  (0.000,  0.195, 0.865), (0.000,  0.215, 0.770), "Pelvis", None, 0.0, 0.45),
    ("Hem.Right", (0.000, -0.195, 0.865), (0.000, -0.215, 0.770), "Pelvis", None, 0.0, 0.45),
]
for _suf, _sy in (("L", 1), ("R", -1)):
    SECONDARY_BONES += [
        (f"SleeveCuff.{_suf}", (0.000, _sy*0.435, 1.222), (0.000, _sy*0.500, 1.220),
         f"Forearm.{_suf}", None, 0.0, 0.30),
        (f"PantsCuff.{_suf}",  (-0.020*S, _sy*0.077*S, 0.310), (-0.020*S, _sy*0.080*S, 0.240),
         f"Shin.{_suf}", None, 0.0, 0.22),
    ]


def build_armature():
    arm_data = bpy.data.armatures.new("InsideBoy_Armature_Data")
    arm = bpy.data.objects.new("InsideBoy_Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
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
        arm_data.bones[name].color.palette = "THEME04"

    for name, _, _, _, driver, influence, limit in SECONDARY_BONES:
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        if driver and influence > 0:
            c = pb.constraints.new("COPY_ROTATION")
            c.name = "Inertia_Coupling"
            c.target = arm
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
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return arm


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    geom, _ = sample_source()

    # Clean slate: discard EVERY old datablock from the source file
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cur.setup_preview()
    arm = build_armature()

    mats = {
        "skin":  cur.mat_from_srgb("M_GreySkin",      (132, 127, 122), 0.94, 0.06),
        "hair":  cur.mat_from_srgb("M_HairBlack",     (22, 22, 24),    0.96, 0.05),
        "shirt": cur.mat_from_srgb("M_ShirtOxblood",  (74, 46, 45),    0.96, 0.06),
        "pants": cur.mat_from_srgb("M_PantsCharcoal", (36, 36, 37),    0.96, 0.05),
        "shoes": cur.mat_from_srgb("M_ShoesDarkGrey", (62, 62, 62),    0.93, 0.08),
    }

    all_bones = [s[0] for s in PRIMARY_BONES] + [s[0] for s in SECONDARY_BONES]
    # Quadriflow target face counts: fresh clean quad topology per part
    targets = {
        "skin": 4500,
        "hair": 4000,
        "shirt": 3200,
        "pants": 2800,
        "shoes": 1800,
    }

    for src_name, out_name, mat_key in PARTS:
        vs, fs = geom[src_name]
        if mat_key == "pants":
            # Extend the hidden waistband upward (+13cm) and slightly inward so
            # it stays well behind the shirt hem even on large torso twists.
            ext = []
            for x, y, z in vs:
                t = cur.smoothstep(0.79, 0.87, z)
                f = 1.0 - 0.12 * t
                ext.append((x * f, y * f, z + 0.13 * t))
            vs = ext
        if mat_key == "shirt":
            # Tighten the remeshed crew-neck opening so it hugs the neck and
            # never shows dark side gaps on head/neck rotation.
            tight = []
            for x, y, z in vs:
                t = cur.smoothstep(1.265, 1.300, z)
                tight.append((-0.005 + (x + 0.005) * (1 - 0.08 * t),
                              y * (1 - 0.26 * t), z))
            vs = tight
            # Integrate small fabric bridges into the armpit BEFORE remeshing so
            # Quadriflow fuses them organically into the garment (no patch seam).
            for side in (1, -1):
                base = len(vs)
                rings = 8
                segs = 12
                for r in range(rings + 1):
                    phi = math.pi * r / rings
                    for s in range(segs):
                        th = 2 * math.pi * s / segs
                        vs.append((
                            0.015 + 0.036 * math.sin(phi) * math.cos(th),
                            side * 0.100 + 0.022 * math.sin(phi) * math.sin(th),
                            1.160 + 0.050 * math.cos(phi),
                        ))
                for r in range(rings):
                    for s in range(segs):
                        sn = (s + 1) % segs
                        a, b = base + r * segs + s, base + r * segs + sn
                        c, d = base + (r + 1) * segs + sn, base + (r + 1) * segs + s
                        fs.append((a, b, c, d))
        mesh = bpy.data.meshes.new(out_name + "_Mesh")
        mesh.from_pydata(vs, [], fs)
        mesh.update()
        # Clean degenerate input so Quadriflow never produces invalid vertices
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(out_name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        # Fresh quad topology built directly on the surface (no old topology/UV).
        # Quadriflow is occasionally unstable, so retry until the result is clean.
        base_mesh = mesh.copy()
        lo = [min(v[k] for v in vs) - 0.05 for k in range(3)]
        hi = [max(v[k] for v in vs) + 0.05 for k in range(3)]
        for attempt in range(8):
            obj.data = base_mesh.copy()
            bpy.ops.object.quadriflow_remesh(
                target_faces=targets[mat_key],
                use_mesh_symmetry=False,
                use_preserve_sharp=False,
                use_preserve_boundary=True,
            )
            valid = all(
                all(math.isfinite(c) for c in v.co)
                and all(lo[k] <= v.co[k] <= hi[k] for k in range(3))
                for v in obj.data.vertices
            )
            if valid and len(obj.data.polygons) >= targets[mat_key] * 0.6:
                break
            print(f"  retry {out_name} (attempt {attempt + 1})")
        else:
            raise RuntimeError(f"Quadriflow failed to produce clean topology for {out_name}")

        # Close tiny remesh holes while leaving garment openings untouched.
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        visited = set()
        small_loops = []
        for e in bm.edges:
            if not e.is_boundary or e in visited:
                continue
            loop, stack = [], [e]
            visited.add(e)
            while stack:
                ce = stack.pop()
                loop.append(ce)
                for v in ce.verts:
                    for ne in v.link_edges:
                        if ne.is_boundary and ne not in visited:
                            visited.add(ne)
                            stack.append(ne)
            if len(loop) <= 16:
                small_loops.append(loop)
        for loop in small_loops:
            bmesh.ops.holes_fill(bm, edges=loop, sides=0)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        sm = obj.modifiers.new("Surface_Smooth", "SMOOTH")
        sm.factor = 0.35
        sm.iterations = 2 if mat_key == "hair" else 1
        bpy.ops.object.modifier_apply(modifier=sm.name)
        for p in obj.data.polygons:
            p.use_smooth = True
        assert len(obj.data.uv_layers) == 0

        # Tuck hidden body shoulder/hip regions slightly inward so skin never
        # pokes through the newly remeshed shirt/pants during deformation.
        if mat_key == "skin":
            for v in obj.data.vertices:
                x, y, z = v.co
                shoulder = 1.13 < z < 1.30 and 0.055 < abs(y) < 0.17
                hip = 0.76 < z < 0.92 and abs(y) < 0.15
                if shoulder or hip:
                    f = 0.88 if hip else 0.90
                    v.co = Vector((x * f, y * f, z))
            obj.data.update()

        # New analytic smooth skinning
        vgs = {bn: obj.vertex_groups.new(name=bn) for bn in all_bones}
        part_key = mat_key
        for i, v in enumerate(obj.data.vertices):
            w = cur.normalize_top(weights_for(tuple(v.co), region_for(part_key, tuple(v.co))), limit=4)
            for bn, val in w.items():
                if val > 1e-5:
                    vgs[bn].add([i], val, "REPLACE")

        # Tiny torso-anchored fabric patch tucked inside each armpit seam:
        # plugs the narrow slit that opens when the arm lowers.
        obj.data.materials.append(mats[mat_key])
        mod = obj.modifiers.new("Skin", "ARMATURE")
        mod.object = arm
        mod.use_vertex_groups = True
        mod.use_deform_preserve_volume = True
        # Bound Corrective Smooth: only counteracts deformation-induced volume
        # pinching/folds (rest pose untouched, so open hems never shrink).
        cs = obj.modifiers.new("Deform_Smooth", "CORRECTIVE_SMOOTH")
        cs.factor = 0.55 if mat_key == "shirt" else 0.80
        cs.iterations = 8 if mat_key == "shirt" else 10
        cs.smooth_type = "LENGTH_WEIGHTED"
        cs.use_only_smooth = False
        bpy.ops.object.correctivesmooth_bind(modifier=cs.name)
        obj.parent = arm
        obj.matrix_parent_inverse.identity()
        print(f"  {out_name}: base={len(obj.data.vertices)}v/{len(obj.data.polygons)}f, "
              f"groups={len(obj.vertex_groups)}")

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
            ev.to_mesh_clear()
    print(f"Height Z: {zmin:.4f} .. {zmax:.4f} ({zmax - zmin:.4f}m)")
    print("Datablocks: meshes=%d materials=%d images=%d actions=%d" %
          (len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.images), len(bpy.data.actions)))
    # Purge orphan mesh copies from retry attempts
    used = {o.data for o in bpy.data.objects if o.type == "MESH"}
    for m in list(bpy.data.meshes):
        if m not in used:
            bpy.data.meshes.remove(m)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT))
    print("Saved ->", OUT)


if __name__ == "__main__":
    main()

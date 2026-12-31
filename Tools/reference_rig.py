"""Canonical InsideBoy recognition skeleton: 1.62 m, relaxed arms-down rest pose.

This is the *recognition prior* (fixed bone lengths and rest joint layout) used by
pose3d.py / pose_common.py / pose_ui/pose_estimate.py.  It is built verbatim from
the InsideBoy bone table: Blender axes (+X forward, +Y character left, +Z up),
height 1.62 m, ground at z = 0.035 m.

It is deliberately separate from the armature geometry inside the .blend files:
those are T-pose rigs of different heights (legacy 1.125 m, v2 1.631 m) whose
meshes/skinning are NOT changed.  RIG_BONE_MAP maps the table's snake_case bone
names onto the PascalCase bones used by bake_poses_to_blender.py, which infers
the uniform scale between this reference space and each target armature.
"""

from __future__ import annotations

import math

Vec3 = tuple[float, float, float]


def _dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ---------------------------------------------------------------------------
# 1. Exact table rows (absolute table coordinates, ground ~= 0.035)
#    Left side uses +Y; .R mirrors Y.
# ---------------------------------------------------------------------------
TABLE_BONES_LEFT: dict[str, tuple[Vec3, Vec3]] = {
    # Torso, neck, head
    "root":       ((0.0,   0.0,   0.00), (0.0,   0.0,   0.12)),
    "pelvis":     ((0.0,   0.0,   0.74), (0.0,   0.0,   0.88)),
    "spine_01":   ((0.0,   0.0,   0.86), (0.015, 0.0,   1.02)),
    "spine_02":   ((0.015, 0.0,   1.02), (0.03,  0.0,   1.17)),
    "chest":      ((0.03,  0.0,   1.17), (0.035, 0.0,   1.25)),
    "neck":       ((0.035, 0.0,   1.25), (0.05,  0.0,   1.34)),
    "head":       ((0.05,  0.0,   1.34), (0.05,  0.0,   1.62)),
    # Arm
    "clavicle.L": ((0.03,  0.0,   1.20), (0.03,  0.17,  1.20)),
    "upper_arm.L": ((0.03, 0.17,  1.20), (0.02,  0.245, 1.00)),
    "forearm.L":  ((0.02,  0.245, 1.00), (0.02,  0.27,  0.82)),
    "hand.L":     ((0.02,  0.27,  0.82), (0.03,  0.28,  0.75)),
    "fingers.L":  ((0.03,  0.28,  0.75), (0.04,  0.285, 0.70)),
    # Leg
    "thigh.L":    ((0.0,   0.105, 0.78), (0.01,  0.11,  0.42)),
    "shin.L":     ((0.01,  0.11,  0.42), (0.0,   0.105, 0.11)),
    "foot.L":     ((0.0,   0.105, 0.11), (0.14,  0.105, 0.045)),
    "toe.L":      ((0.14,  0.105, 0.045), (0.23, 0.105, 0.035)),
}

# Lengths printed in the user's table (rounded to 3 decimals).
TABLE_LENGTHS_GIVEN: dict[str, float] = {
    "root": 0.120, "pelvis": 0.140, "spine_01": 0.161, "spine_02": 0.151,
    "chest": 0.080, "neck": 0.091, "head": 0.280,
    "clavicle": 0.170, "upper_arm": 0.213, "forearm": 0.182,
    "hand": 0.072, "fingers": 0.052,
    "thigh": 0.360, "shin": 0.310, "foot": 0.154, "toe": 0.091,
}


def _mirror(v: Vec3) -> Vec3:
    return (v[0], -v[1], v[2])


TABLE_BONES: dict[str, tuple[Vec3, Vec3]] = dict(TABLE_BONES_LEFT)
for _name, (_head, _tail) in TABLE_BONES_LEFT.items():
    if _name.endswith(".L"):
        TABLE_BONES[_name[:-2] + ".R"] = (_mirror(_head), _mirror(_tail))

TABLE_BONE_LENGTHS: dict[str, float] = {
    name: round(_dist(head, tail), 5) for name, (head, tail) in TABLE_BONES.items()
}

PELVIS_ORIGIN_Z = TABLE_BONES["pelvis"][0][2]      # 0.74
GROUND_Z_ABS = TABLE_BONES["toe.L"][1][2]          # 0.035
CHAR_HEIGHT = TABLE_BONES["head"][1][2] - GROUND_Z_ABS  # 1.585

# ---------------------------------------------------------------------------
# 2. 22-joint solver layout (pelvis at origin), compatible with pose3d.py's
#    existing joint names / 18 2D keypoints / bake targets.
#    Segments absent from the 22-joint chain (root, spine_01/02 split, chest
#    overlap, fingers) are folded into their nearest parent/child segment.
# ---------------------------------------------------------------------------
def _local(v: Vec3) -> Vec3:
    return (round(v[0], 5), round(v[1], 5), round(v[2] - PELVIS_ORIGIN_Z, 5))


def _table(name: str, side: str = "L") -> tuple[Vec3, Vec3]:
    return TABLE_BONES[f"{name}.{side}"]


REST3D: dict[str, Vec3] = {}
REST3D["pelvis"] = _local(TABLE_BONES["pelvis"][0])
REST3D["pelvis_tail"] = _local(TABLE_BONES["pelvis"][1])
REST3D["chest"] = _local(_table("clavicle")[0])       # shoulder line (1.20 m)
REST3D["neck"] = _local(TABLE_BONES["neck"][0])
REST3D["head_base"] = _local(TABLE_BONES["head"][0])
REST3D["head_top"] = _local(TABLE_BONES["head"][1])
REST3D["head"] = tuple(round(0.5 * (a + b), 5) for a, b in
                       zip(REST3D["head_base"], REST3D["head_top"]))

for _s, _tag in (("l", "L"), ("r", "R")):
    REST3D[f"shoulder_{_s}"] = _local(_table("upper_arm", _tag)[0])
    REST3D[f"elbow_{_s}"] = _local(_table("upper_arm", _tag)[1])
    REST3D[f"wrist_{_s}"] = _local(_table("forearm", _tag)[1])
    REST3D[f"hand_end_{_s}"] = _local(_table("fingers", _tag)[1])  # hand + fingers
    REST3D[f"hip_{_s}"] = _local(_table("thigh", _tag)[0])
    REST3D[f"knee_{_s}"] = _local(_table("thigh", _tag)[1])
    REST3D[f"ankle_{_s}"] = _local(_table("foot", _tag)[0])
    REST3D[f"toe_base_{_s}"] = _local(_table("foot", _tag)[1])
    REST3D[f"toe_end_{_s}"] = _local(_table("toe", _tag)[1])

GROUND_Z = REST3D["toe_end_l"][2]  # -0.705

# (parent_joint, child_joint, bone_name) -- same topology as before so that
# pose_common.BONE_TARGETS and bake_poses_to_blender.py keep working unchanged.
EDGES: list[tuple[str, str, str]] = [
    ("pelvis", "pelvis_tail", "Pelvis"),
    ("pelvis_tail", "chest", "Spine"),          # spine_01 + spine_02 combined
    ("chest", "neck", "Chest"),
    ("neck", "head_base", "Neck"),
    ("head_base", "head_top", "Head"),
    ("chest", "shoulder_l", "Clavicle.L"),
    ("shoulder_l", "elbow_l", "UpperArm.L"),
    ("elbow_l", "wrist_l", "Forearm.L"),
    ("wrist_l", "hand_end_l", "Hand.L"),        # hand + fingers combined
    ("chest", "shoulder_r", "Clavicle.R"),
    ("shoulder_r", "elbow_r", "UpperArm.R"),
    ("elbow_r", "wrist_r", "Forearm.R"),
    ("wrist_r", "hand_end_r", "Hand.R"),
    ("hip_l", "knee_l", "Thigh.L"),
    ("knee_l", "ankle_l", "Shin.L"),
    ("ankle_l", "toe_base_l", "Foot.L"),
    ("toe_base_l", "toe_end_l", "Toe.L"),
    ("hip_r", "knee_r", "Thigh.R"),
    ("knee_r", "ankle_r", "Shin.R"),
    ("ankle_r", "toe_base_r", "Foot.R"),
    ("toe_base_r", "toe_end_r", "Toe.R"),
]

BONE_LENGTHS: dict[str, float] = {
    bone: round(_dist(REST3D[a], REST3D[b]), 5) for a, b, bone in EDGES
}

# ---------------------------------------------------------------------------
# 3. Mapping from table snake_case bone names to the .blend PascalCase bones.
#    Several table bones fold into one Blender bone, and vice versa.
# ---------------------------------------------------------------------------
RIG_BONE_MAP: dict[str, str | None] = {
    "root": None,              # locator only; no armature counterpart
    "pelvis": "Pelvis",
    "spine_01": "Spine",       # spine_01 + spine_02 -> Spine
    "spine_02": "Spine",
    "chest": "Chest",
    "neck": "Neck",
    "head": "Head",
    "clavicle.L": "Clavicle.L", "clavicle.R": "Clavicle.R",
    "upper_arm.L": "UpperArm.L", "upper_arm.R": "UpperArm.R",
    "forearm.L": "Forearm.L", "forearm.R": "Forearm.R",
    "hand.L": "Hand.L", "hand.R": "Hand.R",
    "fingers.L": "Hand.L", "fingers.R": "Hand.R",  # v2 folds fingers into Hand
    "thigh.L": "Thigh.L", "thigh.R": "Thigh.R",
    "shin.L": "Shin.L", "shin.R": "Shin.R",
    "foot.L": "Foot.L", "foot.R": "Foot.R",        # legacy rigs only
    "toe.L": "Toe.L", "toe.R": "Toe.R",            # v2 merges Foot+Toe into Toe
}

# ---------------------------------------------------------------------------
# 4. Switchable active prior
#    INSIDE_RIG_PRIOR=legacy (default): the exact rest skeleton exported from
#      Assets/Characters/InsideBoy/inside_boy.blend (T-pose, 1.125 m) that the
#      existing .blend armatures and already-annotated poses.json use.
#    INSIDE_RIG_PRIOR=table: the canonical 1.62 m arms-down bone table above.
#    Switching to `table` requires re-detecting the video AND a rig built to
#    those proportions; changing only the prior desynchronizes retargeting.
# ---------------------------------------------------------------------------
import os  # noqa: E402

TABLE_REST3D = REST3D
TABLE_EDGES = EDGES
TABLE_BONE_LENGTHS = BONE_LENGTHS
TABLE_GROUND_Z = GROUND_Z
TABLE_CHAR_HEIGHT = CHAR_HEIGHT

# Legacy rest skeleton exported verbatim from inside_boy.blend (T-pose).
LEGACY_REST3D: dict[str, Vec3] = {
    "pelvis": (0.0, 0.0, 0.0),
    "pelvis_tail": (0.0, 0.0, 0.12216),
    "chest": (0.0, 0.0, 0.25377),
    "neck": (0.0, 0.0, 0.29044),
    "head_base": (0.0, 0.0, 0.33177),
    "head": (0.0, 0.0, 0.43772),
    "head_top": (0.0, 0.0, 0.54368),
    "shoulder_l": (-0.00574, 0.08954, 0.26020),
    "elbow_l": (-0.00574, 0.23267, 0.25777),
    "wrist_l": (-0.00574, 0.37158, 0.25506),
    "hand_end_l": (-0.00574, 0.42847, 0.25194),
    "shoulder_r": (-0.00574, -0.08954, 0.26020),
    "elbow_r": (-0.00574, -0.23267, 0.25777),
    "wrist_r": (-0.00574, -0.37158, 0.25506),
    "hand_end_r": (-0.00574, -0.42847, 0.25194),
    "hip_l": (-0.00281, 0.05283, -0.02845),
    "knee_l": (-0.01487, 0.06366, -0.28646),
    "ankle_l": (-0.02089, 0.08153, -0.54096),
    "toe_base_l": (0.07266, 0.08855, -0.57820),
    "toe_end_l": (0.12493, 0.09254, -0.58146),
    "hip_r": (-0.00281, -0.05283, -0.02845),
    "knee_r": (-0.01487, -0.06366, -0.28646),
    "ankle_r": (-0.02089, -0.08153, -0.54096),
    "toe_base_r": (0.07266, -0.08855, -0.57820),
    "toe_end_r": (0.12493, -0.09254, -0.58146),
}
LEGACY_EDGES = EDGES
LEGACY_BONE_LENGTHS: dict[str, float] = {
    "Pelvis": 0.12216, "Spine": 0.13161, "Chest": 0.03667,
    "Neck": 0.04133, "Head": 0.21191,
    "Clavicle.L": 0.08996, "UpperArm.L": 0.14315, "Forearm.L": 0.13893, "Hand.L": 0.05698,
    "Clavicle.R": 0.08996, "UpperArm.R": 0.14315, "Forearm.R": 0.13893, "Hand.R": 0.05698,
    "Thigh.L": 0.25852, "Shin.L": 0.25520, "Foot.L": 0.10094, "Toe.L": 0.05252,
    "Thigh.R": 0.25852, "Shin.R": 0.25520, "Foot.R": 0.10094, "Toe.R": 0.05252,
}
LEGACY_GROUND_Z = LEGACY_REST3D["toe_end_l"][2]  # -0.58146
LEGACY_CHAR_HEIGHT = 1.0847
LEGACY_TREE_EDGES = (
    ("pelvis", "neck", 0.2677), ("neck", "head", 0.0956), ("head", "head_top", 0.0956),
    ("neck", "shoulder_l", 0.0882), ("shoulder_l", "elbow_l", 0.1320), ("elbow_l", "wrist_l", 0.1281),
    ("neck", "shoulder_r", 0.0882), ("shoulder_r", "elbow_r", 0.1320), ("elbow_r", "wrist_r", 0.1281),
    ("pelvis", "hip_l", 0.0556), ("hip_l", "knee_l", 0.2383), ("knee_l", "ankle_l", 0.2352),
    ("ankle_l", "toe_l", 0.0930),
    ("pelvis", "hip_r", 0.0556), ("hip_r", "knee_r", 0.2383), ("knee_r", "ankle_r", 0.2352),
    ("ankle_r", "toe_r", 0.0930),
)
LEGACY_ARM_LEN_RATIO = 0.26
LEGACY_UPPER_ARM_RATIO = 0.1320 / (0.1320 + 0.1281)
LEGACY_TARGET_Y: dict[str, float] = {
    "pelvis": 0.0, "pelvis_tail": 0.0, "chest": 0.0,
    "neck": 0.0, "head_base": 0.0, "head": 0.0, "head_top": 0.0,
    "shoulder_l": 0.085, "elbow_l": 0.095, "wrist_l": 0.105, "hand_end_l": 0.112,
    "shoulder_r": -0.085, "elbow_r": -0.095, "wrist_r": -0.105, "hand_end_r": -0.112,
    "hip_l": 0.074, "knee_l": 0.078, "ankle_l": 0.080, "toe_base_l": 0.085, "toe_end_l": 0.088,
    "hip_r": -0.074, "knee_r": -0.078, "ankle_r": -0.080, "toe_base_r": -0.085, "toe_end_r": -0.088,
}

# Derived table-prior parameters
_TABLE_TREE_PAIRS = (
    ("pelvis", "neck", "pelvis", "neck"),
    ("neck", "head", "neck", "head"),
    ("head", "head_top", "head", "head_top"),
    ("neck", "shoulder_l", "neck", "shoulder_l"),
    ("shoulder_l", "elbow_l", "shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l", "elbow_l", "wrist_l"),
    ("neck", "shoulder_r", "neck", "shoulder_r"),
    ("shoulder_r", "elbow_r", "shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r", "elbow_r", "wrist_r"),
    ("pelvis", "hip_l", "pelvis", "hip_l"),
    ("hip_l", "knee_l", "hip_l", "knee_l"),
    ("knee_l", "ankle_l", "knee_l", "ankle_l"),
    ("ankle_l", "toe_base_l", "ankle_l", "toe_l"),
    ("pelvis", "hip_r", "pelvis", "hip_r"),
    ("hip_r", "knee_r", "hip_r", "knee_r"),
    ("knee_r", "ankle_r", "knee_r", "ankle_r"),
    ("ankle_r", "toe_base_r", "ankle_r", "toe_r"),
)
_TABLE_TREE_EDGES = tuple(
    (k_a, k_b, round(_dist(REST3D[a], REST3D[b]) / CHAR_HEIGHT, 4))
    for a, b, k_a, k_b in _TABLE_TREE_PAIRS
)
_TABLE_ARM_LEN_RATIO = _dist(REST3D["shoulder_l"], REST3D["elbow_l"]) / CHAR_HEIGHT + \
    _dist(REST3D["elbow_l"], REST3D["wrist_l"]) / CHAR_HEIGHT
_TABLE_UPPER_ARM_RATIO = (_dist(REST3D["shoulder_l"], REST3D["elbow_l"]) / CHAR_HEIGHT) / _TABLE_ARM_LEN_RATIO
TABLE_TARGET_Y: dict[str, float] = {
    "pelvis": 0.0, "pelvis_tail": 0.0, "chest": 0.0,
    "neck": 0.0, "head_base": 0.0, "head": 0.0, "head_top": 0.0,
    "shoulder_l": 0.120, "elbow_l": 0.130, "wrist_l": 0.140, "hand_end_l": 0.145,
    "shoulder_r": -0.120, "elbow_r": -0.130, "wrist_r": -0.140, "hand_end_r": -0.145,
    "hip_l": 0.105, "knee_l": 0.105, "ankle_l": 0.105, "toe_base_l": 0.105, "toe_end_l": 0.105,
    "hip_r": -0.105, "knee_r": -0.105, "ankle_r": -0.105, "toe_base_r": -0.105, "toe_end_r": -0.105,
}

ACTIVE_PRIOR = os.environ.get("INSIDE_RIG_PRIOR", "legacy").strip().lower()
if ACTIVE_PRIOR not in ("legacy", "table"):
    raise ValueError(f"INSIDE_RIG_PRIOR must be 'legacy' or 'table', got {ACTIVE_PRIOR!r}")

if ACTIVE_PRIOR == "table":
    REST3D = TABLE_REST3D
    EDGES = TABLE_EDGES
    BONE_LENGTHS = TABLE_BONE_LENGTHS
    GROUND_Z = TABLE_GROUND_Z
    CHAR_HEIGHT = TABLE_CHAR_HEIGHT
    TARGET_Y = TABLE_TARGET_Y
    TREE_EDGES = _TABLE_TREE_EDGES
    ARM_LEN_RATIO = _TABLE_ARM_LEN_RATIO
    UPPER_ARM_RATIO = _TABLE_UPPER_ARM_RATIO
    HIP_TARGET_HALF = 0.105
    HIP_RATIO_MIN = 0.60
    CHEST_ANCHOR_W = 0.60
    CLEARANCE_RANGE = (GROUND_Z * -0.92, GROUND_Z * -1.06)  # (0.649, 0.747)
    CLEARANCE_FALLBACK = GROUND_Z * -1.0                     # 0.705
    SIDE_Y = 0.120
    POSITIONING_BONE_RATIO = 0.25
else:
    REST3D = LEGACY_REST3D
    EDGES = LEGACY_EDGES
    BONE_LENGTHS = LEGACY_BONE_LENGTHS
    GROUND_Z = LEGACY_GROUND_Z
    CHAR_HEIGHT = LEGACY_CHAR_HEIGHT
    TARGET_Y = LEGACY_TARGET_Y
    TREE_EDGES = LEGACY_TREE_EDGES
    ARM_LEN_RATIO = LEGACY_ARM_LEN_RATIO
    UPPER_ARM_RATIO = LEGACY_UPPER_ARM_RATIO
    HIP_TARGET_HALF = 0.074
    HIP_RATIO_MIN = 0.65
    CHEST_ANCHOR_W = 0.0
    CLEARANCE_RANGE = (0.42, 0.50)
    CLEARANCE_FALLBACK = 0.45
    SIDE_Y = 0.085
    POSITIONING_BONE_RATIO = 0.50


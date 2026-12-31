"""Shared 2D keypoint definition and rig joint mapping for InsideBoy retargeting."""

from __future__ import annotations

# Normalized image coordinates: u in [0,1] left->right, v in [0,1] top->bottom.
KEYPOINTS = (
    "head_top",
    "head",
    "neck",
    "shoulder_l",
    "shoulder_r",
    "elbow_l",
    "elbow_r",
    "wrist_l",
    "wrist_r",
    "pelvis",
    "hip_l",
    "hip_r",
    "knee_l",
    "knee_r",
    "ankle_l",
    "ankle_r",
    "toe_l",
    "toe_r",
)

SKELETON_EDGES = (
    ("head_top", "head"),
    ("head", "neck"),
    ("neck", "pelvis"),
    ("neck", "shoulder_l"),
    ("neck", "shoulder_r"),
    ("shoulder_l", "shoulder_r"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("pelvis", "hip_l"),
    ("pelvis", "hip_r"),
    ("hip_l", "hip_r"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("ankle_l", "toe_l"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
    ("ankle_r", "toe_r"),
)

# Active recognition rest joints (see reference_rig.py, INSIDE_RIG_PRIOR).
# Default 'legacy' matches inside_boy.blend (pelvis at origin, ground -0.58146);
# 'table' uses the canonical 1.62 m arms-down bone table (ground -0.705).
from reference_rig import REST3D as _REF_REST3D, SIDE_Y as _SIDE_Y

REST_JOINTS = {k: list(v) for k, v in _REF_REST3D.items()}

# Lateral (Y) depth used for 2.5D sagittal-plane targets: near/far limbs stay separated.
SIDE_Y = {
    "l": _SIDE_Y,
    "r": -_SIDE_Y,
}

# Bone head -> tail target-key mapping (or derived direction).
# Each entry maps a bone name to (head_key, tail_key) in the mapped 3D target dict.
BONE_TARGETS = {
    "Pelvis":      ("pelvis", "pelvis_tail"),
    "Spine":       ("pelvis", "chest"),
    "Chest":       ("chest", "neck"),
    "Neck":        ("neck", "head_base"),
    "Head":        ("head_base", "head_top"),
    "Clavicle.L":  ("chest", "shoulder_l"),
    "UpperArm.L":  ("shoulder_l", "elbow_l"),
    "Forearm.L":   ("elbow_l", "wrist_l"),
    "Hand.L":      ("wrist_l", "hand_end_l"),
    "Clavicle.R":  ("chest", "shoulder_r"),
    "UpperArm.R":  ("shoulder_r", "elbow_r"),
    "Forearm.R":   ("elbow_r", "wrist_r"),
    "Hand.R":      ("wrist_r", "hand_end_r"),
    "Thigh.L":     ("hip_l", "knee_l"),
    "Shin.L":      ("knee_l", "ankle_l"),
    "Toe.L":       ("ankle_l", "toe_base_l"),
    "Thigh.R":     ("hip_r", "knee_r"),
    "Shin.R":      ("knee_r", "ankle_r"),
    "Toe.R":       ("ankle_r", "toe_base_r"),
}

# Finger bones get a mild static curl (radians around local X); can be tuned or disabled.
FINGER_CURL_RAD = 0.0


def empty_pose() -> dict[str, list[float]]:
    return {k: [0.0, 0.0] for k in KEYPOINTS}


def validate_poses_data(data: dict) -> None:
    if "frames" not in data or not isinstance(data["frames"], list):
        raise ValueError("poses json must contain a 'frames' list")
    for i, frame in enumerate(data["frames"]):
        kp = frame.get("keypoints", {})
        missing = [k for k in KEYPOINTS if k not in kp]
        if missing:
            raise ValueError(f"frame {i} missing keypoints: {missing}")

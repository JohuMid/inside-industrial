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

# Armature-space rest joint positions read from Assets/Characters/InsideBoy/inside_boy.blend.
# Character faces +X, up is +Z, left is +Y, height ~1.15m.
REST_JOINTS = {
    "pelvis":     (0.0000,  0.0000,  0.0000),
    "chest":      (0.0000,  0.0000,  0.2538),
    "neck":       (0.0000,  0.0000,  0.2904),
    "head_base":  (0.0000,  0.0000,  0.3318),
    "head_top":   (0.0000,  0.0000,  0.5437),
    "shoulder_l": (-0.0057,  0.0895,  0.2602),
    "elbow_l":    (-0.0057,  0.2327,  0.2578),
    "wrist_l":    (-0.0057,  0.3716,  0.2551),
    "hand_end_l": (-0.0057,  0.4285,  0.2519),
    "shoulder_r": (-0.0057, -0.0895,  0.2602),
    "elbow_r":    (-0.0057, -0.2327,  0.2578),
    "wrist_r":    (-0.0057, -0.3716,  0.2551),
    "hand_end_r": (-0.0057, -0.4285,  0.2519),
    "hip_l":      (-0.0028,  0.0528, -0.0284),
    "knee_l":     (-0.0149,  0.0637, -0.2865),
    "ankle_l":    (-0.0209,  0.0815, -0.5410),
    "toe_base_l": ( 0.0727,  0.0885, -0.5782),
    "toe_end_l":  ( 0.1249,  0.0925, -0.5815),
    "hip_r":      (-0.0028, -0.0528, -0.0284),
    "knee_r":     (-0.0149, -0.0637, -0.2865),
    "ankle_r":    (-0.0209, -0.0815, -0.5410),
    "toe_base_r": ( 0.0727, -0.0885, -0.5782),
    "toe_end_r":  ( 0.1249, -0.0925, -0.5815),
}

# Lateral (Y) depth used for 2.5D sagittal-plane targets: near/far limbs stay separated.
SIDE_Y = {
    "l": 0.085,
    "r": -0.085,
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
    "Foot.L":      ("ankle_l", "toe_base_l"),
    "Toe.L":       ("toe_base_l", "toe_end_l"),
    "Thigh.R":     ("hip_r", "knee_r"),
    "Shin.R":      ("knee_r", "ankle_r"),
    "Foot.R":      ("ankle_r", "toe_base_r"),
    "Toe.R":       ("toe_base_r", "toe_end_r"),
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

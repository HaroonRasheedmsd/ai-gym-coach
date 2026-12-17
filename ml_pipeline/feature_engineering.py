"""
Shared Feature Engineering Module (Used by both Training & Live App)
--------------------------------------------------------------------
Computes:
1. Hip-center translation and torso-height normalization for all 33 3D landmarks.
2. 3D biomechanical joint angles (knee, elbow, hip, shoulder — left & right).
3. Normalized Euclidean spatial distances (Wrist-to-Shoulder, Hip-to-Heel)
   relative to full-body bounding-box height.
4. Torso inclination angle relative to the vertical axis.

Keeping this logic in one module guarantees identical feature computation
between offline training (Phase 4) and real-time webcam inference (Phase 8).
"""

import numpy as np

# MediaPipe Pose Landmark indices
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30

# Core joints required per exercise for visibility >= 0.65 quality check
CORE_JOINTS_BY_EXERCISE = {
    "Squats": [11, 12, 23, 24, 25, 26, 27, 28],
    "Push-ups": [11, 12, 13, 14, 15, 16, 23, 24],
    "Biceps Curls (Dumbbell)": [11, 12, 13, 14, 15, 16, 23, 24],
    "Shoulder Press": [11, 12, 13, 14, 15, 16, 23, 24],
}


def compute_angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute 3D angle (in degrees) at vertex b formed by points a-b-c."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    denom = norm_ba * norm_bc
    if denom < 1e-8:
        return 0.0
    cos_angle = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def get_feature_names() -> list[str]:
    """Return ordered list of all 145 numeric features used by ML models."""
    names = []
    for i in range(33):
        names.extend([f"norm_lm{i}_x", f"norm_lm{i}_y", f"norm_lm{i}_z", f"lm{i}_vis"])

    names.extend(
        [
            "left_knee_angle",
            "right_knee_angle",
            "left_elbow_angle",
            "right_elbow_angle",
            "left_hip_angle",
            "right_hip_angle",
            "left_shoulder_angle",
            "right_shoulder_angle",
            "left_wrist_to_shoulder_dist",
            "right_wrist_to_shoulder_dist",
            "left_hip_to_heel_dist",
            "right_hip_to_heel_dist",
            "torso_incline_deg",
        ]
    )
    return names


def extract_features_from_array(coords_33x4: np.ndarray) -> np.ndarray:
    """
    Given a (33, 4) array of [x, y, z, visibility] landmarks for a single frame,
    compute the 145-element feature vector matching get_feature_names().
    """
    xyz = coords_33x4[:, :3].astype(np.float64)
    vis = coords_33x4[:, 3].astype(np.float64)

    # 1. Torso centroid (hip midpoint) and torso height normalization
    hip_center = (xyz[LEFT_HIP] + xyz[RIGHT_HIP]) / 2.0
    shoulder_center = (xyz[LEFT_SHOULDER] + xyz[RIGHT_SHOULDER]) / 2.0
    torso_height = max(float(np.linalg.norm(shoulder_center - hip_center)), 1e-4)

    # Full-body bounding-box height (y-axis span in image coordinates)
    bbox_height = max(float(np.max(xyz[:, 1]) - np.min(xyz[:, 1])), 1e-4)

    norm_xyz = (xyz - hip_center) / torso_height

    # Interleave norm_x, norm_y, norm_z, vis for all 33 landmarks -> 132 values
    norm_landmarks = np.column_stack([norm_xyz, vis]).reshape(-1)

    # 2. 3D joint angles (computed on raw XYZ; scale/translation invariant)
    left_knee_angle = compute_angle_3d(xyz[LEFT_HIP], xyz[LEFT_KNEE], xyz[LEFT_ANKLE])
    right_knee_angle = compute_angle_3d(xyz[RIGHT_HIP], xyz[RIGHT_KNEE], xyz[RIGHT_ANKLE])
    left_elbow_angle = compute_angle_3d(xyz[LEFT_SHOULDER], xyz[LEFT_ELBOW], xyz[LEFT_WRIST])
    right_elbow_angle = compute_angle_3d(xyz[RIGHT_SHOULDER], xyz[RIGHT_ELBOW], xyz[RIGHT_WRIST])
    left_hip_angle = compute_angle_3d(xyz[LEFT_SHOULDER], xyz[LEFT_HIP], xyz[LEFT_KNEE])
    right_hip_angle = compute_angle_3d(xyz[RIGHT_SHOULDER], xyz[RIGHT_HIP], xyz[RIGHT_KNEE])
    left_shoulder_angle = compute_angle_3d(xyz[LEFT_HIP], xyz[LEFT_SHOULDER], xyz[LEFT_ELBOW])
    right_shoulder_angle = compute_angle_3d(xyz[RIGHT_HIP], xyz[RIGHT_SHOULDER], xyz[RIGHT_ELBOW])

    # 3. Normalized spatial distances relative to bounding box height
    left_w2s = float(np.linalg.norm(xyz[LEFT_WRIST] - xyz[LEFT_SHOULDER])) / bbox_height
    right_w2s = float(np.linalg.norm(xyz[RIGHT_WRIST] - xyz[RIGHT_SHOULDER])) / bbox_height
    left_h2h = float(np.linalg.norm(xyz[LEFT_HIP] - xyz[LEFT_HEEL])) / bbox_height
    right_h2h = float(np.linalg.norm(xyz[RIGHT_HIP] - xyz[RIGHT_HEEL])) / bbox_height

    # 4. Torso inclination relative to vertical up vector (0, -1, 0) in image coords
    torso_vec = shoulder_center - hip_center
    torso_norm = np.linalg.norm(torso_vec)
    if torso_norm < 1e-8:
        torso_incline = 0.0
    else:
        vertical_up = np.array([0.0, -1.0, 0.0])
        cos_t = np.clip(np.dot(torso_vec, vertical_up) / torso_norm, -1.0, 1.0)
        torso_incline = float(np.degrees(np.arccos(cos_t)))

    engineered = np.array(
        [
            left_knee_angle,
            right_knee_angle,
            left_elbow_angle,
            right_elbow_angle,
            left_hip_angle,
            right_hip_angle,
            left_shoulder_angle,
            right_shoulder_angle,
            left_w2s,
            right_w2s,
            left_h2h,
            right_h2h,
            torso_incline,
        ],
        dtype=np.float64,
    )

    return np.concatenate([norm_landmarks, engineered])


def extract_features_from_mediapipe(landmarks) -> np.ndarray:
    """Convert MediaPipe PoseLandmarker list[NormalizedLandmark] into 145-feature vector."""
    arr = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks],
        dtype=np.float64,
    )
    return extract_features_from_array(arr)


def has_sufficient_visibility(
    coords_33x4: np.ndarray, exercise: str | None = None, min_vis: float = 0.65
) -> bool:
    """
    Proposal visibility check (threshold = 0.65):
    Verifies that torso joints and at least one side (left or right) of
    exercise-relevant joints meet min_vis.
    """
    vis = coords_33x4[:, 3]
    # Torso shoulders + hips must be visible (at least one shoulder & one hip >= min_vis,
    # or mean core visibility >= min_vis)
    if exercise in CORE_JOINTS_BY_EXERCISE:
        indices = CORE_JOINTS_BY_EXERCISE[exercise]
        # Left side indices (even parity pairs) vs right side indices
        left_ok = all(vis[i] >= min_vis for i in indices[0::2])
        right_ok = all(vis[i] >= min_vis for i in indices[1::2])
        return left_ok or right_ok

    # Generic fallback: require left or right major body chain visible
    left_chain = all(vis[i] >= min_vis for i in [11, 13, 15, 23, 25])
    right_chain = all(vis[i] >= min_vis for i in [12, 14, 16, 24, 26])
    return left_chain or right_chain

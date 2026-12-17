"""
Phase 3: MediaPipe Pose Landmark Extraction & Raw CSV Generation
-----------------------------------------------------------------
Scans the Mendeley multi-view fitness video dataset (4 target exercises:
Squats, Push-ups, Biceps Curls (Dumbbell), Shoulder Press; good & bad form),
samples evenly spaced frames from each video, extracts 33 3D skeletal
landmarks (x, y, z, visibility) using MediaPipe PoseLandmarker, and saves
the raw tabular dataset to data/processed/raw_landmarks.csv.
"""

import glob
import os
import re
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MENDELEY_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mendeley_fitness"
    / "Dataset Exercise Quality-wise"
    / "Dataset Exercise Quality-wise"
)
POSE_MODEL_PATH = PROJECT_ROOT / "ml_models" / "pose_landmarker_full.task"
OUTPUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "raw_landmarks.csv"

EXERCISE_DIR_TO_APP_NAME = {
    "squat": "Squats",
    "push_up": "Push-ups",
    "bicep_curl": "Biceps Curls (Dumbbell)",
    "shoulder": "Shoulder Press",
}

QUALITY_TO_LABEL = {
    "good": "Correct",
    "bad": "Incorrect",
}

FRAMES_PER_VIDEO = 26


def parse_subject_id(filename: str) -> str:
    """Extract subject identifier (e.g., 'subject_001') from Mendeley filename."""
    match = re.match(r"(subject_\d+)", filename, re.IGNORECASE)
    return match.group(1).lower() if match else "unknown"


def sample_frame_indices(total_frames: int, n_samples: int) -> list[int]:
    """
    Pick n_samples evenly spaced frame indices, trimming the first/last 5%
    of the clip to reduce setup/exit frames.
    """
    if total_frames <= 0:
        return []
    start = int(total_frames * 0.05)
    end = max(start + 1, int(total_frames * 0.95) - 1)
    count = min(n_samples, end - start + 1)
    indices = np.linspace(start, end, num=count, dtype=int)
    return sorted(set(indices.tolist()))


def build_column_names() -> list[str]:
    """Create ordered column names for metadata + 33 MediaPipe landmarks."""
    meta_cols = [
        "video_name",
        "subject_id",
        "view",
        "exercise",
        "form_quality",
        "target_label",
        "frame_idx",
        "pose_detected",
    ]
    landmark_cols = []
    for i in range(33):
        landmark_cols.extend([f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_vis"])
    return meta_cols + landmark_cols


def extract_dataset() -> None:
    if not MENDELEY_ROOT.exists():
        raise FileNotFoundError(f"Mendeley dataset directory not found: {MENDELEY_ROOT}")
    if not POSE_MODEL_PATH.exists():
        raise FileNotFoundError(f"PoseLandmarker model not found: {POSE_MODEL_PATH}")

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    video_entries = []
    for ex_dir, ex_name in EXERCISE_DIR_TO_APP_NAME.items():
        for qual_dir, qual_label in QUALITY_TO_LABEL.items():
            for view_dir in ["front", "side", "diagonal"]:
                pattern = str(MENDELEY_ROOT / ex_dir / qual_dir / view_dir / "*.mp4")
                for video_path in sorted(glob.glob(pattern)):
                    video_entries.append((video_path, ex_name, qual_dir, qual_label, view_dir))

    print(f"Found {len(video_entries)} videos across 4 exercises and 3 views.")

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )

    rows = []
    detected_count = 0
    undetected_count = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for vid_idx, (video_path, ex_name, qual_dir, qual_label, view_dir) in enumerate(
            video_entries, start=1
        ):
            video_name = os.path.basename(video_path)
            subject_id = parse_subject_id(video_name)
            target_label = f"{ex_name}_{qual_label}"

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"[WARN] Could not open video: {video_path}")
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            target_indices = sample_frame_indices(total_frames, FRAMES_PER_VIDEO)
            target_set = set(target_indices)
            max_target = max(target_set) if target_set else -1

            curr_idx = 0
            while curr_idx <= max_target:
                grabbed = cap.grab()
                if not grabbed:
                    break
                if curr_idx not in target_set:
                    curr_idx += 1
                    continue

                ret, frame = cap.retrieve()
                f_idx = curr_idx
                curr_idx += 1
                if not ret or frame is None:
                    continue

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect(mp_image)

                row = [
                    video_name,
                    subject_id,
                    view_dir,
                    ex_name,
                    qual_dir,
                    target_label,
                    f_idx,
                ]

                if result.pose_landmarks:
                    detected_count += 1
                    row.append(1)
                    for lm in result.pose_landmarks[0]:
                        row.extend([float(lm.x), float(lm.y), float(lm.z), float(lm.visibility)])
                else:
                    undetected_count += 1
                    row.append(0)
                    row.extend([np.nan] * (33 * 4))

                rows.append(row)

            cap.release()

            if vid_idx % 50 == 0 or vid_idx == len(video_entries):
                print(
                    f"Processed {vid_idx}/{len(video_entries)} videos | "
                    f"rows={len(rows)} (detected={detected_count}, undetected={undetected_count})"
                )

    columns = build_column_names()
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(OUTPUT_CSV_PATH, index=False)

    print("\n=== Extraction Summary ===")
    print(f"Saved raw CSV: {OUTPUT_CSV_PATH}")
    print(f"Total rows: {len(df)}, Total columns: {len(df.columns)}")
    print(f"Pose detected rows: {detected_count}, Undetected (NaN) rows: {undetected_count}")
    print("\nClass distribution (all rows):")
    print(df["target_label"].value_counts().sort_index())


if __name__ == "__main__":
    extract_dataset()

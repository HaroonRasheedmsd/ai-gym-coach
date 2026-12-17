"""
Phase 4: Feature Engineering & Data Preprocessing Pipeline
--------------------------------------------------------
Reads data/processed/raw_landmarks.csv, applies:
1. Missing-value removal (undetected poses / NaNs)
2. Low-confidence filtering (visibility < 0.65 on core exercise joints)
3. Feature engineering (hip-centroid translation, torso-height normalization,
   3D joint angles, normalized distances, torso inclination)
4. Extreme pose-explosion outlier filtering
5. Balanced stratified sampling to 12,500 frames (if > 12,500 clean rows)
6. LabelEncoder on the 8-class target variable
7. 80% / 20% Stratified train-test split
8. StandardScaler fit strictly on X_train (zero data leakage)

Outputs:
- data/processed/engineered_dataset.csv
- data/processed/X_train.csv, X_test.csv, y_train.csv, y_test.csv
- models/scaler.joblib, models/label_encoder.joblib, models/feature_names.joblib
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ml_pipeline.feature_engineering import (
    extract_features_from_array,
    get_feature_names,
    has_sufficient_visibility,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "raw_landmarks.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET_SAMPLES = 12500
RANDOM_STATE = 42


def preprocess_and_engineer() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw landmarks CSV not found: {RAW_CSV_PATH}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV_PATH)
    initial_count = len(df)
    print(f"[Step 1] Loaded raw_landmarks.csv: {initial_count} rows, {len(df.columns)} columns")

    # 1. Missing-value handling (undetected poses or NaN coordinates)
    landmark_cols = []
    for i in range(33):
        landmark_cols.extend([f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_vis"])

    df = df[df["pose_detected"] == 1].copy()
    after_detect = len(df)
    print(f"[Step 2] Dropped {initial_count - after_detect} undetected-pose rows -> {after_detect} remain")

    df = df.dropna(subset=landmark_cols).reset_index(drop=True)
    after_dropna = len(df)
    print(f"[Step 3] Dropped {after_detect - after_dropna} rows with NaN coordinates -> {after_dropna} remain")

    # 2. Visibility threshold (< 0.65) filtering & feature engineering
    raw_coords = df[landmark_cols].to_numpy(dtype=np.float64).reshape(-1, 33, 4)
    exercises = df["exercise"].tolist()

    keep_mask = [
        has_sufficient_visibility(raw_coords[idx], exercises[idx], min_vis=0.65)
        for idx in range(len(df))
    ]
    df = df[keep_mask].reset_index(drop=True)
    raw_coords = raw_coords[keep_mask]
    after_vis = len(df)
    print(
        f"[Step 4] Dropped {after_dropna - after_vis} low-visibility (< 0.65) rows -> {after_vis} remain"
    )

    # 3. Compute 145 engineered features per frame
    feature_names = get_feature_names()
    features_matrix = np.vstack(
        [extract_features_from_array(raw_coords[idx]) for idx in range(len(df))]
    )
    feat_df = pd.DataFrame(features_matrix, columns=feature_names)

    # 4. Duplicate & extreme outlier removal
    combined = pd.concat(
        [
            df[["video_name", "subject_id", "view", "exercise", "form_quality", "target_label", "frame_idx"]],
            feat_df,
        ],
        axis=1,
    )

    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=feature_names).reset_index(drop=True)
    after_dedup = len(combined)
    print(f"[Step 5] Removed {before_dedup - after_dedup} exact duplicate rows -> {after_dedup} remain")

    # Remove severe normalized coordinate explosions (|norm_x/y/z| > 8 torso heights)
    norm_coord_cols = [c for c in feature_names if c.startswith("norm_lm")]
    max_abs_coord = combined[norm_coord_cols].abs().max(axis=1)
    combined = combined[max_abs_coord <= 8.0].reset_index(drop=True)
    after_outlier = len(combined)
    print(
        f"[Step 6] Removed {after_dedup - after_outlier} extreme coordinate outlier rows -> {after_outlier} remain"
    )

    # 5. Balanced stratified downsampling to exactly 12,500 frames (if above target)
    if len(combined) > TARGET_SAMPLES:
        classes = sorted(combined["target_label"].unique())
        n_classes = len(classes)
        base_per_class = TARGET_SAMPLES // n_classes
        remainder = TARGET_SAMPLES % n_classes

        sampled_parts = []
        for idx, cls_name in enumerate(classes):
            cls_df = combined[combined["target_label"] == cls_name]
            n_take = base_per_class + (1 if idx < remainder else 0)
            n_take = min(n_take, len(cls_df))
            sampled_parts.append(cls_df.sample(n=n_take, random_state=RANDOM_STATE))

        combined = pd.concat(sampled_parts, axis=0).sample(
            frac=1.0, random_state=RANDOM_STATE
        ).reset_index(drop=True)
        print(f"[Step 7] Balanced stratified sample -> {len(combined)} total rows")

    # Save full engineered dataset before scaling
    engineered_path = PROCESSED_DIR / "engineered_dataset.csv"
    combined.to_csv(engineered_path, index=False)
    print(f"Saved engineered dataset to: {engineered_path}")
    print("\nFinal Class Distribution:")
    print(combined["target_label"].value_counts().sort_index())

    # 6. Label encode target variable
    label_encoder = LabelEncoder()
    X = combined[feature_names].to_numpy(dtype=np.float64)
    y = label_encoder.fit_transform(combined["target_label"].to_numpy())

    # 7. Stratified 80% train / 20% test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\n[Step 8] 80/20 Stratified Split -> X_train: {X_train.shape}, X_test: {X_test.shape}")

    # 8. StandardScaler fit strictly on X_train (no data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pd.DataFrame(X_train_scaled, columns=feature_names).to_csv(
        PROCESSED_DIR / "X_train.csv", index=False
    )
    pd.DataFrame(X_test_scaled, columns=feature_names).to_csv(
        PROCESSED_DIR / "X_test.csv", index=False
    )
    pd.DataFrame({"target": y_train}).to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    pd.DataFrame({"target": y_test}).to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    # Save preprocessing artifacts
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.joblib")
    joblib.dump(feature_names, MODELS_DIR / "feature_names.joblib")

    print("\nSaved preprocessing artifacts:")
    print(f"  - {MODELS_DIR / 'scaler.joblib'}")
    print(f"  - {MODELS_DIR / 'label_encoder.joblib'}")
    print(f"  - {MODELS_DIR / 'feature_names.joblib'}")


if __name__ == "__main__":
    preprocess_and_engineer()

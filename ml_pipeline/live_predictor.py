"""
Live ML Posture Predictor (Phase 8 Integration)
-----------------------------------------------
Loads the saved Random Forest classifier, StandardScaler, and LabelEncoder
from models/, extracts the exact same 145 features used during training,
smooths class probabilities across a short 5-frame rolling window, and
returns real-time posture classification + confidence.
"""

import json
import threading
from collections import deque
from pathlib import Path

import joblib
import numpy as np

from ml_pipeline.feature_engineering import (
    extract_features_from_array,
    has_sufficient_visibility,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

_ARTIFACTS_LOCK = threading.Lock()
_CACHED_ARTIFACTS = None


def preload_predictor_artifacts():
    """Load and cache ML model, scaler, and encoder once across threads."""
    global _CACHED_ARTIFACTS
    with _ARTIFACTS_LOCK:
        if _CACHED_ARTIFACTS is None:
            model = joblib.load(MODELS_DIR / "best_model.joblib")
            scaler = joblib.load(MODELS_DIR / "scaler.joblib")
            label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
            classes = list(label_encoder.classes_)

            meta_path = MODELS_DIR / "best_model_metadata.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                model_name = meta.get("best_model_name", type(model).__name__)
            else:
                model_name = type(model).__name__

            _CACHED_ARTIFACTS = (model, scaler, label_encoder, classes, model_name)
    return _CACHED_ARTIFACTS


class LivePosturePredictor:
    def __init__(self, smoothing_window: int = 5):
        (
            self.model,
            self.scaler,
            self.label_encoder,
            self.classes,
            self.model_name,
        ) = preload_predictor_artifacts()

        self._class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self._prob_history: deque[np.ndarray] = deque(maxlen=smoothing_window)
        self._last_exercise: str | None = None

    def reset(self) -> None:
        self._prob_history.clear()

    def predict(self, landmarks, selected_exercise: str) -> dict:
        if selected_exercise != self._last_exercise:
            self.reset()
            self._last_exercise = selected_exercise

        coords = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks],
            dtype=np.float64,
        )

        if not has_sufficient_visibility(coords, selected_exercise, min_vis=0.65):
            return {
                "ml_form_status": "Low Visibility",
                "ml_confidence": 0.0,
                "ml_predicted_class": "N/A",
                "ml_model_name": self.model_name,
            }

        features = extract_features_from_array(coords).reshape(1, -1)
        scaled = self.scaler.transform(features)
        probs = self.model.predict_proba(scaled)[0]

        self._prob_history.append(probs)
        avg_probs = np.mean(self._prob_history, axis=0)

        top_idx = int(np.argmax(avg_probs))
        predicted_class = self.classes[top_idx]

        correct_key = f"{selected_exercise}_Correct"
        incorrect_key = f"{selected_exercise}_Incorrect"

        if correct_key in self._class_to_idx and incorrect_key in self._class_to_idx:
            p_corr = float(avg_probs[self._class_to_idx[correct_key]])
            p_inc = float(avg_probs[self._class_to_idx[incorrect_key]])
            denom = p_corr + p_inc
            if denom > 1e-8:
                corr_ratio = p_corr / denom
                if corr_ratio >= 0.5:
                    form_status = "Correct"
                    conf_pct = round(corr_ratio * 100.0, 1)
                else:
                    form_status = "Incorrect"
                    conf_pct = round((1.0 - corr_ratio) * 100.0, 1)
            else:
                form_status = "Uncertain"
                conf_pct = 0.0
        else:
            # Fallback if an exercise outside the 4 ML classes (e.g., Lunges) is selected
            form_status = "Heuristic Only"
            conf_pct = round(float(avg_probs[top_idx]) * 100.0, 1)

        return {
            "ml_form_status": form_status,
            "ml_confidence": conf_pct,
            "ml_predicted_class": predicted_class,
            "ml_model_name": self.model_name,
        }

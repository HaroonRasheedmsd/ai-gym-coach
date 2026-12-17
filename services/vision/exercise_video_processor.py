import os
import threading

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from detectors.biceps_curl import BicepsCurlDetector
from detectors.pushup import PushUpDetector
from detectors.shoulder_press import ShoulderPressDetector
from detectors.squat import SquatDetector
from ml_pipeline.live_predictor import LivePosturePredictor
from services.config.workout_config import POSE_CONNECTIONS


class VideoProcessorClass:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest_metrics = None
        self._exercise_type = "Squats"

        model_path = os.path.join(os.getcwd(), "ml_models", "pose_landmarker_full.task")
        base_option = python.BaseOptions(model_asset_path=model_path)

        options = vision.PoseLandmarkerOptions(
            base_options=base_option,
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.7,
            min_pose_presence_confidence=0.7,
            min_tracking_confidence=0.7,
            output_segmentation_masks=False,
        )

        self._landmarker = vision.PoseLandmarker.create_from_options(options)

        self._detectors = {
            "Squats": SquatDetector(),
            "Push-ups": PushUpDetector(),
            "Biceps Curls (Dumbbell)": BicepsCurlDetector(),
            "Shoulder Press": ShoulderPressDetector(),
        }

        try:
            self._ml_predictor = LivePosturePredictor(smoothing_window=5)
        except Exception as e:
            print(f"[WARN] Could not load ML posture predictor: {e}")
            self._ml_predictor = None

        self._frame_timestamps_ms = 0

    def set_latest_metrics(self, metrics):
        with self._lock:
            self._latest_metrics = metrics.copy()

    def get_latest_metrics(self):
        with self._lock:
            return None if self._latest_metrics is None else self._latest_metrics.copy()

    def set_exercise(self, exercise_type):
        with self._lock:
            self._exercise_type = exercise_type

    def get_exercise(self):
        with self._lock:
            return self._exercise_type

    def _draw_skeleton(self, img, landmarks):
        h, w = img.shape[:2]

        for start_idx, end_idx in POSE_CONNECTIONS:
            p1 = landmarks[start_idx]
            p2 = landmarks[end_idx]

            if p1.visibility > 0.7 and p2.visibility > 0.7:
                cv2.line(
                    img,
                    (int(p1.x * w), int(p1.y * h)),
                    (int(p2.x * w), int(p2.y * h)),
                    (0, 255, 0),
                    4,
                )

        for lm in landmarks:
            if lm.visibility > 0.7:
                cv2.circle(
                    img,
                    (int(lm.x * w), int(lm.y * h)),
                    5,
                    (255, 0, 0),
                    -1,
                )

    def _draw_no_pose_warnings(self, img):
        cv2.putText(
            img,
            "NO POSE DETECTED - STEP INTO FRAME",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    def _draw_ml_overlay(self, img, metrics):
        status = metrics.get("ml_form_status", "N/A")
        conf = metrics.get("ml_confidence", 0.0)
        if status == "Correct":
            color = (0, 220, 0)
        elif status == "Incorrect":
            color = (0, 0, 255)
        else:
            color = (0, 200, 255)

        label = f"ML Posture: {status} ({conf:.1f}%)" if conf > 0 else f"ML Posture: {status}"
        cv2.putText(
            img,
            label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            color,
            2,
            cv2.LINE_AA,
        )

    def _draw_overlays(self, img, metrics, ex_type):
        self._draw_ml_overlay(img, metrics)
        h, _ = img.shape[:2]

        if ex_type == "Squats":
            text = f"DEPTH: {metrics['depth_status']} | REPS: {metrics['reps']}"
        elif ex_type == "Push-ups":
            text = f"BODY: {metrics['body_alignment']} | HIP: {metrics['hip_status']} | REPS: {metrics['reps']}"
        elif ex_type == "Biceps Curls (Dumbbell)":
            text = f"SWING: {metrics['swing_status']} | REPS: {metrics['reps']}"
        elif ex_type == "Shoulder Press":
            text = f"EXT: {metrics['extension_status']} | BACK: {metrics['back_arch_status']} | REPS: {metrics['reps']}"
        else:
            return

        cv2.putText(
            img,
            text,
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    def process_bgr_frame(self, image: np.ndarray, mirror: bool = True) -> np.ndarray:
        if mirror:
            image = cv2.flip(image, 1)
        image = np.ascontiguousarray(image, dtype=np.uint8)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        )

        self._frame_timestamps_ms += 30
        result = self._landmarker.detect_for_video(mp_image, self._frame_timestamps_ms)

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            self._draw_skeleton(image, landmarks)

            ex_type = self.get_exercise()
            detector = self._detectors.get(ex_type)

            if detector:
                metrics = detector.process(landmarks)

                if self._ml_predictor is not None:
                    ml_result = self._ml_predictor.predict(landmarks, ex_type)
                    metrics.update(ml_result)

                metrics["pose_detected"] = True
                self._draw_overlays(image, metrics, ex_type)
                self.set_latest_metrics(metrics)
        else:
            self._draw_no_pose_warnings(image)
            with self._lock:
                if self._latest_metrics is not None:
                    self._latest_metrics["pose_detected"] = False
                else:
                    self._latest_metrics = {"pose_detected": False}

        return image

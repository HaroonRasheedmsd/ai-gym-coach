import time
import streamlit as st


class VoicePipeline:
    def __init__(self, llm, tts):
        self.llm = llm
        self.tts = tts
        self.last_spoken_at = 0

    def _find_form_issue(self, exercise, metrics):
        if "issue" in metrics:
            return metrics["issue"]

        if exercise == "Squats":
            depth = metrics.get("depth_status", "")
            back_angle = metrics.get("back_angle", 180)

            if depth == "TOO HIGH":
                return "The user's squat is not deep enough — knees are not bending sufficiently."

            if isinstance(back_angle, (int, float)) and back_angle < 130:
                return "The user is leaning too far forward during the squat."

        elif exercise == "Push-ups":
            alignment = metrics.get("body_alignment", "")
            hip_status = metrics.get("hip_status", "")

            if alignment == "Poor Form":
                return "The user's body is not straight during the push-up."

            if hip_status == "SAGGING":
                return "The user's hips are sagging down during the push-up."

            if hip_status == "PIKED UP":
                return "The user's hips are too high — lower them to form a straight line."

        elif exercise == "Biceps Curls (Dumbbell)":
            swing = metrics.get("swing_status", "")
            shoulder = metrics.get("shoulder_status", "")

            if swing == "SWINGING":
                return "The user is swinging their torso during the curl — keep the body still."

            if shoulder == "ELBOW DRIFTING":
                return "The user's elbow is drifting away from their side during the curl."

        elif exercise == "Shoulder Press":
            back_arch = metrics.get("back_arch_status", "")

            if back_arch == "Excessive Arch":
                return "The user is arching their lower back excessively during the press."

            if back_arch == "Slight Arch":
                return "Slight back arch detected — encourage the user to brace their core."

        ml_status = metrics.get("ml_form_status", "")
        ml_conf = metrics.get("ml_confidence", 0.0)
        if ml_status == "Low Visibility":
            return "Some key body joints are not clearly visible — please step back into full view."

        if ml_status == "Incorrect" and isinstance(ml_conf, (int, float)) and ml_conf >= 60.0:
            return (
                f"ML posture classifier detected incorrect {exercise} form "
                f"({ml_conf:.0f}% confidence) — remind the user to slow down and keep clean alignment."
            )

        return None

    def process_event(self, event, exercise, metrics):
        issue = self._find_form_issue(exercise, metrics)
        now = time.time()

        is_major_event = event in [
            "workout_started",
            "set_completed",
            "workout_completed",
            "workout_ended_early",
        ]

        if not is_major_event:
            if not issue:
                return None

            if now - self.last_spoken_at < 5:
                return None

        try:
            text = self.llm.give_feedback(event, issue)
        except Exception:
            if event == "workout_started":
                text = f"Let's begin your {exercise} workout. Focus on controlled form!"
            elif event == "set_completed":
                text = f"Great job completing your {exercise} set!"
            elif event == "workout_completed":
                text = f"Workout complete! Great effort on your {exercise} session."
            elif event == "workout_ended_early":
                reps_done = metrics.get("reps", 0)
                if reps_done == 0:
                    text = "Workout ended with 0 reps. Ready whenever you want to start!"
                else:
                    text = f"Session stopped after {reps_done} reps. Good effort—see you next set!"
            elif issue:
                text = issue
            else:
                text = "Keep your posture aligned and controlled."

        try:
            voice = self.tts.speak(text)
        except Exception:
            voice = None

        self.last_spoken_at = now
        return voice, text


def autoplay_audio(audio_bytes):
    if not audio_bytes:
        return

    st.markdown("<style>[data-testid='stAudio'] {display: none;}</style>", unsafe_allow_html=True)
    st.audio(audio_bytes, format="audio/mp3", autoplay=True)

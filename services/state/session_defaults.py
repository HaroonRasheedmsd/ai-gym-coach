import streamlit as st


def initial_session_defaults():
    defaults = {
        "reps": 0,
        "target_sets": 0,
        "reps_per_set": 0,
        "sets_completed": 0,
        "current_set_reps": 0,
        "workout_completed": False,
        "last_notified_workout_complete": False,
        "last_saved_sets_completed": 0,
        "last_saved_reps": 0,
        "set_cycle_started_at": 0.0,

        # Workout plan (set before starting)
        "workout_started": False,
        "plan_exercise": "Squats",
        "plan_sets": 3,
        "plan_reps": 10,

        # Common Angles
        "knee_angle": 0,
        "back_angle": 0,
        "elbow_angle": 0,

        # Status fields
        "depth_status": "N/A",
        "body_alignment": "N/A",
        "hip_status": "N/A",
        "shoulder_status": "N/A",
        "swing_status": "N/A",
        "extension_status": "N/A",
        "back_arch_status": "N/A",

        # ML posture prediction fields
        "ml_form_status": "N/A",
        "ml_confidence": 0.0,
        "ml_predicted_class": "N/A",
        "ml_model_name": "Random Forest",
        "coach_feedback": "",
        "audio_to_play": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

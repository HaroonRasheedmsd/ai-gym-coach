import time
import streamlit as st
from services.config.workout_config import METRICS_FIELDS
from services.persistence.exercise_repository import add_exercise


def sync_processor_metrics(processor):
    if not processor:
        return

    exercise = st.session_state.get("exercise_type")
    if not exercise:
        return

    processor.set_exercise(exercise)
    latest_metrics = processor.get_latest_metrics()
    if not latest_metrics:
        return

    pose_detected = latest_metrics.get("pose_detected", True)
    st.session_state.pose_detected = pose_detected

    reps = latest_metrics.get("reps", 0) or 0
    st.session_state.reps = reps

    fields = METRICS_FIELDS.get(exercise)
    if not fields:
        return

    for key, default in fields.items():
        st.session_state[key] = latest_metrics.get(key, default)

    st.session_state.ml_form_status = latest_metrics.get("ml_form_status", "N/A")
    st.session_state.ml_confidence = latest_metrics.get("ml_confidence", 0.0)
    st.session_state.ml_predicted_class = latest_metrics.get("ml_predicted_class", "N/A")
    st.session_state.ml_model_name = latest_metrics.get("ml_model_name", "Random Forest")

    reps_per_set = st.session_state.get("reps_per_set", 0)
    target_sets = st.session_state.get("target_sets", 0)

    if reps_per_set > 0 and target_sets > 0:
        sets_completed = reps // reps_per_set
        current_set_reps = reps % reps_per_set
        workout_completed = sets_completed >= target_sets
    else:
        sets_completed = 0
        current_set_reps = 0
        workout_completed = False

    st.session_state.sets_completed = sets_completed
    st.session_state.current_set_reps = current_set_reps
    st.session_state.workout_completed = workout_completed

    last_saved_sets = st.session_state.get("last_saved_sets_completed", 0)

    if target_sets > 0 and reps_per_set > 0 and sets_completed > last_saved_sets:
        newly_completed = sets_completed - last_saved_sets
        now_ts = time.time()
        started_at = st.session_state.get("set_cycle_started_at", now_ts)
        time_taken = now_ts - started_at
        user_id = st.session_state.get("user_id", 0)

        saved_reps = newly_completed * reps_per_set
        add_exercise(user_id, exercise, saved_reps, newly_completed, time_taken)
        st.session_state.last_saved_reps = st.session_state.get("last_saved_reps", 0) + saved_reps

        if st.session_state.get("voice_pipeline"):
            result = st.session_state.voice_pipeline.process_event(
                event="set_completed",
                exercise=exercise,
                metrics=latest_metrics,
            )
            if result:
                st.session_state.audio_to_play, st.session_state.coach_feedback = result

        st.session_state.set_cycle_started_at = now_ts
        st.session_state.last_saved_sets_completed = sets_completed

    if workout_completed and not st.session_state.get("last_notified_workout_complete", False):
        st.session_state.last_notified_workout_complete = True

        if st.session_state.get("voice_pipeline"):
            result = st.session_state.voice_pipeline.process_event(
                event="workout_completed",
                exercise=exercise,
                metrics=latest_metrics,
            )
            if result:
                st.session_state.audio_to_play, st.session_state.coach_feedback = result

    if not pose_detected:
        if st.session_state.get("voice_pipeline"):
            result = st.session_state.voice_pipeline.process_event(
                event="no_pose_detected",
                exercise=exercise,
                metrics={"issue": "No pose detected! Please step back into the camera frame."},
            )
            if result:
                st.session_state.audio_to_play, st.session_state.coach_feedback = result
    elif st.session_state.get("voice_pipeline"):
        result = st.session_state.voice_pipeline.process_event(
            event="ongoing_form_check",
            exercise=exercise,
            metrics=latest_metrics,
        )
        if result:
            st.session_state.audio_to_play, st.session_state.coach_feedback = result


def save_remaining_workout_progress():
    """Persist any unsaved partial reps when ending a workout early."""
    total_reps = st.session_state.get("reps", 0)
    last_saved_reps = st.session_state.get("last_saved_reps", 0)
    unsaved_reps = total_reps - last_saved_reps
    if unsaved_reps > 0:
        user_id = st.session_state.get("user_id", 0)
        exercise = st.session_state.get("exercise_type", "Squats")
        started_at = st.session_state.get("set_cycle_started_at", time.time())
        time_taken = max(1.0, time.time() - started_at)
        add_exercise(user_id, exercise, unsaved_reps, 0, time_taken)
        st.session_state.last_saved_reps = total_reps

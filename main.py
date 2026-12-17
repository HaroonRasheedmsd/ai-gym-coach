import os
import time
import cv2
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from ml_pipeline.live_predictor import preload_predictor_artifacts
from services.auth.login_wall import render_login_wall
from services.coaching.llm import LLMCoach
from services.coaching.tts import TextToSpeech
from services.coaching.voice_pipeline import VoicePipeline, autoplay_audio
from services.config.workout_config import DEMO_VIDEOS, EXERCISE_OPTIONS
from services.persistence.exercise_repository import get_users_exercises, init_db
from services.state.session_defaults import initial_session_defaults
from services.tracking.metrics import save_remaining_workout_progress, sync_processor_metrics
from services.ui.style_loader import load_css
from services.vision.exercise_video_processor import VideoProcessorClass

load_dotenv()


@st.cache_resource
def _warm_ml_artifacts():
    preload_predictor_artifacts()
    return True


def _get_gemini_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        return api_key
    try:
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def _render_sidebar_metrics(placeholder) -> None:
    with placeholder.container():
        exercise = st.session_state.get("exercise_type")
        total_reps = st.session_state.get("reps", 0)
        current_set_reps = st.session_state.get("current_set_reps", 0)
        reps_per_set = st.session_state.get("reps_per_set", 0)
        sets_completed = st.session_state.get("sets_completed", 0)
        target_sets = st.session_state.get("target_sets", 0)

        st.subheader("Progress")
        st.metric("Total Reps", f"{total_reps}")
        st.metric("Current Set Reps", f"{current_set_reps} / {reps_per_set}")
        st.metric("Sets Completed", f"{sets_completed} / {target_sets}")

        st.divider()

        if exercise == "Squats":
            st.subheader("Squat Metrics")
            st.metric("Knee Angle", f"{st.session_state.knee_angle}°")
            st.metric("Back Angle", f"{st.session_state.back_angle}°")
            st.metric("Depth Status", st.session_state.depth_status)
        elif exercise == "Push-ups":
            st.subheader("Push-up Metrics")
            st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
            st.metric("Body Alignment", st.session_state.body_alignment)
            st.metric("Hip Position", st.session_state.hip_status)
        elif exercise == "Biceps Curls (Dumbbell)":
            st.subheader("Curl Metrics")
            st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
            st.metric("Shoulder Stability", st.session_state.shoulder_status)
            st.metric("Swing Detection", st.session_state.swing_status)
        elif exercise == "Shoulder Press":
            st.subheader("Shoulder Press Metrics")
            st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
            st.metric("Arm Extension", st.session_state.extension_status)
            st.metric("Back Arch", st.session_state.back_arch_status)

        st.divider()
        st.subheader(f"ML Posture ({st.session_state.get('ml_model_name', 'Random Forest')})")
        ml_conf = st.session_state.get("ml_confidence", 0.0)
        st.metric("ML Posture Status", st.session_state.get("ml_form_status", "N/A"))
        st.metric("Confidence", f"{ml_conf:.1f}%" if ml_conf > 0 else "N/A")
        st.caption(f"Predicted Class: {st.session_state.get('ml_predicted_class', 'N/A')}")


def _render_live_status(placeholder) -> None:
    pose_detected = st.session_state.get("pose_detected", False)
    reps = st.session_state.get("reps", 0)
    ml_status = st.session_state.get("ml_form_status", "N/A")
    ml_conf = st.session_state.get("ml_confidence", 0.0)

    with placeholder.container():
        c1, c2, c3 = st.columns(3)
        c1.metric("Reps", f"{reps}")
        c2.metric("Pose", "Detected" if pose_detected else "Not Detected")
        conf_txt = f"{ml_status} ({ml_conf:.0f}%)" if ml_conf > 0 else ml_status
        c3.metric("ML Form", conf_txt)


def _render_workout_history() -> None:
    st.divider()
    st.markdown("#### Workout History")

    user_id = st.session_state.get("user_id", 0)
    if isinstance(user_id, int):
        history_rows = get_users_exercises(user_id)
        arr = [
            {
                "Exercise": row["exercise_name"],
                "Reps": row["reps"],
                "Sets": row["sets"],
                "Time (sec)": row["time"],
                "Date": row["created_at"],
            }
            for row in history_rows
        ]

        df = pd.DataFrame(arr)
        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"]).dt.date
            agg_df = (
                df.groupby(["Exercise", "Date"])
                .agg({"Reps": "sum", "Sets": "sum", "Time (sec)": "sum"})
                .reset_index()
            )
            agg_df.index += 1
            st.table(agg_df, border="horizontal")
        else:
            st.info("No workout history found.")


def main():
    st.set_page_config(
        page_icon="🏋️‍♀️",
        page_title="AI Real-time GYM Coach",
        initial_sidebar_state="expanded",
        layout="centered",
    )

    load_css(os.path.join(os.getcwd(), "static", "style.css"))
    _warm_ml_artifacts()

    init_db()

    if not render_login_wall():
        return

    initial_session_defaults()

    if "voice_pipeline" not in st.session_state:
        try:
            api_key = _get_gemini_api_key()
            llm_coach = LLMCoach(gemini_api_key=api_key)
            tts = TextToSpeech()
            st.session_state.voice_pipeline = VoicePipeline(llm_coach, tts)
        except Exception:
            st.session_state.voice_pipeline = None

    workout_started = st.session_state.get("workout_started", False)
    sidebar_metrics_placeholder = None
    selected_plan_exercise = st.session_state.get("plan_exercise", "Squats")

    with st.sidebar:
        st.title("🏋️‍♂️ Apna AI Coach")

        if st.session_state.username:
            st.caption(f"👤 Login as {st.session_state.username}")

        st.divider()
        st.subheader("Workout Plan")

        if not workout_started:
            plan_exercise = st.selectbox("Exercise", options=EXERCISE_OPTIONS, key="plan_exercise")
            selected_plan_exercise = plan_exercise
            plan_sets = st.number_input("Sets", min_value=0, max_value=50, key="plan_sets", step=1)
            plan_reps = st.number_input("Reps per Set", min_value=0, max_value=50, key="plan_reps", step=1)

            st.markdown("")
            start_session_button = st.button("Start Workout", width="stretch", key="start_session_button")

            if start_session_button:
                st.session_state.exercise_type = plan_exercise
                st.session_state.target_sets = int(plan_sets)
                st.session_state.reps_per_set = int(plan_reps)
                st.session_state.reps = 0
                st.session_state.sets_completed = 0
                st.session_state.current_set_reps = 0
                st.session_state.workout_completed = False
                st.session_state.pose_detected = False
                st.session_state.coach_feedback = ""
                st.session_state.audio_to_play = None
                st.session_state.ml_form_status = "N/A"
                st.session_state.ml_confidence = 0.0
                st.session_state.ml_predicted_class = "N/A"
                st.session_state.workout_started = True
                st.session_state.set_cycle_started_at = time.time()
                st.session_state.last_saved_sets_completed = 0
                st.session_state.last_saved_reps = 0

                if st.session_state.voice_pipeline:
                    result = st.session_state.voice_pipeline.process_event(
                        event="workout_started",
                        exercise=plan_exercise,
                        metrics={},
                    )
                    if result:
                        st.session_state.audio_to_play, st.session_state.coach_feedback = result

                st.session_state.last_notified_workout_complete = False
                st.rerun()
        else:
            exercise = st.session_state.get("exercise_type")
            sets = st.session_state.get("target_sets")
            reps = st.session_state.get("reps_per_set")

            st.info(f"**{exercise}** -- {sets} Sets / {reps} Reps")
            end_session_button = st.button("End Workout", key="end_session_button", width="stretch")

            if end_session_button:
                st.session_state.workout_started = False
                save_remaining_workout_progress()

                done_reps = st.session_state.get("reps", 0)
                done_sets = st.session_state.get("sets_completed", 0)
                target_sets = st.session_state.get("target_sets", 0)
                finished_all = target_sets > 0 and done_sets >= target_sets

                if st.session_state.voice_pipeline:
                    if finished_all:
                        result = st.session_state.voice_pipeline.process_event(
                            event="workout_completed",
                            exercise=exercise,
                            metrics={"reps": done_reps},
                        )
                    else:
                        result = st.session_state.voice_pipeline.process_event(
                            event="workout_ended_early",
                            exercise=exercise,
                            metrics={
                                "reps": done_reps,
                                "issue": (
                                    f"User stopped early after {done_reps} reps "
                                    f"({done_sets} of {target_sets} sets completed)."
                                ),
                            },
                        )
                    if result:
                        st.session_state.audio_to_play, st.session_state.coach_feedback = result

                st.rerun()

        if workout_started:
            st.divider()
            sidebar_metrics_placeholder = st.empty()
            _render_sidebar_metrics(sidebar_metrics_placeholder)

    st.title("AI Real-time GYM Coach")
    st.markdown("#### Real-time pose detection with proactive AI voice coaching")

    audio_placeholder = st.empty()
    coach_placeholder = st.empty()

    if st.session_state.get("audio_to_play"):
        with audio_placeholder.container():
            autoplay_audio(st.session_state.audio_to_play)
        st.session_state.audio_to_play = None

    if st.session_state.get("coach_feedback"):
        with coach_placeholder.container():
            st.success(f"🤖 **Coach:** {st.session_state.coach_feedback}")

    if not workout_started:
        st.markdown(
            """
            <div style="
                border: 10px dashed #444;
                border-radius: 0px;
                padding: 40px 28px;
                text-align: center;
                color: #888;
                margin-top: 24px;
                margin-bottom: 20px;
            ">
                <h2 style="color:#ccc; margin-bottom:8px;">👈 Set your workout plan</h2>
                <p style="font-size:1.05rem;">
                    Choose your exercise, sets and reps in the sidebar,<br>
                    then click <strong>Start Workout</strong> to activate the camera and AI coach.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        demo_path = DEMO_VIDEOS.get(selected_plan_exercise)
        if demo_path and os.path.exists(demo_path):
            with st.expander(f"📹 Watch {selected_plan_exercise} Form Demo", expanded=False):
                st.video(demo_path)

        _render_workout_history()
        return

    exercise = st.session_state.get("exercise_type", "Squats")
    processor = VideoProcessorClass()
    processor.set_exercise(exercise)

    live_status_placeholder = st.empty()
    _render_live_status(live_status_placeholder)
    frame_placeholder = st.empty()
    _render_workout_history()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        cap.release()
        st.error("Could not open your webcam. Please close any app using the camera and try again.")
        return

    try:
        frame_counter = 0
        while st.session_state.get("workout_started", False):
            ret, frame = cap.read()
            if not ret:
                st.warning("Camera frame dropped. Reconnecting...")
                time.sleep(0.05)
                continue

            processed_bgr = processor.process_bgr_frame(frame, mirror=True)
            processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(processed_rgb, channels="RGB", width="stretch")

            frame_counter += 1
            if frame_counter % 3 == 0:
                sync_processor_metrics(processor)
                _render_live_status(live_status_placeholder)
                if sidebar_metrics_placeholder is not None:
                    _render_sidebar_metrics(sidebar_metrics_placeholder)
                if st.session_state.get("audio_to_play"):
                    with audio_placeholder.container():
                        autoplay_audio(st.session_state.audio_to_play)
                    st.session_state.audio_to_play = None
                if st.session_state.get("coach_feedback"):
                    with coach_placeholder.container():
                        st.success(f"🤖 **Coach:** {st.session_state.coach_feedback}")
    finally:
        cap.release()


if __name__ == "__main__":
    main()

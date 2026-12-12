import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import tempfile

import plotly.express as px
import streamlit as st

from services.video_processor import (
    analyze_video,
    annotate_repetition_phases,
)
from services.repetition import detect_repetitions
from services.assessment import assess_video


st.set_page_config(
    page_title="Squat Analysis AI",
    page_icon="🏋️",
    layout="wide",
)

st.title("Squat Analysis AI")
st.caption("Evidence-grounded analysis of barbell squat videos.")

with st.expander("How the assessment works"):
    st.markdown("""
    - **Observed:** body landmarks, joint-angle estimates and movement timing.
    - **Interpreted:** what those observations may indicate.
    - **Assessed:** whether available evidence supports a reference-based conclusion.

    If the footage does not support a conclusion, the criterion is marked
    **Cannot assess** rather than being given an invented score.
    """)

uploaded_file = st.file_uploader(
    "Upload a side-view squat video",
    type=["mp4", "mov", "avi", "m4v"],
    help="Keep the lifter visible from shoulder to ankle.",
)

if uploaded_file:
    file_size_mb = uploaded_file.size / (1024 * 1024)
    st.write(f"File: **{uploaded_file.name}** · {file_size_mb:.1f} MB")

    if file_size_mb > 200:
        st.error("Maximum upload size is 200 MB.")
        st.stop()

    if st.button("Analyze squat video", type="primary"):
        progress = st.progress(0, text="Preparing video...")
        status = st.empty()

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                work = Path(temp_dir)
                input_path = work / Path(uploaded_file.name).name
                output_path = work / "annotated_squat.mp4"

                input_path.write_bytes(uploaded_file.getvalue())

                status.info("Detecting body landmarks and measuring movement...")

                def update_progress(value):
                    progress.progress(
                        min(int(value * 75), 75),
                        text=f"Processing frames: {int(value * 100)}%",
                    )

                measurements, annotated_path, metadata = analyze_video(
                    str(input_path),
                    str(output_path),
                    progress_callback=update_progress,
                )

                progress.progress(80, text="Detecting repetitions...")
                repetitions = detect_repetitions(measurements)
                phase_video_path = str(
                    Path(annotated_path).with_name("annotated_with_phases.mp4")
                )

                annotate_repetition_phases(
                    annotated_path,
                    repetitions,
                    phase_video_path,
                )

                annotated_path = phase_video_path

                progress.progress(90, text="Generating assessment...")
                report = assess_video(measurements, repetitions)

                result = {
                    "filename": uploaded_file.name,
                    "metadata": metadata,
                    "measurements": measurements,
                    "repetitions": repetitions,
                    "report": report,
                    "video": Path(annotated_path).read_bytes(),
                    "measurements_csv": measurements.to_csv(index=False).encode(),
                    "repetitions_csv": repetitions.to_csv(index=False).encode(),
                    "report_json": json.dumps(
                        report, indent=2, ensure_ascii=False
                    ).encode("utf-8"),
                }

                st.session_state["analysis_result"] = result

            progress.progress(100, text="Analysis complete.")
            status.success("Video analysis completed.")

        except Exception as exc:
            progress.empty()
            status.error(f"Analysis failed: {exc}")
            st.exception(exc)


result = st.session_state.get("analysis_result")

if result:
    st.divider()
    st.header("Analysis results")
    st.caption(f"Uploaded video: {result['filename']}")

    metadata = result["metadata"]
    measurements = result["measurements"]
    repetitions = result["repetitions"]
    report = result["report"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Duration", f"{metadata['duration_seconds']:.1f} sec")
    c2.metric("Frames processed", metadata["processed_frames"])
    c3.metric(
        "Usable measurement frames",
        int((measurements["measurement_status"] == "measured").sum()),
    )
    c4.metric("Repetitions detected", len(repetitions))

    import base64
    import streamlit.components.v1 as components

    video_data = result["video"]

    if not isinstance(video_data, bytes):
        st.error(f"Expected video bytes, received {type(video_data).__name__}")
        st.stop()

    video_b64 = base64.b64encode(video_data).decode("ascii")

    video_html = f"""
    <!DOCTYPE html>
    <html>
    <body style="font-family: sans-serif; margin: 0;">
        <video id="squat-video" controls playsinline
            style="width: 100%; max-height: 600px; background: #111;">
            Your browser does not support HTML video.
        </video>

        <p>
            <a id="download-video" download="annotated_squat.mp4"
            style="display: inline-block; padding: 10px 16px;
                    background: #2563eb; color: white;
                    text-decoration: none; border-radius: 6px;">
                Download annotated MP4
            </a>
        </p>

        <script>
            const base64Data = "{video_b64}";
            const binary = atob(base64Data);
            const bytes = new Uint8Array(binary.length);

            for (let i = 0; i < binary.length; i++) {{
                bytes[i] = binary.charCodeAt(i);
            }}

            const blob = new Blob([bytes], {{ type: "video/mp4" }});
            const videoUrl = URL.createObjectURL(blob);

            document.getElementById("squat-video").src = videoUrl;
            document.getElementById("download-video").href = videoUrl;
        </script>
    </body>
    </html>
    """

    components.html(video_html, height=660, scrolling=False)

    st.divider()
    st.subheader("Repetition analysis")

    if repetitions.empty:
        st.warning(
            "No repetitions were detected by the current movement heuristic. "
            "This does not prove that no squat occurred."
        )
    else:
        st.dataframe(repetitions, use_container_width=True, hide_index=True)

        chart_data = measurements[
            measurements["measurement_status"] == "measured"
        ].copy()

        chart_data = chart_data.melt(
            id_vars=["timestamp_sec"],
            value_vars=["knee_angle", "hip_angle", "torso_angle"],
            var_name="measurement",
            value_name="angle_degrees",
        )

        fig = px.line(
            chart_data,
            x="timestamp_sec",
            y="angle_degrees",
            color="measurement",
            title="Estimated joint angles over time",
            labels={
                "timestamp_sec": "Time (seconds)",
                "angle_degrees": "Angle (degrees)",
                "measurement": "Measurement",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Reference-based findings")

    st.caption(
        f"{report['skill_name']} · Version {report['skill_version']}"
    )

    st.info(
        "Observations are descriptive. Technique verdicts are withheld "
        "when the available evidence or reference rules do not support them."
    )

    for rep in report["repetitions"]:
        with st.expander(
            f"Rep {rep['rep']} · {rep['start_sec']:.2f}s–{rep['end_sec']:.2f}s",
            expanded=True,
        ):
            st.write(f"Bottom position: **{rep['bottom_sec']:.2f}s**")

            for finding in rep["findings"]:
                st.markdown(f"**{finding['criterion']}**")
                st.caption(
                    "Status: "
                    + finding["assessment_status"].replace("_", " ").title()
                )
                st.write(finding["observation"])
                st.write("**Interpretation:** " + finding["interpretation"])

                if finding["evidence"]:
                    st.json(finding["evidence"])

                st.caption(
                    f"Reference: {finding['source_section']} · "
                    f"Page {finding['source_page']}"
                )

                if finding["feedback"]:
                    st.write("**Feedback:** " + finding["feedback"])

                if finding["limitation"]:
                    st.caption("Limitation: " + finding["limitation"])

                st.divider()

    st.subheader("Download analysis")

    d1, d2, d3 = st.columns(3)

    d1.download_button(
        "Assessment JSON",
        result["report_json"],
        file_name="squat_assessment.json",
        mime="application/json",
        use_container_width=True,
    )

    d2.download_button(
        "Measurements CSV",
        result["measurements_csv"],
        file_name="squat_measurements.csv",
        mime="text/csv",
        use_container_width=True,
    )

    d3.download_button(
        "Repetitions CSV",
        result["repetitions_csv"],
        file_name="squat_repetitions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("Technical limitations"):
        st.markdown("""
        - 2D pose estimates are sensitive to camera angle and occlusion.
        - Barbell path and midfoot balance are not tracked.
        - Stance width and medial/lateral knee tracking need another view.
        - Internal bracing and muscle recruitment cannot be measured.
        - Repetition detection uses heuristic knee-angle thresholds.
        - This is an experimental movement-analysis tool, not a validated
          technique-scoring or medical system.
        """)

st.divider()
st.caption("Experimental movement observations · Not medical advice.")

from pathlib import Path
import subprocess

import cv2
import mediapipe as mp
import pandas as pd

from services.geometry import calculate_angle, calculate_torso_angle

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

SIDES = {
    "left": {"shoulder": 11, "hip": 23, "knee": 25, "ankle": 27},
    "right": {"shoulder": 12, "hip": 24, "knee": 26, "ankle": 28},
}


def analyze_video(
    input_path: str,
    output_path: str,
    visibility_threshold: float = 0.6,
    progress_callback=None,
):
    """Analyze a video and return observations, annotated video and metadata."""

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or total_frames <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("The video has invalid frame, FPS or dimension information.")

    output_width = min(width, 960)
    output_height = int(height * output_width / width)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    intermediate_path = str(Path(output_path).with_suffix(".avi"))

    writer = cv2.VideoWriter(
        intermediate_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (output_width, output_height),
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create the annotated video.")

    observations = []

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:

            frame_number = 0

            while True:
                success, frame = cap.read()
                if not success:
                    break

                frame_number += 1
                frame = cv2.resize(frame, (output_width, output_height))
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb_frame)

                row = {
                    "frame": frame_number,
                    "timestamp_sec": round((frame_number - 1) / fps, 3),
                    "selected_side": None,
                    "measurement_status": "cannot_assess",
                    "hip_angle": None,
                    "knee_angle": None,
                    "torso_angle": None,
                    "nose_visibility": None,
                    "left_eye_visibility": None,
                    "right_eye_visibility": None,
                    "face_visible": False,
                }

                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark
                    nose_visibility = landmarks[0].visibility
                    left_eye_visibility = landmarks[2].visibility
                    right_eye_visibility = landmarks[5].visibility

                    row["nose_visibility"] = round(nose_visibility, 3)
                    row["left_eye_visibility"] = round(left_eye_visibility, 3)
                    row["right_eye_visibility"] = round(right_eye_visibility, 3)

                    row["face_visible"] = (
                        nose_visibility >= visibility_threshold
                        and (
                            left_eye_visibility >= visibility_threshold
                            or right_eye_visibility >= visibility_threshold
                        )
                    )
                    candidates = []

                    for side_name, indices in SIDES.items():
                        selected = {
                            name: landmarks[index]
                            for name, index in indices.items()
                        }
                        score = sum(
                            point.visibility for point in selected.values()
                        ) / len(selected)
                        candidates.append((score, side_name, selected))

                    _, side_name, selected = max(
                        candidates, key=lambda item: item[0]
                    )
                    row["selected_side"] = side_name

                    for name, landmark in selected.items():
                        row[f"{name}_visibility"] = round(
                            landmark.visibility, 3
                        )

                    required_visible = all(
                        selected[name].visibility >= visibility_threshold
                        for name in SIDES[side_name]
                    )

                    if required_visible:
                        points = {
                            name: (
                                landmark.x * output_width,
                                landmark.y * output_height,
                            )
                            for name, landmark in selected.items()
                        }

                        row["measurement_status"] = "measured"

                        for name, point in points.items():
                            row[f"{name}_x_norm"] = round(
                                point[0] / output_width, 6
                            )
                            row[f"{name}_y_norm"] = round(
                                point[1] / output_height, 6
                            )

                        row["hip_angle"] = calculate_angle(
                            points["shoulder"], points["hip"], points["knee"]
                        )
                        row["knee_angle"] = calculate_angle(
                            points["hip"], points["knee"], points["ankle"]
                        )
                        row["torso_angle"] = calculate_torso_angle(
                            points["shoulder"], points["hip"]
                        )

                    mp_drawing.draw_landmarks(
                        frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                    )

                    if row["measurement_status"] == "measured":
                        label = (
                            f"Knee: {row['knee_angle']:.1f} deg | "
                            f"Hip: {row['hip_angle']:.1f} deg | "
                            f"Torso: {row['torso_angle']:.1f} deg"
                        )
                    else:
                        label = "Low landmark visibility - measurements unavailable"

                    cv2.putText(
                        frame, label, (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA,
                    )
                else:
                    cv2.putText(
                        frame, "No pose detected", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA,
                    )

                observations.append(row)
                writer.write(frame)

                if progress_callback and (
                    frame_number % 5 == 0 or frame_number == total_frames
                ):
                    progress_callback(min(frame_number / total_frames, 1.0))

    finally:
        cap.release()
        writer.release()

    if not observations:
        raise ValueError("No video frames could be processed.")

    conversion = subprocess.run(
        [
            "ffmpeg", "-y", "-i", intermediate_path,
            "-an",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ],
        capture_output=True,
        text=True,
    )

    Path(intermediate_path).unlink(missing_ok=True)

    if conversion.returncode != 0:
        raise RuntimeError(
            "Could not convert annotated video to browser-compatible MP4: "
            + conversion.stderr[-1500:]
        )

    metadata = {
        "fps": fps,
        "total_frames": total_frames,
        "processed_frames": len(observations),
        "duration_seconds": round(len(observations) / fps, 2),
        "original_width": width,
        "original_height": height,
        "annotated_width": output_width,
        "annotated_height": output_height,
    }

    return pd.DataFrame(observations), str(output_path), metadata

def annotate_repetition_phases(
    input_path: str,
    repetitions: pd.DataFrame,
    output_path: str,
):
    """Add detected repetition phases to an already annotated video."""

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError("Could not open the annotated video for phase labeling.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid annotated video properties.")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    intermediate_path = str(Path(output_path).with_suffix(".avi"))

    writer = cv2.VideoWriter(
        intermediate_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create the phase-annotated video.")

    reps = repetitions.to_dict("records")
    frame_number = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            timestamp = frame_number / fps
            label = "NO REPETITION DETECTED"

            for rep in reps:
                start = float(rep["start_sec"])
                bottom = float(rep["bottom_sec"])
                end = rep["end_sec"]

                # An incomplete repetition continues to the video end.
                end = float(end) if pd.notna(end) else float("inf")

                if start <= timestamp <= end:
                    label = f"REP {int(rep['rep'])}"

                    if abs(timestamp - bottom) <= 0.10:
                        label += " - BOTTOM POSITION"
                    elif timestamp < bottom:
                        label += " - DESCENT"
                    else:
                        label += " - ASCENT"

                    break

            cv2.putText(
                frame,
                f"Time: {timestamp:.2f}s",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                frame,
                label,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)
            frame_number += 1

    finally:
        cap.release()
        writer.release()

    conversion = subprocess.run(
        [
            "ffmpeg", "-y", "-i", intermediate_path,
            "-an",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ],
        capture_output=True,
        text=True,
    )

    Path(intermediate_path).unlink(missing_ok=True)

    if conversion.returncode != 0:
        raise RuntimeError(
            "Could not encode phase-annotated MP4: "
            + conversion.stderr[-1500:]
        )

    return str(output_path)
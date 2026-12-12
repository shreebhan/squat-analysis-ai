import cv2
import mediapipe as mp
import pandas as pd

from services.geometry import calculate_angle, calculate_torso_angle

VIDEO = "sample_videos/Common_Sample.mp4"
OUTPUT = "sample_videos/measurements.csv"
VISIBILITY_THRESHOLD = 0.60

SIDES = {
    "LEFT": {"shoulder": 11, "hip": 23, "knee": 25, "ankle": 27},
    "RIGHT": {"shoulder": 12, "hip": 24, "knee": 26, "ankle": 28},
}

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS)
pose = mp.solutions.pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

rows = []
frame_number = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame_number += 1
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    row = {
        "frame": frame_number,
        "timestamp_sec": round((frame_number - 1) / fps, 3),
        "selected_side": None,
        "measurement_status": "cannot_assess",
        "hip_angle": None,
        "knee_angle": None,
        "torso_angle": None,
    }

    if result.pose_landmarks:
        landmarks = result.pose_landmarks.landmark
        candidates = []

        for side, indices in SIDES.items():
            points = {}
            visibilities = {}

            for name, index in indices.items():
                landmark = landmarks[index]
                points[name] = (landmark.x * width, landmark.y * height)
                visibilities[name] = landmark.visibility

                row[f"{side.lower()}_{name}_visibility"] = round(
                    landmark.visibility, 3
                )

            score = sum(visibilities.values()) / len(visibilities)
            candidates.append((score, side, points, visibilities))

        candidates.sort(reverse=True, key=lambda item: item[0])
        score, side, points, visibilities = candidates[0]

        row["selected_side"] = side
        row["side_visibility_score"] = round(score, 3)

        if all(v >= VISIBILITY_THRESHOLD for v in visibilities.values()):
            row["measurement_status"] = "measured"

            for name, point in points.items():
                row[f"{name}_x_norm"] = round(point[0] / width, 6)
                row[f"{name}_y_norm"] = round(point[1] / height, 6)

            row["hip_angle"] = calculate_angle(
                points["shoulder"], points["hip"], points["knee"]
            )
            row["knee_angle"] = calculate_angle(
                points["hip"], points["knee"], points["ankle"]
            )
            row["torso_angle"] = calculate_torso_angle(
                points["shoulder"], points["hip"]
            )

    rows.append(row)

cap.release()
pose.close()

df = pd.DataFrame(rows)
df.to_csv(OUTPUT, index=False)

measured = (df["measurement_status"] == "measured").sum()

print(f"Frames processed: {len(df)}")
print(f"Frames with usable measurements: {measured}")
print(f"Frames marked cannot assess: {len(df) - measured}")
print(f"Saved dataset: {OUTPUT}")
print("Coordinate columns added for shoulder, hip, knee and ankle.")

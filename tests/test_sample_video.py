import cv2
import mediapipe as mp
import numpy as np

video_path = "sample_videos/Common_Sample.mp4"

landmark_names = {
    "LEFT_SHOULDER": 11,
    "RIGHT_SHOULDER": 12,
    "LEFT_HIP": 23,
    "RIGHT_HIP": 24,
    "LEFT_KNEE": 25,
    "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27,
    "RIGHT_ANKLE": 28,
}

visibility = {name: [] for name in landmark_names}

cap = cv2.VideoCapture(video_path)
pose = mp.solutions.pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

while True:
    success, frame = cap.read()
    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
        for name, index in landmark_names.items():
            visibility[name].append(
                result.pose_landmarks.landmark[index].visibility
            )

cap.release()
pose.close()

print("\nAverage landmark visibility:")
for name, values in visibility.items():
    average = np.mean(values) if values else 0.0
    print(f"{name}: {average:.3f}")

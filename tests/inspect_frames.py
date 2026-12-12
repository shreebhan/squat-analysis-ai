import cv2
import mediapipe as mp

video = "sample_videos/Common_Sample.mp4"
cap = cv2.VideoCapture(video)

fps = cap.get(cv2.CAP_PROP_FPS)
duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps

pose = mp.solutions.pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

times = [0.5, duration / 2, duration - 0.5]
frames = []

for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    success, frame = cap.read()

    if success:
        result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if result.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS,
            )

        frames.append(cv2.resize(frame, (304, 540)))

cap.release()
pose.close()

if frames:
    cv2.imwrite("sample_videos/landmark_inspection.jpg",
                cv2.hconcat(frames))
    print("Saved sample_videos/landmark_inspection.jpg")
else:
    print("No frames generated")

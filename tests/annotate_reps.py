import cv2
import pandas as pd

VIDEO = "sample_videos/Common_Sample.mp4"
REPS = "sample_videos/repetitions.csv"
OUTPUT = "sample_videos/rep_verification.mp4"

reps = pd.read_csv(REPS).to_dict("records")

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

frame_number = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    t = frame_number / fps
    label = "No repetition detected"

    for rep in reps:
        start = rep["start_sec"]
        bottom = rep["bottom_sec"]
        end = rep["end_sec"]

        if start <= t <= end:
            label = f"REP {int(rep['rep'])}"

            if abs(t - bottom) <= 0.10:
                label += " - BOTTOM POSITION"
            elif t < bottom:
                label += " - DESCENT"
            else:
                label += " - ASCENT"

            break

    cv2.putText(
        frame, f"Time: {t:.2f}s", (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )
    cv2.putText(
        frame, label, (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
    )

    writer.write(frame)
    frame_number += 1

cap.release()
writer.release()

print(f"Saved verification video: {OUTPUT}")

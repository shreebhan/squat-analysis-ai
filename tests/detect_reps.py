import pandas as pd

INPUT = "sample_videos/measurements.csv"
OUTPUT = "sample_videos/repetitions.csv"

START_THRESHOLD = 150
END_THRESHOLD = 150
MIN_BOTTOM_ANGLE = 110

df = pd.read_csv(INPUT)
df = df[df["measurement_status"] == "measured"].copy()
df = df.sort_values("timestamp_sec").reset_index(drop=True)

df["knee_smooth"] = (
    df["knee_angle"].rolling(window=5, center=True, min_periods=1).median()
)

reps = []
active = False
start_idx = None
bottom_idx = None

for i, row in df.iterrows():
    angle = row["knee_smooth"]

    if not active and angle < START_THRESHOLD:
        active = True
        start_idx = i
        bottom_idx = i

    elif active:
        if angle < df.loc[bottom_idx, "knee_smooth"]:
            bottom_idx = i

        if angle > END_THRESHOLD:
            bottom_angle = df.loc[bottom_idx, "knee_smooth"]

            if bottom_angle < MIN_BOTTOM_ANGLE:
                reps.append({
                    "rep": len(reps) + 1,
                    "start_sec": df.loc[start_idx, "timestamp_sec"],
                    "bottom_sec": df.loc[bottom_idx, "timestamp_sec"],
                    "end_sec": row["timestamp_sec"],
                    "bottom_knee_angle": round(bottom_angle, 2),
                    "status": "complete",
                })

            active = False
            start_idx = None
            bottom_idx = None

if active:
    bottom_angle = df.loc[bottom_idx, "knee_smooth"]
    if bottom_angle < MIN_BOTTOM_ANGLE:
        reps.append({
            "rep": len(reps) + 1,
            "start_sec": df.loc[start_idx, "timestamp_sec"],
            "bottom_sec": df.loc[bottom_idx, "timestamp_sec"],
            "end_sec": None,
            "bottom_knee_angle": round(bottom_angle, 2),
            "status": "incomplete_video_ends_before_return",
        })

result = pd.DataFrame(reps)
result.to_csv(OUTPUT, index=False)

print(f"Repetitions detected: {len(result)}")
print(result.to_string(index=False) if not result.empty else "No repetitions detected")
print(f"\nSaved: {OUTPUT}")

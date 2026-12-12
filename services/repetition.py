import pandas as pd


def detect_repetitions(
    measurements: pd.DataFrame,
    start_threshold: float = 150,
    end_threshold: float = 150,
    min_bottom_angle: float = 110,
) -> pd.DataFrame:
    """Detect squat repetitions from measured knee-angle observations."""

    required = {"timestamp_sec", "knee_angle", "measurement_status"}
    missing = required - set(measurements.columns)
    if missing:
        raise ValueError(f"Missing measurement columns: {sorted(missing)}")

    df = measurements[
        measurements["measurement_status"] == "measured"
    ].copy()

    df = df.dropna(subset=["knee_angle", "timestamp_sec"])
    df = df.sort_values("timestamp_sec").reset_index(drop=True)

    columns = [
        "rep", "start_sec", "bottom_sec", "end_sec",
        "bottom_knee_angle", "status",
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    df["knee_smooth"] = (
        df["knee_angle"]
        .rolling(window=5, center=True, min_periods=1)
        .median()
    )

    reps = []
    active = False
    start_idx = None
    bottom_idx = None

    for i, row in df.iterrows():
        angle = row["knee_smooth"]

        if not active and angle < start_threshold:
            active = True
            start_idx = i
            bottom_idx = i

        elif active:
            if angle < df.loc[bottom_idx, "knee_smooth"]:
                bottom_idx = i

            if angle > end_threshold:
                bottom_angle = float(df.loc[bottom_idx, "knee_smooth"])

                if bottom_angle < min_bottom_angle:
                    reps.append({
                        "rep": len(reps) + 1,
                        "start_sec": float(df.loc[start_idx, "timestamp_sec"]),
                        "bottom_sec": float(df.loc[bottom_idx, "timestamp_sec"]),
                        "end_sec": float(row["timestamp_sec"]),
                        "bottom_knee_angle": round(bottom_angle, 2),
                        "status": "complete",
                    })

                active = False
                start_idx = None
                bottom_idx = None

    if active:
        bottom_angle = float(df.loc[bottom_idx, "knee_smooth"])
        if bottom_angle < min_bottom_angle:
            reps.append({
                "rep": len(reps) + 1,
                "start_sec": float(df.loc[start_idx, "timestamp_sec"]),
                "bottom_sec": float(df.loc[bottom_idx, "timestamp_sec"]),
                "end_sec": None,
                "bottom_knee_angle": round(bottom_angle, 2),
                "status": "incomplete_video_ends_before_return",
            })

    return pd.DataFrame(reps, columns=columns)

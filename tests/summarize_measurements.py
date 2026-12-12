import pandas as pd

df = pd.read_csv("sample_videos/measurements.csv")
df = df[df["measurement_status"] == "measured"].copy()

for column in ["hip_angle", "knee_angle", "torso_angle"]:
    valid = df.dropna(subset=[column])

    print(f"\n{column.upper()}")
    if valid.empty:
        print("No valid measurements")
        continue

    min_row = valid.loc[valid[column].idxmin()]
    max_row = valid.loc[valid[column].idxmax()]

    print(
        f"Minimum: {min_row[column]:.2f} degrees "
        f"at {min_row['timestamp_sec']:.2f}s"
    )
    print(
        f"Maximum: {max_row[column]:.2f} degrees "
        f"at {max_row['timestamp_sec']:.2f}s"
    )

print("\nANGLE PROGRESSION")
print(
    df.iloc[::15][
        ["timestamp_sec", "hip_angle", "knee_angle", "torso_angle"]
    ].round(2).to_string(index=False)
)

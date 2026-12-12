import json
from pathlib import Path

import pandas as pd


DEFAULT_SKILL_PATH = Path("skills/low_bar_back_squat.json")


def load_skill(skill_path=DEFAULT_SKILL_PATH):
    with open(skill_path, encoding="utf-8") as file:
        return json.load(file)


def make_finding(criterion, observation, interpretation, evidence,
                 status="cannot_assess", limitation=None):
    feedback_key = {
        "meets": "feedback_meets",
        "does_not_meet": "feedback_does_not_meet",
        "cannot_assess": "feedback_cannot_assess",
    }[status]

    return {
        "criterion_id": criterion["id"],
        "criterion": criterion["name"],
        "assessment_status": status,
        "source_page": criterion["source_page"],
        "source_section": criterion["source_section"],
        "observation": observation,
        "interpretation": interpretation,
        "evidence": evidence,
        "feedback": criterion.get(feedback_key),
        "limitation": limitation or criterion["limitations"],
    }


def assess_rep(rep, measurements, skill):
    start = float(rep["start_sec"])
    bottom = float(rep["bottom_sec"])
    end = rep.get("end_sec")

    if pd.isna(end):
        end = float(measurements["timestamp_sec"].max())
    else:
        end = float(end)

    window = measurements[
        (measurements["timestamp_sec"] >= start)
        & (measurements["timestamp_sec"] <= end)
        & (measurements["measurement_status"] == "measured")
    ].copy()

    bottom_rows = window[
        (window["timestamp_sec"] - bottom).abs() <= 0.06
    ]

    if window.empty:
        raise ValueError(f"No usable measurements for rep {rep['rep']}")

    face_visible_frames = 0
    face_visibility_ratio = None

    if "face_visible" in window.columns:
        face_visible_frames = int(
            window["face_visible"].fillna(False).astype(bool).sum()
        )
        face_visibility_ratio = face_visible_frames / len(window)

    findings = []

    for criterion in skill["criteria"]:
        cid = criterion["id"]
        evidence = []
        observation = ""
        interpretation = ""
        limitation = None

        if cid == "depth":
            if bottom_rows.empty:
                observation = "No reliable measurement at the detected bottom frame."
                interpretation = "The reference depth criterion cannot be evaluated."
            else:
                row = bottom_rows.iloc[0]
                hip_y = float(row["hip_y_norm"])
                knee_y = float(row["knee_y_norm"])

                evidence = [{
                    "timestamp_sec": float(row["timestamp_sec"]),
                    "hip_y_normalized": hip_y,
                    "knee_y_normalized": knee_y,
                    "hip_below_knee_center_proxy": hip_y > knee_y,
                }]

                observation = (
                    f"At {row['timestamp_sec']:.2f}s, the hip landmark "
                    f"was at normalized vertical position {hip_y:.3f}; "
                    f"the knee landmark was at {knee_y:.3f}."
                )
                interpretation = (
                    "This compares the hip with the knee center only. "
                    "It does not establish whether the hip joint passed "
                    "below the top of the patella."
                )

            limitation = (
                "The model detects the knee joint, not the top edge of "
                "the patella. Exact reference depth cannot be confirmed."
            )

        elif cid == "back_angle":
            values = window["torso_angle"].dropna()

            if not values.empty:
                min_idx = values.idxmin()
                max_idx = values.idxmax()
                min_row = window.loc[min_idx]
                max_row = window.loc[max_idx]
                bottom_row = (
                    bottom_rows.iloc[0] if not bottom_rows.empty else min_row
                )

                evidence = [{
                    "bottom_timestamp_sec": float(bottom_row["timestamp_sec"]),
                    "bottom_torso_angle_degrees": float(bottom_row["torso_angle"]),
                    "minimum_torso_angle_degrees": float(values.min()),
                    "minimum_timestamp_sec": float(min_row["timestamp_sec"]),
                    "maximum_torso_angle_degrees": float(values.max()),
                    "maximum_timestamp_sec": float(max_row["timestamp_sec"]),
                }]

                observation = (
                    f"Torso angle ranged from {values.min():.2f}° "
                    f"to {values.max():.2f}° during this repetition. "
                    f"At the bottom frame it was "
                    f"{bottom_row['torso_angle']:.2f}°."
                )
                interpretation = (
                    "This describes 2D torso inclination. The reference "
                    "does not specify a numerical acceptable-angle threshold, "
                    "so no technique verdict is assigned."
                )
            else:
                observation = "No valid torso-angle measurements were available."
                interpretation = "Torso position cannot be interpreted."

            limitation = (
                "The shoulder-to-hip line estimates 2D torso inclination. "
                "It does not measure spinal alignment, rigidity or loading."
            )

        elif cid == "hip_drive":
            if bottom_rows.empty:
                observation = "No reliable bottom-position frame was available."
                interpretation = "Hip movement during ascent cannot be evaluated."
            else:
                bottom_row = bottom_rows.iloc[0]
                end_row = window.iloc[-1]
                rise = (
                    float(bottom_row["hip_y_norm"])
                    - float(end_row["hip_y_norm"])
                )

                evidence = [{
                    "bottom_timestamp_sec": float(bottom_row["timestamp_sec"]),
                    "end_observation_timestamp_sec": float(end_row["timestamp_sec"]),
                    "bottom_hip_y_normalized": float(bottom_row["hip_y_norm"]),
                    "end_hip_y_normalized": float(end_row["hip_y_norm"]),
                    "upward_displacement_normalized": round(rise, 5),
                }]

                observation = (
                    f"The hip landmark moved upward by {rise:.4f} "
                    "normalized image units between the bottom and final "
                    "measured frame."
                )
                interpretation = (
                    "Upward hip displacement is consistent with the hips "
                    "rising during ascent. It does not establish muscle "
                    "recruitment, intent or the complete hip-drive pattern."
                )

            limitation = (
                "Hip displacement is a movement proxy only. Video cannot "
                "establish muscle recruitment, intent or the cause of movement."
            )

        else:
            unavailable = {
                "balance": (
                    "Barbell and foot midpoint positions are not tracked. "
                    "Bar-to-midfoot alignment cannot be evaluated."
                ),
                "stance": (
                    "The oblique view provides some visual evidence of stance, "
                    "but foot landmarks and reliable foot orientation measurements "
                    "are not available."
                ),
                "knee_tracking": (
                    "Hip and knee landmarks are tracked, but foot alignment "
                    "is not measured. Medial or lateral knee tracking "
                    "cannot be established."
                ),
                "eye_gaze": (
                    f"Face landmarks were visible in {face_visible_frames} "
                    f"of {len(window)} measured frames. Face visibility "
                    "does not establish eye-gaze direction."
                ),
                "bar_placement": (
                    "Bar position relative to the scapular spine is "
                    "not tracked reliably."
                ),
                "bracing": (
                    "Internal breathing and bracing are not directly "
                    "observable from this video."
                ),
            }

            observation = unavailable.get(
                cid, "Required evidence was not available."
            )

            if cid == "eye_gaze":
                evidence = [{
                    "face_visible_frames": face_visible_frames,
                    "measured_frames": len(window),
                    "face_visibility_ratio": (
                        round(face_visibility_ratio, 3)
                        if face_visibility_ratio is not None else None
                    ),
                }]

                limitation = (
                    "Face visibility is estimated from nose and eye landmark "
                    "visibility. The system does not estimate gaze direction "
                    "or the lifter's focal point."
                )

            elif cid == "stance":
                limitation = (
                    "An oblique view can provide useful visual evidence of "
                    "stance, but this implementation does not track both "
                    "feet or calculate stance width and toe angle."
                )

            elif cid == "knee_tracking":
                limitation = (
                    "The implementation tracks hip and knee landmarks but "
                    "does not track foot alignment sufficiently to establish "
                    "medial or lateral knee movement."
                )

            interpretation = (
                "The criterion remains unassessed. No positive or negative "
                "technique conclusion is justified by the available footage."
            )

        finding = make_finding(
            criterion=criterion,
            observation=observation,
            interpretation=interpretation,
            evidence=evidence,
            status="cannot_assess",
            limitation=limitation,
        )

        # Replace generic skill feedback when it conflicts with measured evidence.
        if cid == "depth" and evidence:
            finding["feedback"] = (
                "Hip and knee landmarks were measurable at the bottom position, "
                "but the top of the patella was not identified. Exact depth "
                "therefore remains unverified."
            )
        elif cid == "back_angle" and evidence:
            finding["feedback"] = (
                "Torso inclination was estimated from visible landmarks. "
                "No numerical reference threshold is available for a technique verdict."
            )
        elif cid == "hip_drive" and evidence:
            finding["feedback"] = (
                "Upward hip movement was observed during ascent. "
                "This does not establish muscle recruitment or the complete hip-drive pattern."
            )
        elif cid == "eye_gaze":
            finding["feedback"] = (
                "Face landmarks were visible, but actual eye-gaze direction "
                "could not be established."
            )
        elif cid == "stance":
            finding["feedback"] = (
                "The oblique view provides some stance information, but "
                "foot tracking is insufficient to verify stance width "
                "and toe angle."
            )
        elif cid == "knee_tracking":
            finding["feedback"] = (
                "Hip and knee movement was tracked, but foot alignment "
                "was not measured sufficiently to assess medial or "
                "lateral knee tracking."
            )

        findings.append(finding)

    return {
        "rep": int(rep["rep"]),
        "start_sec": start,
        "bottom_sec": bottom,
        "end_sec": end,
        "findings": findings,
    }


def assess_video(measurements, repetitions, skill_path=DEFAULT_SKILL_PATH):
    """Assess repetitions using only evidence from the supplied video."""

    if repetitions.empty:
        return {
            "skill_name": load_skill(skill_path)["skill_name"],
            "skill_version": load_skill(skill_path)["skill_version"],
            "reference_document": load_skill(skill_path)["reference"]["document"],
            "repetitions": [],
            "message": "No complete or partial squat repetitions were detected.",
        }

    skill = load_skill(skill_path)

    required = {
        "timestamp_sec", "measurement_status",
        "hip_y_norm", "knee_y_norm", "torso_angle",
    }
    missing = required - set(measurements.columns)
    if missing:
        raise ValueError(
            f"Measurements are missing assessment fields: {sorted(missing)}"
        )

    return {
        "skill_name": skill["skill_name"],
        "skill_version": skill["skill_version"],
        "reference_document": skill["reference"]["document"],
        "assessment_statuses": skill["assessment_statuses"],
        "repetitions": [
            assess_rep(rep, measurements, skill)
            for rep in repetitions.to_dict("records")
        ],
    }


def save_assessment(report, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return str(path)

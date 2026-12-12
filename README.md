# Squat Analysis AI

**Evidence-grounded analysis of barbell squat videos.**

Squat Analysis AI is an experimental, consumer-facing prototype that analyzes uploaded low-bar back squat videos. It uses computer vision to track body landmarks, identify repetitions, estimate joint angles and generate structured findings grounded in a versioned squat assessment skill.

The application prioritizes transparent evidence and conservative feedback: it distinguishes observable movement from interpretation and withholds technique verdicts when the available evidence is insufficient.

## 1. Product overview

Users can upload a squat video and receive:

- An annotated video showing tracked body landmarks and repetition phases.
- Detected repetitions, including descent, bottom and ascent.
- Estimated knee, hip and torso angles over time.
- Structured, repetition-specific assessment findings.
- Observations, interpretations, evidence, limitations and reference citations.
- Downloadable analysis results.

**Intended users:** Individuals interested in reviewing their squat movement and understanding observable movement patterns.

**Product principle:** Do not infer what the video cannot establish.

## 2. Technology stack

| Component | Technology |
|---|---|
| User interface | Streamlit |
| Pose estimation | MediaPipe Pose |
| Video processing | OpenCV |
| Numerical processing | NumPy, pandas |
| Visualizations | Plotly |
| Assessment logic | Python |
| Reusable assessment skill | Versioned JSON |

The prototype uses deterministic geometry and movement rules rather than an LLM to make technique decisions.

## 3. How it works

The application follows this processing pipeline:

1. **Video upload:** The user uploads a squat video.
2. **Frame processing:** OpenCV reads and processes the video.
3. **Pose estimation:** MediaPipe Pose estimates visible body landmarks.
4. **Movement measurements:** The application calculates joint angles and normalized landmark positions.
5. **Repetition detection:** Knee-angle patterns are used to identify repetitions and their movement phases.
6. **Video annotation:** Tracked landmarks and repetition-phase labels are added to the video.
7. **Reference-based assessment:** The assessment service evaluates available measurements against the versioned skill.
8. **Results:** The application presents charts, structured findings and downloadable outputs.

## 4. Project structure

```text
squat-analysis-ai/
├── app/
│   ├── __init__.py
│   └── main.py
├── services/
│   ├── __init__.py
│   ├── geometry.py
│   ├── video_processor.py
│   ├── repetition.py
│   └── assessment.py
├── skills/
│   └── low_bar_back_squat.json
├── tests/
│   ├── test_geometry.py
│   ├── test_sample_video.py
│   ├── detect_reps.py
│   ├── extract_measurements.py
│   ├── inspect_frames.py
│   ├── summarize_measurements.py
│   └── annotate_reps.py
├── sample_videos/
├── generated_videos/
├── reports/
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Assessment skill

The reusable assessment skill is stored at:

`skills/low_bar_back_squat.json`

It contains:

- Skill name and version.
- Assessment scope and evidence principles.
- Nine squat assessment criteria.
- Reference page and section for each criterion.
- Required evidence and measurement descriptions.
- Criterion-specific limitations and feedback guidance.
- Three defined assessment statuses:
  - `meets`
  - `does_not_meet`
  - `cannot_assess`

Each generated finding includes its criterion, observation, interpretation, evidence, feedback, limitation and source reference.

The current implementation is deliberately conservative. It reports `cannot_assess` rather than assigning unsupported technique verdicts.

## 6. Installation and setup

### Requirements

- Python 3.12 recommended.
- Git.
- A compatible environment for MediaPipe and OpenCV.
- Sufficient memory and processing capacity for video analysis.

### Clone the repository

```bash
git clone https://github.com/shreebhan/squat-analysis-ai
cd squat-analysis-ai
```

### Create a virtual environment

Linux / GitHub Codespaces:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Launch the application

```bash
streamlit run app/main.py
```

Streamlit will provide a local application URL. Open it in a browser to upload a video and run the analysis.

## 7. Test evidence

Two sample videos were processed successfully during development.

| Measurement | Sample 1 | Sample 2 |
|---|---:|---:|
| Video duration | 7.9 sec | 7.8 sec |
| Frames processed | 236 | 234 |
| Usable frames | 236 | 234 |
| Detected repetitions | 2 | 3 |
| Usable-frame ratio | 100% | 100% |

### Sample 1: Common_Sample.mp4

- Two repetitions detected.
- Both repetitions identified as complete.
- Joint-angle measurements generated.
- Face landmarks visible throughout measured repetition frames.
- Reference-based findings generated for all nine criteria.

### Sample 2: Squat_1.mp4

- Three repetitions detected.
- All 234 frames usable for measurement.
- Oblique camera view provided different visibility conditions.
- Face landmarks visible throughout measured repetition frames.
- Reference-based findings generated for all nine criteria.

These results demonstrate successful processing of the two supplied test videos. They do not establish general model accuracy or clinical validity.

## 8. Technical limitations

The prototype has important limitations:

- **2D pose estimation:** Measurements are sensitive to camera angle, perspective, occlusion and landmark estimation error.
- **Squat depth:** The system tracks the knee joint, not the top of the patella. Exact reference depth cannot be confirmed.
- **Balance:** Barbell path and bar-to-midfoot alignment are not tracked.
- **Back angle:** Torso inclination is estimated from a shoulder-to-hip line; spinal alignment and loading are not measured.
- **Hip drive:** Hip displacement is a movement proxy, not evidence of muscle recruitment or intent.
- **Stance:** Stance width and toe angle are not calculated.
- **Knee tracking:** Medial and lateral knee movement relative to the feet cannot be reliably established.
- **Eye gaze:** Face visibility does not establish actual eye-gaze direction.
- **Bar placement:** Bar position relative to the scapular spine is not tracked reliably.
- **Breathing and bracing:** Internal bracing and breathing cannot be established from video alone.
- **Repetition detection:** Repetition boundaries are based on heuristic knee-angle thresholds and require broader validation.

The application is an experimental movement-analysis tool. It is not a validated technique-scoring system, medical device or substitute for professional coaching.

## 9. Development approach and AI usage

AI-assisted development was used to support implementation, debugging, code organization, technical explanations and documentation.

The video-analysis pipeline and assessment decisions are implemented through Python, computer-vision libraries and explicit assessment logic.

The assessment skill is inspectable and versioned so that its criteria, source references and limitations can be reviewed independently.

## 10. Future improvements

Potential next development milestones include:

- Validation against a larger and more diverse set of squat videos.
- Improved camera-angle and occlusion handling.
- More reliable foot and barbell tracking.
- Additional camera views for stance and knee tracking.
- Validated, reference-backed decision rules for criteria where evidence is sufficient.
- Better confidence reporting and user guidance when a video is unsuitable.
- Expanded automated tests and performance benchmarks.

## 11. Project status

This is an experimental MVP demonstrating an end-to-end video-analysis workflow, reusable reference-based assessment logic and evidence-oriented reporting.

The current priority is to validate the existing workflow, document its limitations and make the prototype reproducible for evaluation.

---

**Experimental movement observations · Not medical advice.**
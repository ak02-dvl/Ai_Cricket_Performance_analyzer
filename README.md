# AI Cricket Performance Analyzer (CricketVision AI)

An AI- and computer-vision web application that analyzes cricket batting videos frame by frame using **YOLO**, **OpenCV**, **MediaPipe**, **Streamlit**, **Plotly**, and **ReportLab**.

- **Live App:** https://ai-cricket-performance-analyzer.streamlit.app
- **Repository:** https://github.com/ak02-dvl/Ai_Cricket_Performance_analyzer

## Key Features

- **Multi-Object Detection & Tracking:** Detects the batsman, bat, and ball using custom YOLO weights (`runs/detect/train-3/weights/best.pt` and `models/cricket_ball.pt`), paired with CSRT bat tracking fallback and temporal ball tracking.
- **Pose Estimation & Biomechanics:** Runs MediaPipe Pose on cropped batsman frames to compute smoothed joint angles with stance-aware evaluation for right- and left-handed batters.
- **Batting Phase State Machine:** Tracks `Waiting`, `Backlift`, `Downswing`, `Impact`, `Follow Through`, and `Recovery` after consecutive fresh ball detections.
- **Gated Impact Validity:** Combines `BatBallContactAnalyzer` (spatial proximity and IoU) with `ImpactDetector` (distance, confidence, confirmation frames, cooldown, and re-arm checks). Unconfirmed-impact clips surface as invalid (`ANALYSIS INVALID` / `NO CONFIRMED BAT-BALL IMPACT`) with scores locked to `N/A`.
- **8-View Streamlit Dashboard:** **Dashboard**, **Upload Video**, **Video Analysis**, **Performance Results**, **Technique Analysis**, **Footwork Analysis**, **Shot Analysis**, and **Reports and Downloads**.
- **Coaching Exports:** Generates structured JSON summaries and formatted PDF coaching reports via `pdf_generator.py`.

## How It Works

1. **Input:** Upload a local `.mp4`, `.avi`, or `.mov` file, or paste a video link (direct URL, public Google Drive link, or YouTube link locally).
2. **Detection & Tracking (`detection/`):** Locates the batsman, bat, and cricket ball per frame and updates trackers.
3. **Delivery Gate (`pipeline/analyzer.py`):** Arms phase tracking only after consecutive fresh ball detections.
4. **Pose & Biomechanics (`pose_estimation/`, `analysis/`):** Extracts landmarks, filters low-visibility joints, smooths angles, and computes stance-aware scores.
5. **Impact & Shot Evaluation:** Confirms bat-ball contact across frames, locks the impact snapshot, and evaluates technique, footwork, swing, and shot classification.
6. **Rendering & Export (`app.py`, `pdf_generator.py`):** Streams live annotated frames (inline Base64 JPEG for cloud stability) and exports JSON/PDF reports.

## Project Structure

```text
Ai_cricket_performance_analyzer/
├── app.py
├── pdf_generator.py
├── requirements.txt
├── packages.txt
├── .streamlit/
│   └── config.toml
├── pipeline/
│   └── analyzer.py
├── detection/
├── pose_estimation/
├── analysis/
├── utils/
├── models/
│   └── cricket_ball.pt
├── runs/
│   └── detect/
│       └── train-3/
│           └── weights/
│               └── best.pt
└── data/
    └── shot_labels_v40.csv
```

## Running Locally (Windows)

### Prerequisites
- **Python 3.11 or 3.12** (required for prebuilt `mediapipe==0.10.21` wheels retaining `mp.solutions`)
- **FFmpeg** (recommended for merging streams when downloading YouTube links)

### Setup & Run

```powershell
git clone [https://github.com/ak02-dvl/Ai_Cricket_Performance_analyzer.git](https://github.com/ak02-dvl/Ai_Cricket_Performance_analyzer.git)
cd Ai_Cricket_Performance_analyzer

python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Streamlit Community Cloud Notes

- **Main file path:** `app.py` (branch `main`)
- **Python version:** Select **3.11** or **3.12** under **Advanced settings** before deploying.
- **Key pins (`requirements.txt`):** `mediapipe==0.10.21`, `numpy<2`, and `opencv-python-headless==4.11.0.86`.
- **Linux system packages (`packages.txt`):** `libgl1`, `libglib2.0-0t64`, and `ffmpeg`.
- **YouTube links:** Shared datacenter IPs on Streamlit Cloud can trigger `HTTP Error 403: Forbidden` from YouTube; prefer local uploads or public Google Drive viewer links on the live app.

## Known Limitations

- **2D Projection Foreshortening:** Single-camera 2D angles can distort perceived limb extension during angled swings.
- **Occlusion:** Side-on views can hide back-side limbs and reduce joint coverage.
- **Motion Blur:** High-speed post-impact deliveries can cause temporary ball-detection dropouts.

## Regression Benchmarks

| Clip | Scenario | Expected Behavior |
| --- | --- | --- |
| `rohit.mp4` | Forward drive / stride | Confirms impact (~Frame 123), valid score (~83.4/100 avg), footwork > 0 |
| `vk.mp4` | Defensive shot / side occlusion | Confirms impact (~Frame 35), valid score (~72.7/100), JSON & PDF export |
| `no.mp4` | No bat-ball contact | 0 impact events, `ANALYSIS INVALID`, scores locked to `N/A` |
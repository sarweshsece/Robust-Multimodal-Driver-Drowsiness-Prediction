# Robust Multimodal Driver Drowsiness Prediction System

Python-based AI system that detects and predicts driver drowsiness from pre-recorded driving videos using computer vision, temporal behavioral analysis, and Kalman Filter-based face tracking.

## Features

- **Video / webcam input** with real-time visualization
- **Face detection** (YOLOv8 with MediaPipe fallback)
- **MediaPipe FaceMesh** landmarks (eyes, mouth)
- **EAR** (Eye Aspect Ratio) and blink counting
- **MAR** (Mouth Aspect Ratio) and yawn detection
- **Head pose** estimation (left, right, up, down, forward)
- **Kalman Filter** face tracking during occlusions / missed detections
- **Temporal buffers** for behavioral pattern analysis
- **Rule-based drowsiness levels**: Normal, Mild, Moderate, Severe
- **Alerts**: on-screen warnings and alarm sound for severe drowsiness
- **CNN + LSTM** model scaffold for future deep-learning extension

## Project Structure

```
├── dataset/          # Training data (future)
├── videos/           # Place input driving videos here
├── models/           # YOLO / LSTM weight files
├── outputs/          # Saved videos and alarm assets
├── src/
│   ├── main.py
│   ├── face_detection.py
│   ├── landmarks.py
│   ├── ear.py
│   ├── mar.py
│   ├── head_pose.py
│   ├── kalman_tracker.py
│   ├── temporal_analysis.py
│   ├── drowsiness_detector.py
│   ├── cnn_lstm_model.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Installation

```bash
cd "Robust Multimodal Driver Drowsiness Prediction"
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

On first run, YOLOv8 will download `yolov8n.pt` automatically. For face-specific detection, place a face-trained weights file in `models/` and pass `--yolo models/yolov8n-face.pt`.

## Usage

### Process a video

```bash
python -m src.main --video videos/your_drive.mp4
```

### Save annotated output

```bash
python -m src.main --video videos/your_drive.mp4 --save outputs/result.mp4
```

### Webcam (real-time)

```bash
python -m src.main --camera 0
```

### Optional CNN+LSTM weights

```bash
python -m src.main --video videos/test.mp4 --lstm-weights models/drowsiness_lstm.pt
```

Press **Q** or **Esc** to quit the preview window.

## Processing Pipeline

```
Recorded Video → Frame Extraction → Face Detection → FaceMesh Landmarks
    → EAR / MAR / Head Pose → Kalman Tracking → Temporal Buffer
    → Behavioral Analysis → (CNN+LSTM) → Classification → Alerts
```

## Drowsiness Classification

| Level | Indicators |
|-------|------------|
| Normal | Stable EAR, normal blink rate, no sustained yawning |
| Mild Fatigue | Elevated PERCLOS, occasional long blinks |
| Moderate Fatigue | Frequent yawns, abnormal blink rate, head nodding |
| Severe Drowsiness | Prolonged eye closure, high PERCLOS, repeated yawns |

## Configuration

Tune thresholds in module constructors:

| Module | Parameter | Default |
|--------|-----------|---------|
| `BlinkDetector` | `ear_threshold` | 0.22 |
| `YawnDetector` | `mar_threshold` | 0.6 |
| `FaceKalmanTracker` | `max_missed_frames` | 15 |
| `TemporalBehaviorBuffer` | `window_size` | 90 frames |

## Future: CNN + LSTM Training

1. Collect labeled frame sequences in `dataset/`.
2. Train `DrowsinessCNNLSTM` in `src/cnn_lstm_model.py`.
3. Save weights to `models/drowsiness_lstm.pt`.
4. Run inference with `--lstm-weights`.

## Requirements

- Python 3.9+
- Webcam or MP4/AVI video with visible driver face
- GPU optional (CUDA speeds up YOLO and PyTorch)

## License

Academic / educational use. Ensure compliance with local regulations when deploying driver monitoring systems.
"# Robust-Multimodal-Driver-Drowsiness-Prediction" 

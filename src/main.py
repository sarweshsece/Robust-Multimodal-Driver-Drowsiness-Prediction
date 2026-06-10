"""
Main entry point: video processing pipeline for driver drowsiness detection.

Usage:
    python -m src.main --video path/to/driving.mp4
    python -m src.main --video sample.mp4 --save outputs/result.mp4
    python -m src.main --camera 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Allow running as script or module
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cnn_lstm_model import DrowsinessPredictor
from src.drowsiness_detector import DrowsinessDetector
from src.ear import BlinkDetector
from src.face_detection import FaceDetector
from src.head_pose import HeadPoseEstimator
from src.kalman_tracker import FaceKalmanTracker
from src.landmarks import FaceLandmarkDetector
from src.mar import YawnDetector
from src.temporal_analysis import TemporalBehaviorBuffer
from src.utils import (
    AlarmPlayer,
    DrowsinessLevel,
    draw_bbox,
    draw_text,
    ensure_directories,
    resolve_video_path,
    resize_frame,
)


class DrowsinessPipeline:
    """End-to-end processing pipeline for a video or camera stream."""

    def __init__(
        self,
        video_path: str | None = None,
        camera_id: int | None = None,
        yolo_weights: str | None = None,
        lstm_weights: str | None = None,
        display: bool = True,
        save_path: str | None = None,
        frame_width: int = 960,
    ) -> None:
        ensure_directories()
        self.video_path = video_path
        self.camera_id = camera_id
        self.display = display
        self.save_path = save_path
        self.frame_width = frame_width

        self.face_detector = FaceDetector(model_path=yolo_weights, use_yolo=True)
        self.landmark_detector = FaceLandmarkDetector()
        self.kalman = FaceKalmanTracker()
        self.blink_detector = BlinkDetector()
        self.yawn_detector = YawnDetector()
        self.head_pose_estimator = HeadPoseEstimator()
        self.temporal_buffer = TemporalBehaviorBuffer()
        self.dl_predictor = DrowsinessPredictor(
            weights_path=Path(lstm_weights) if lstm_weights else None
        )
        self.drowsiness_detector = DrowsinessDetector(
            temporal_buffer=self.temporal_buffer,
            dl_predictor=self.dl_predictor,
        )
        self.alarm = AlarmPlayer()

    def run(self) -> int:
        cap = self._open_capture()
        if not cap.isOpened():
            print("Error: Could not open video source.")
            return 1

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.blink_detector.fps = fps
        self.temporal_buffer.fps = fps

        writer = None
        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = resize_frame(frame, self.frame_width)
                processed = self._process_frame(frame, fps)

                if self.save_path:
                    if writer is None:
                        h, w = processed.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            self.save_path, fourcc, fps, (w, h)
                        )
                    writer.write(processed)

                if self.display:
                    cv2.imshow("Driver Drowsiness Detection", processed)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break

                frame_count += 1
        finally:
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            self.face_detector.release()
            self.landmark_detector.release()

        print(f"Processed {frame_count} frames.")
        return 0

    def _open_capture(self) -> cv2.VideoCapture:
        if self.camera_id is not None:
            return cv2.VideoCapture(self.camera_id)
        path = resolve_video_path(self.video_path or "")
        return cv2.VideoCapture(str(path))

    def _process_frame(self, frame: np.ndarray, fps: float) -> np.ndarray:
        output = frame.copy()

        # Face detection + Kalman tracking
        raw_bbox = self.face_detector.detect_largest(frame)
        tracked_bbox = self.kalman.update(raw_bbox)
        kalman_predicting = self.kalman.using_prediction

        if tracked_bbox:
            color = (0, 165, 255) if kalman_predicting else (0, 255, 0)
            draw_bbox(
                output,
                tracked_bbox,
                color=color,
                label="Face (predicted)" if kalman_predicting else "Face",
            )

        # Landmarks within tracked ROI
        lm_result = None
        if tracked_bbox:
            lm_result = self.landmark_detector.process(frame, roi=tracked_bbox)
        else:
            lm_result = self.landmark_detector.process(frame)

        if lm_result is None or not lm_result.success:
            draw_text(output, "No face / landmarks", (10, 120), (0, 0, 255))
            return output

        landmarks = lm_result.landmarks
        self.landmark_detector.draw_eyes_mouth(output, landmarks)

        # EAR / MAR / Head pose
        blink_state = self.blink_detector.update(landmarks)
        yawn_state = self.yawn_detector.update(landmarks)
        head_pose = self.head_pose_estimator.estimate(landmarks, frame.shape)

        prolonged = self.blink_detector.prolonged_closure_frames()

        result = self.drowsiness_detector.evaluate(
            ear=blink_state.ear,
            mar=yawn_state.mar,
            eyes_closed=blink_state.eyes_closed,
            blink_rate=blink_state.blink_rate_per_min,
            yawn_count=yawn_state.yawn_count,
            prolonged_closure=prolonged,
            head_pose_direction=head_pose.direction,
            looking_away=head_pose.looking_away,
            pitch=head_pose.pitch,
        )

        if result.level == DrowsinessLevel.SEVERE:
            self.alarm.play()

        self.drowsiness_detector.draw_overlay(
            output,
            result,
            ear=blink_state.ear,
            mar=yawn_state.mar,
            blink_count=blink_state.blink_count,
            yawn_count=yawn_state.yawn_count,
            head_direction=head_pose.direction,
            kalman_predicting=kalman_predicting,
        )

        return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Robust Multimodal Driver Drowsiness Prediction System",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", "-v", type=str, help="Path to input video")
    source.add_argument("--camera", "-c", type=int, help="Webcam device ID")
    parser.add_argument("--save", "-s", type=str, default=None, help="Output video path")
    parser.add_argument("--yolo", type=str, default=None, help="YOLO weights path")
    parser.add_argument(
        "--lstm-weights",
        type=str,
        default=None,
        help="CNN+LSTM checkpoint (.pt)",
    )
    parser.add_argument("--no-display", action="store_true", help="Disable preview window")
    parser.add_argument("--width", type=int, default=960, help="Display frame width")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pipeline = DrowsinessPipeline(
        video_path=args.video,
        camera_id=args.camera,
        yolo_weights=args.yolo,
        lstm_weights=args.lstm_weights,
        display=not args.no_display,
        save_path=args.save,
        frame_width=args.width,
    )
    return pipeline.run()


if __name__ == "__main__":
    raise SystemExit(main())

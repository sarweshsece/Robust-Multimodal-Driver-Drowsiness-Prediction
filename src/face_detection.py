"""
Face detection using YOLOv8 with MediaPipe Face Detection fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]


class FaceDetector:
    """
    Detect driver face per frame.

    Primary: YOLOv8 (ultralytics). Fallback: MediaPipe Face Detection.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence: float = 0.5,
        use_yolo: bool = True,
    ) -> None:
        self.confidence = confidence
        self.use_yolo = use_yolo
        self._yolo = None
        self._mp_face = None

        if use_yolo:
            try:
                from ultralytics import YOLO

                weights = model_path or "yolov8n.pt"
                if model_path and Path(model_path).is_file():
                    weights = model_path
                self._yolo = YOLO(weights)
            except Exception as exc:
                print(f"[FaceDetector] YOLO init failed ({exc}); using MediaPipe fallback.")
                self.use_yolo = False

        if not self.use_yolo:
            self._init_opencv_fallback()

    def _init_opencv_fallback(self) -> None:
        import cv2
        self._mp_face = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect(self, frame: np.ndarray) -> List[BBox]:
        """Return list of face bounding boxes (x1, y1, x2, y2)."""
        if self.use_yolo and self._yolo is not None:
            return self._detect_yolo(frame)
        return self._detect_mediapipe(frame)

    def detect_largest(self, frame: np.ndarray) -> Optional[BBox]:
        boxes = self.detect(frame)
        if not boxes:
            return None
        return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

    def _detect_yolo(self, frame: np.ndarray) -> List[BBox]:
        results = self._yolo(frame, verbose=False, conf=self.confidence)
        boxes: List[BBox] = []
        h, w = frame.shape[:2]

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box[:4])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        return boxes

    def _detect_mediapipe(self, frame: np.ndarray) -> List[BBox]:
        if self._mp_face is None:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]
        detections = self._mp_face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        boxes: List[BBox] = []
        for (x, y, fw, fh) in detections:
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w - 1, x + fw), min(h - 1, y + fh)
            boxes.append((x1, y1, x2, y2))
        return boxes

    def draw(self, frame: np.ndarray, boxes: List[BBox], color=(0, 255, 0)) -> None:
        for bbox in boxes:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    def release(self) -> None:
        pass

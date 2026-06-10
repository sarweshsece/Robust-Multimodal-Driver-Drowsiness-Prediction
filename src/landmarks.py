"""
Facial landmark detection using MediaPipe FaceLandmarker (Tasks API).
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# MediaPipe FaceMesh landmark indices (478 landmarks with tasks API)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [61, 291, 13, 14, 78, 308]
MOUTH_INNER = [13, 14, 87, 317]
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_CORNER = 33
RIGHT_EYE_CORNER = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def _ensure_model() -> Path:
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not _MODEL_PATH.exists():
        print("[FaceLandmarker] Downloading model (~30 MB)...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[FaceLandmarker] Download complete.")
    return _MODEL_PATH


@dataclass
class LandmarkResult:
    landmarks: np.ndarray  # (N, 2) pixel coordinates
    raw_landmarks: object
    success: bool


class FaceLandmarkDetector:
    """Extract dense facial landmarks with MediaPipe FaceLandmarker (Tasks API)."""

    def __init__(
        self,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        model_path = _ensure_model()
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            running_mode=vision.RunningMode.IMAGE,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def process(
        self,
        frame: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[LandmarkResult]:
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
        import mediapipe as mp

        work = frame
        offset = (0, 0)
        if roi is not None:
            x1, y1, x2, y2 = roi
            work = frame[y1:y2, x1:x2]
            offset = (x1, y1)

        if work.size == 0:
            return None

        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        h, w = work.shape[:2]
        face_lm = result.face_landmarks[0]
        points = []
        for lm in face_lm:
            px = int(lm.x * w) + offset[0]
            py = int(lm.y * h) + offset[1]
            points.append([px, py])

        return LandmarkResult(
            landmarks=np.array(points, dtype=np.float32),
            raw_landmarks=face_lm,
            success=True,
        )

    @staticmethod
    def get_points(landmarks: np.ndarray, indices: List[int]) -> np.ndarray:
        return landmarks[indices]

    def draw_eyes_mouth(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        eye_color=(255, 255, 0),
        mouth_color=(0, 255, 255),
    ) -> None:
        for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
            if idx < len(landmarks):
                pt = tuple(landmarks[idx].astype(int))
                cv2.circle(frame, pt, 2, eye_color, -1)
        for idx in MOUTH_IDX:
            if idx < len(landmarks):
                pt = tuple(landmarks[idx].astype(int))
                cv2.circle(frame, pt, 2, mouth_color, -1)

    def release(self) -> None:
        self._landmarker.close()

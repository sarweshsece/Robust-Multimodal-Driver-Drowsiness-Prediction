"""
Kalman Filter-based face bounding box tracking.

Predicts face position during temporary detection failures and smooths jitter.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from filterpy.kalman import KalmanFilter


BBox = Tuple[int, int, int, int]  # x1, y1, x2, y2


class FaceKalmanTracker:
    """
    Tracks face center (cx, cy) and size (w, h) with constant-velocity model.

    State: [cx, cy, w, h, vx, vy, vw, vh]
  Measurement: [cx, cy, w, h]
    """

    def __init__(
        self,
        process_noise: float = 1e-2,
        measurement_noise: float = 1e-1,
        max_missed_frames: int = 15,
    ) -> None:
        self.max_missed_frames = max_missed_frames
        self.missed_frames = 0
        self.initialized = False

        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        self.kf.F = np.eye(8)
        for i in range(4):
            self.kf.F[i, i + 4] = 1.0  # position += velocity

        self.kf.H = np.zeros((4, 8))
        self.kf.H[0, 0] = 1
        self.kf.H[1, 1] = 1
        self.kf.H[2, 2] = 1
        self.kf.H[3, 3] = 1

        self.kf.P *= 10.0
        self.kf.R *= measurement_noise
        self.kf.Q[4:, 4:] *= process_noise
        self.kf.Q[:4, :4] *= process_noise * 0.1

        self._last_bbox: Optional[BBox] = None

    @staticmethod
    def _bbox_to_state(bbox: BBox) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        return np.array([cx, cy, w, h], dtype=float)

    @staticmethod
    def _state_to_bbox(state: np.ndarray) -> BBox:
        cx, cy, w, h = state[:4]
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        return (x1, y1, x2, y2)

    def reset(self) -> None:
        self.initialized = False
        self.missed_frames = 0
        self._last_bbox = None

    def update(self, bbox: Optional[BBox]) -> Optional[BBox]:
        """
        Update tracker with a detection, or None if face not detected.

        Returns smoothed/predicted bbox in image coordinates.
        """
        if bbox is not None:
            z = self._bbox_to_state(bbox)
            if not self.initialized:
                self.kf.x = np.zeros(8)
                self.kf.x[:4] = z
                self.initialized = True
            else:
                self.kf.predict()
                self.kf.update(z)
            self.missed_frames = 0
            self._last_bbox = self._state_to_bbox(self.kf.x)
            return self._last_bbox

        if not self.initialized:
            return None

        self.kf.predict()
        self.missed_frames += 1
        if self.missed_frames > self.max_missed_frames:
            self.reset()
            return None

        self._last_bbox = self._state_to_bbox(self.kf.x)
        return self._last_bbox

    @property
    def is_tracking(self) -> bool:
        return self.initialized and self.missed_frames <= self.max_missed_frames

    @property
    def using_prediction(self) -> bool:
        return self.missed_frames > 0

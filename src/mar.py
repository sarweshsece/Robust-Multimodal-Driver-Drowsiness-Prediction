"""
Mouth Aspect Ratio (MAR) computation and yawn detection.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np

from .landmarks import MOUTH_IDX


def mouth_aspect_ratio(mouth_points: np.ndarray) -> float:
    """
    MAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Uses 6 mouth landmarks in standard order.
    """
    if mouth_points.shape[0] < 6:
        return 0.0
    p1, p2, p3, p4, p5, p6 = mouth_points[:6]
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


@dataclass
class YawnState:
    mar: float
    yawning: bool
    yawn_count: int


class YawnDetector:
    """Detect yawns via sustained high MAR."""

    def __init__(
        self,
        mar_threshold: float = 0.6,
        consec_frames: int = 15,
        history_size: int = 120,
    ) -> None:
        self.mar_threshold = mar_threshold
        self.consec_frames = consec_frames
        self.mar_history: Deque[float] = deque(maxlen=history_size)

        self._open_counter = 0
        self._yawn_count = 0
        self._in_yawn = False

    def update(self, landmarks: np.ndarray) -> YawnState:
        mouth = landmarks[MOUTH_IDX]
        mar = mouth_aspect_ratio(mouth)
        self.mar_history.append(mar)

        yawning = mar >= self.mar_threshold
        if yawning:
            self._open_counter += 1
        else:
            if self._open_counter >= self.consec_frames and self._in_yawn:
                self._yawn_count += 1
            self._open_counter = 0
            self._in_yawn = False

        if yawning and self._open_counter >= self.consec_frames:
            self._in_yawn = True

        return YawnState(
            mar=mar,
            yawning=yawning and self._open_counter >= self.consec_frames // 2,
            yawn_count=self._yawn_count,
        )

    def mean_mar(self, window: int = 30) -> float:
        if not self.mar_history:
            return 0.0
        return float(np.mean(list(self.mar_history)[-window:]))

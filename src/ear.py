"""
Eye Aspect Ratio (EAR) computation and blink detection.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

import numpy as np

from .landmarks import LEFT_EYE_IDX, RIGHT_EYE_IDX


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    eye_points: 6 points in order [p1..p6]
    """
    if eye_points.shape[0] < 6:
        return 0.0
    p1, p2, p3, p4, p5, p6 = eye_points[:6]
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


@dataclass
class BlinkState:
    ear: float
    left_ear: float
    right_ear: float
    eyes_closed: bool
    blink_count: int
    blink_rate_per_min: float


class BlinkDetector:
    """
    Track EAR over time and count blinks using threshold + consecutive frames.
    """

    def __init__(
        self,
        ear_threshold: float = 0.22,
        consec_frames: int = 3,
        history_size: int = 120,
        fps: float = 30.0,
    ) -> None:
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.fps = fps
        self.ear_history: Deque[float] = deque(maxlen=history_size)
        self.blink_timestamps: Deque[float] = deque(maxlen=500)

        self._closed_counter = 0
        self._blink_count = 0
        self._frame_idx = 0
        self._was_closed = False

    def update(self, landmarks: np.ndarray) -> BlinkState:
        left = landmarks[LEFT_EYE_IDX]
        right = landmarks[RIGHT_EYE_IDX]
        left_ear = eye_aspect_ratio(left)
        right_ear = eye_aspect_ratio(right)
        ear = (left_ear + right_ear) / 2.0

        self.ear_history.append(ear)
        self._frame_idx += 1
        time_sec = self._frame_idx / self.fps

        eyes_closed = ear < self.ear_threshold
        if eyes_closed:
            self._closed_counter += 1
        else:
            if self._closed_counter >= self.consec_frames and self._was_closed:
                self._blink_count += 1
                self.blink_timestamps.append(time_sec)
            self._closed_counter = 0

        self._was_closed = eyes_closed

        blink_rate = self._compute_blink_rate(time_sec)

        return BlinkState(
            ear=ear,
            left_ear=left_ear,
            right_ear=right_ear,
            eyes_closed=eyes_closed,
            blink_count=self._blink_count,
            blink_rate_per_min=blink_rate,
        )

    def _compute_blink_rate(self, current_time: float, window_sec: float = 60.0) -> float:
        cutoff = current_time - window_sec
        recent = [t for t in self.blink_timestamps if t >= cutoff]
        if current_time <= 0:
            return 0.0
        duration = min(current_time, window_sec)
        if duration < 1e-3:
            return 0.0
        return len(recent) / duration * 60.0

    def prolonged_closure_frames(self, min_frames: int = 15) -> int:
        """Count consecutive frames with EAR below threshold at end of history."""
        count = 0
        for ear in reversed(self.ear_history):
            if ear < self.ear_threshold:
                count += 1
            else:
                break
        return count

    def mean_ear(self, window: int = 30) -> float:
        if not self.ear_history:
            return 1.0
        data = list(self.ear_history)[-window:]
        return float(np.mean(data))

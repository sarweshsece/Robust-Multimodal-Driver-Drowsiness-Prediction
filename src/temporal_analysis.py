"""
Temporal behavioral analysis: rolling buffers and pattern features.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

import numpy as np


@dataclass
class TemporalFeatures:
    mean_ear: float
    std_ear: float
    mean_mar: float
    perclos: float  # percentage eyelid closure
    blink_rate: float
    yawn_count: int
    head_nod_score: float
    looking_away_ratio: float
    feature_vector: np.ndarray


class TemporalBehaviorBuffer:
    """
    Store multi-frame histories for EAR, MAR, blink, and head pose.
    Compute aggregate behavioral features for drowsiness scoring.
    """

    def __init__(self, window_size: int = 90, fps: float = 30.0) -> None:
        self.window_size = window_size
        self.fps = fps
        self.ear_history: Deque[float] = deque(maxlen=window_size)
        self.mar_history: Deque[float] = deque(maxlen=window_size)
        self.blink_flags: Deque[int] = deque(maxlen=window_size)
        self.yawn_flags: Deque[int] = deque(maxlen=window_size)
        self.pitch_history: Deque[float] = deque(maxlen=window_size)
        self.yaw_history: Deque[float] = deque(maxlen=window_size)
        self.looking_away: Deque[int] = deque(maxlen=window_size)

    def push(
        self,
        ear: float,
        mar: float,
        eyes_closed: bool,
        yawning: bool,
        pitch: float,
        yaw: float,
        looking_away: bool,
    ) -> None:
        self.ear_history.append(ear)
        self.mar_history.append(mar)
        self.blink_flags.append(1 if eyes_closed else 0)
        self.yawn_flags.append(1 if yawning else 0)
        self.pitch_history.append(pitch)
        self.yaw_history.append(yaw)
        self.looking_away.append(1 if looking_away else 0)

    def compute_features(
        self,
        blink_rate: float,
        yawn_count: int,
        ear_threshold: float = 0.22,
    ) -> TemporalFeatures:
        ears = np.array(self.ear_history) if self.ear_history else np.array([1.0])
        mars = np.array(self.mar_history) if self.mar_history else np.array([0.0])

        mean_ear = float(np.mean(ears))
        std_ear = float(np.std(ears)) if len(ears) > 1 else 0.0
        mean_mar = float(np.mean(mars))
        perclos = float(np.mean([1 if e < ear_threshold else 0 for e in ears]))

        looking_away_ratio = (
            float(np.mean(self.looking_away)) if self.looking_away else 0.0
        )
        head_nod_score = self._head_nod_score()

        feature_vector = np.array(
            [
                mean_ear,
                std_ear,
                mean_mar,
                perclos,
                blink_rate / 30.0,
                yawn_count / 10.0,
                head_nod_score,
                looking_away_ratio,
            ],
            dtype=np.float32,
        )

        return TemporalFeatures(
            mean_ear=mean_ear,
            std_ear=std_ear,
            mean_mar=mean_mar,
            perclos=perclos,
            blink_rate=blink_rate,
            yawn_count=yawn_count,
            head_nod_score=head_nod_score,
            looking_away_ratio=looking_away_ratio,
            feature_vector=feature_vector,
        )

    def _head_nod_score(self) -> float:
        """Detect nodding (pitch decreasing then recovering)."""
        if len(self.pitch_history) < 10:
            return 0.0
        pitches = list(self.pitch_history)
        # High pitch values often mean looking down in OpenCV decompose
        downward = sum(1 for p in pitches[-15:] if p > 15) / max(len(pitches[-15:]), 1)
        return float(downward)

    def sequence_tensor(self, seq_len: Optional[int] = None) -> np.ndarray:
        """Build (seq_len, features) array for LSTM input."""
        length = seq_len or min(len(self.ear_history), self.window_size)
        if length == 0:
            return np.zeros((1, 8), dtype=np.float32)

        ears = list(self.ear_history)[-length:]
        mars = list(self.mar_history)[-length:]
        blinks = list(self.blink_flags)[-length:]
        yawns = list(self.yawn_flags)[-length:]
        pitches = list(self.pitch_history)[-length:]
        yaws = list(self.yaw_history)[-length:]
        away = list(self.looking_away)[-length:]

        seq = []
        for i in range(len(ears)):
            seq.append(
                [
                    ears[i],
                    mars[i],
                    blinks[i],
                    yawns[i],
                    pitches[i] / 90.0,
                    yaws[i] / 90.0,
                    away[i],
                    ears[i] * mars[i],
                ]
            )
        return np.array(seq, dtype=np.float32)

"""
Drowsiness prediction by fusing EAR, MAR, blink rate, head pose, and temporal features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .cnn_lstm_model import DrowsinessPredictor
from .temporal_analysis import TemporalBehaviorBuffer, TemporalFeatures
from .utils import COLORS, DrowsinessLevel, draw_text, level_color


@dataclass
class DrowsinessResult:
    level: DrowsinessLevel
    score: float  # 0=alert, 1=severe
    confidence: float
    message: str
    temporal: Optional[TemporalFeatures] = None
    dl_class: Optional[int] = None
    dl_probs: Optional[np.ndarray] = None


class DrowsinessDetector:
    """
    Rule-based fusion with optional CNN+LSTM override when weights are loaded.
    """

    LEVEL_ORDER = [
        DrowsinessLevel.NORMAL,
        DrowsinessLevel.MILD,
        DrowsinessLevel.MODERATE,
        DrowsinessLevel.SEVERE,
    ]

    def __init__(
        self,
        temporal_buffer: TemporalBehaviorBuffer,
        dl_predictor: Optional[DrowsinessPredictor] = None,
        use_dl_when_available: bool = True,
    ) -> None:
        self.buffer = temporal_buffer
        self.dl_predictor = dl_predictor
        self.use_dl_when_available = use_dl_when_available

    def evaluate(
        self,
        ear: float,
        mar: float,
        eyes_closed: bool,
        blink_rate: float,
        yawn_count: int,
        prolonged_closure: int,
        head_pose_direction: str,
        looking_away: bool,
        pitch: float,
    ) -> DrowsinessResult:
        self.buffer.push(
            ear=ear,
            mar=mar,
            eyes_closed=eyes_closed,
            yawning=mar > 0.55,
            pitch=pitch,
            yaw=0.0,
            looking_away=looking_away,
        )
        temporal = self.buffer.compute_features(
            blink_rate=blink_rate,
            yawn_count=yawn_count,
        )

        rule_score, rule_level = self._rule_based_score(
            temporal=temporal,
            prolonged_closure=prolonged_closure,
            blink_rate=blink_rate,
            yawn_count=yawn_count,
            eyes_closed=eyes_closed,
        )

        dl_class, dl_probs = None, None
        if (
            self.use_dl_when_available
            and self.dl_predictor
            and self.dl_predictor.is_ready
        ):
            seq = self.buffer.sequence_tensor(seq_len=30)
            dl_class, conf, dl_probs = self.dl_predictor.predict(seq)
            level = self.LEVEL_ORDER[min(dl_class, 3)]
            score = dl_class / 3.0
            return DrowsinessResult(
                level=level,
                score=score,
                confidence=conf,
                message=self._alert_message(level),
                temporal=temporal,
                dl_class=dl_class,
                dl_probs=dl_probs,
            )

        return DrowsinessResult(
            level=rule_level,
            score=rule_score,
            confidence=min(0.5 + rule_score * 0.5, 0.99),
            message=self._alert_message(rule_level),
            temporal=temporal,
            dl_class=dl_class,
            dl_probs=dl_probs,
        )

    def _rule_based_score(
        self,
        temporal: TemporalFeatures,
        prolonged_closure: int,
        blink_rate: float,
        yawn_count: int,
        eyes_closed: bool,
    ) -> Tuple[float, DrowsinessLevel]:
        score = 0.0

        # PERCLOS-style eyelid closure
        if temporal.perclos > 0.15:
            score += 0.25
        if temporal.perclos > 0.35:
            score += 0.25

        # Prolonged eye closure (frames)
        if prolonged_closure > 10:
            score += 0.2
        if prolonged_closure > 20:
            score += 0.25

        if eyes_closed:
            score += 0.1

        # Yawning
        if yawn_count >= 1:
            score += 0.1
        if yawn_count >= 2:
            score += 0.15

        # Abnormal blink rate (typical 15-30/min)
        if blink_rate < 8 or blink_rate > 40:
            score += 0.1

        # Head nod / looking away
        score += temporal.head_nod_score * 0.15
        score += temporal.looking_away_ratio * 0.1

        score = min(max(score, 0.0), 1.0)

        if score < 0.25:
            level = DrowsinessLevel.NORMAL
        elif score < 0.45:
            level = DrowsinessLevel.MILD
        elif score < 0.7:
            level = DrowsinessLevel.MODERATE
        else:
            level = DrowsinessLevel.SEVERE

        return score, level

    @staticmethod
    def _alert_message(level: DrowsinessLevel) -> str:
        messages = {
            DrowsinessLevel.NORMAL: "Status: Alert",
            DrowsinessLevel.MILD: "Warning: Mild fatigue detected",
            DrowsinessLevel.MODERATE: "Warning: Moderate fatigue - take a break",
            DrowsinessLevel.SEVERE: "ALERT: Severe drowsiness - stop driving!",
        }
        return messages[level]

    def draw_overlay(
        self,
        frame: np.ndarray,
        result: DrowsinessResult,
        ear: float,
        mar: float,
        blink_count: int,
        yawn_count: int,
        head_direction: str,
        kalman_predicting: bool = False,
    ) -> None:
        color = level_color(result.level)
        h = frame.shape[0]

        # Status banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        draw_text(frame, result.message, (10, 30), color, 0.75, 2)
        draw_text(
            frame,
            f"Level: {result.level.value} | Score: {result.score:.2f}",
            (10, 58),
            COLORS.white,
            0.55,
        )
        if kalman_predicting:
            draw_text(frame, "[Kalman prediction]", (10, 78), COLORS.cyan, 0.45)

        # Metrics panel
        y0 = h - 140
        draw_text(frame, f"EAR: {ear:.3f}", (10, y0), COLORS.cyan)
        draw_text(frame, f"MAR: {mar:.3f}", (10, y0 + 25), COLORS.cyan)
        draw_text(frame, f"Blinks: {blink_count}", (10, y0 + 50), COLORS.white)
        draw_text(frame, f"Yawns: {yawn_count}", (10, y0 + 75), COLORS.white)
        draw_text(frame, f"Pose: {head_direction}", (10, y0 + 100), COLORS.white)

        if result.temporal:
            draw_text(
                frame,
                f"PERCLOS: {result.temporal.perclos:.2f} | Blink/min: {result.temporal.blink_rate:.1f}",
                (250, y0),
                COLORS.white,
                0.5,
            )

        if result.level == DrowsinessLevel.SEVERE:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), color, 8)

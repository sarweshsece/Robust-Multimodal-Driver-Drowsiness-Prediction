"""
Head pose estimation using solvePnP with 3D facial model points.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from .landmarks import CHIN, LEFT_EYE_CORNER, NOSE_TIP, RIGHT_EYE_CORNER

# 3D model points (generic face model, units arbitrary)
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),  # nose tip
        (0.0, -63.6, -12.5),  # chin
        (-43.3, 32.7, -26.0),  # left eye
        (43.3, 32.7, -26.0),  # right eye
        (-28.9, -28.9, -24.1),  # left mouth
        (28.9, -28.9, -24.1),  # right mouth
    ],
    dtype=np.float64,
)

LANDMARK_IDS = [NOSE_TIP, CHIN, LEFT_EYE_CORNER, RIGHT_EYE_CORNER, 61, 291]


@dataclass
class HeadPose:
    pitch: float  # up/down (degrees)
    yaw: float  # left/right
    roll: float
    direction: str
    looking_away: bool


class HeadPoseEstimator:
    """Estimate head orientation from 2D landmarks."""

    def __init__(
        self,
        yaw_threshold: float = 25.0,
        pitch_threshold: float = 20.0,
    ) -> None:
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold

    def estimate(
        self,
        landmarks: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> HeadPose:
        h, w = frame_shape[:2]
        image_points = np.array(
            [landmarks[i] for i in LANDMARK_IDS],
            dtype=np.float64,
        )

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array(
            [
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, _ = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return HeadPose(0, 0, 0, "Forward", False)

        rotation_mat, _ = cv2.Rodrigues(rotation_vector)
        pose_mat = np.hstack((rotation_mat, np.zeros((3, 1), dtype=np.float64)))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(pose_mat)
        euler = euler.flatten()
        pitch = float(euler[0])
        yaw = float(euler[1])
        roll = float(euler[2])

        direction = self._classify_direction(pitch, yaw)
        looking_away = (
            abs(yaw) > self.yaw_threshold or abs(pitch) > self.pitch_threshold
        )

        return HeadPose(
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            direction=direction,
            looking_away=looking_away,
        )

    def _classify_direction(self, pitch: float, yaw: float) -> str:
        if abs(yaw) < self.yaw_threshold and abs(pitch) < self.pitch_threshold:
            return "Forward"
        if yaw > self.yaw_threshold:
            return "Looking Right"
        if yaw < -self.yaw_threshold:
            return "Looking Left"
        if pitch > self.pitch_threshold:
            return "Looking Down"
        if pitch < -self.pitch_threshold:
            return "Looking Up"
        return "Forward"

    def draw_axes(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        length: int = 80,
    ) -> None:
        """Draw 3D axes on nose tip for visualization."""
        nose = tuple(landmarks[NOSE_TIP].astype(int))
        cv2.circle(frame, nose, 4, (0, 0, 255), -1)
        # Simplified axis lines from euler would need projection; skip heavy draw

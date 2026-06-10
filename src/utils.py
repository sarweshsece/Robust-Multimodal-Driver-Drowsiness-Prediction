"""
Shared utilities: paths, drawing helpers, configuration, and audio alerts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

# Project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
VIDEOS_DIR = PROJECT_ROOT / "videos"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


class DrowsinessLevel(str, Enum):
    NORMAL = "Normal"
    MILD = "Mild Fatigue"
    MODERATE = "Moderate Fatigue"
    SEVERE = "Severe Drowsiness"


@dataclass
class Colors:
    """BGR color palette for overlays."""

    green: Tuple[int, int, int] = (0, 255, 0)
    yellow: Tuple[int, int, int] = (0, 255, 255)
    orange: Tuple[int, int, int] = (0, 165, 255)
    red: Tuple[int, int, int] = (0, 0, 255)
    white: Tuple[int, int, int] = (255, 255, 255)
    cyan: Tuple[int, int, int] = (255, 255, 0)
    blue: Tuple[int, int, int] = (255, 0, 0)


COLORS = Colors()


def ensure_directories() -> None:
    """Create standard project folders if missing."""
    for path in (DATASET_DIR, VIDEOS_DIR, MODELS_DIR, OUTPUTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def level_color(level: DrowsinessLevel) -> Tuple[int, int, int]:
    mapping = {
        DrowsinessLevel.NORMAL: COLORS.green,
        DrowsinessLevel.MILD: COLORS.yellow,
        DrowsinessLevel.MODERATE: COLORS.orange,
        DrowsinessLevel.SEVERE: COLORS.red,
    }
    return mapping[level]


def draw_text(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    color: Tuple[int, int, int] = COLORS.white,
    scale: float = 0.6,
    thickness: int = 2,
) -> None:
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_bbox(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = COLORS.green,
    label: str | None = None,
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        draw_text(frame, label, (x1, max(y1 - 8, 20)), color)


def resize_frame(frame: np.ndarray, width: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    scale = width / w
    return cv2.resize(frame, (width, int(h * scale)))


def generate_beep_wav(path: Path | None = None, duration_ms: int = 500) -> Path:
    """Create a simple alarm WAV file for severe drowsiness alerts."""
    import wave

    ensure_directories()
    out_path = path or (OUTPUTS_DIR / "alarm.wav")
    if out_path.exists():
        return out_path

    sample_rate = 22050
    frequency = 880
    n_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, False)
    audio = (0.5 * np.sin(2 * np.pi * frequency * t) * 32767).astype(np.int16)

    with wave.open(str(out_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    return out_path


class AlarmPlayer:
    """Play alarm sound on severe drowsiness (non-blocking where possible)."""

    def __init__(self, alarm_path: Path | None = None) -> None:
        self.alarm_path = alarm_path or generate_beep_wav()
        self._last_play_time = 0.0
        self._cooldown_sec = 3.0

    def play(self, force: bool = False) -> None:
        import time

        now = time.time()
        if not force and (now - self._last_play_time) < self._cooldown_sec:
            return
        self._last_play_time = now

        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(str(self.alarm_path))
            pygame.mixer.music.play()
        except Exception:
            try:
                import winsound

                winsound.PlaySound(str(self.alarm_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            except Exception:
                pass


def resolve_video_path(video_arg: str) -> Path:
    path = Path(video_arg)
    if path.is_file():
        return path
    candidate = VIDEOS_DIR / video_arg
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Video not found: {video_arg} (also checked {candidate})")


def save_output_video(
    frames_dir: Path,
    output_path: Path,
    fps: float,
    frame_size: Tuple[int, int],
) -> None:
    """Utility to stitch frames if batch export is needed."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
    for img_path in sorted(frames_dir.glob("*.jpg")):
        frame = cv2.imread(str(img_path))
        if frame is not None:
            writer.write(frame)
    writer.release()

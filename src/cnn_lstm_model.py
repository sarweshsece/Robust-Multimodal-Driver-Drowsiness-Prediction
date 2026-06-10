"""
CNN + LSTM architecture for future deep-learning drowsiness prediction.

CNN extracts frame-level visual features; LSTM models temporal sequences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class FrameCNN(nn.Module):
    """Lightweight CNN backbone for face ROI feature extraction."""

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class DrowsinessCNNLSTM(nn.Module):
    """
    Multimodal temporal model:
    - Optional CNN on face crops
    - LSTM on behavioral feature sequences
    - Fusion + classifier head
    """

    NUM_CLASSES = 4  # Normal, Mild, Moderate, Severe

    def __init__(
        self,
        behavioral_dim: int = 8,
        cnn_embedding: int = 128,
        lstm_hidden: int = 64,
        num_layers: int = 2,
        use_cnn: bool = False,
    ) -> None:
        super().__init__()
        self.use_cnn = use_cnn
        self.cnn = FrameCNN(cnn_embedding) if use_cnn else None

        lstm_input = behavioral_dim + (cnn_embedding if use_cnn else 0)
        self.lstm = nn.LSTM(
            input_size=lstm_input,
            hidden_size=lstm_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, self.NUM_CLASSES),
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        behavioral_seq: torch.Tensor,
        face_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        behavioral_seq: (B, T, behavioral_dim)
        face_seq: (B, T, 3, H, W) optional
        Returns logits and probabilities.
        """
        if self.use_cnn and face_seq is not None:
            b, t, c, h, w = face_seq.shape
            faces = face_seq.view(b * t, c, h, w)
            cnn_feat = self.cnn(faces).view(b, t, -1)
            x = torch.cat([behavioral_seq, cnn_feat], dim=-1)
        else:
            x = behavioral_seq

        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        logits = self.classifier(last_hidden)
        probs = self.softmax(logits)
        return logits, probs


class DrowsinessPredictor:
    """Wrapper for inference with trained weights."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DrowsinessCNNLSTM(use_cnn=False).to(self.device)
        self.model.eval()

        if weights_path and Path(weights_path).is_file():
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
            self._loaded = True
        else:
            self._loaded = False

    @property
    def is_ready(self) -> bool:
        return self._loaded

    def predict(
        self,
        sequence: np.ndarray,
    ) -> Tuple[int, float, np.ndarray]:
        """
        sequence: (T, F) behavioral features
        Returns class index, confidence, full probability vector.
        """
        if sequence.ndim == 2:
            sequence = sequence[np.newaxis, ...]

        tensor = torch.from_numpy(sequence).float().to(self.device)
        with torch.no_grad():
            _, probs = self.model(tensor)
        prob_np = probs.cpu().numpy()[0]
        class_idx = int(np.argmax(prob_np))
        confidence = float(prob_np[class_idx])
        return class_idx, confidence, prob_np

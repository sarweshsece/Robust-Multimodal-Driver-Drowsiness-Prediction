"""
Training script scaffold for CNN+LSTM drowsiness model.

Prepare dataset/ with:
  - sequences of shape (T, 8) behavioral features (from TemporalBehaviorBuffer)
  - labels 0-3 (Normal, Mild, Moderate, Severe)

Example:
    python models/train_cnn_lstm.py --epochs 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cnn_lstm_model import DrowsinessCNNLSTM


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CNN+LSTM drowsiness model")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", type=str, default="models/drowsiness_lstm.pt")
    return p.parse_args()


def synthetic_demo_loader(batch_size: int = 8) -> DataLoader:
    """Demo loader until real dataset is provided."""
    x = torch.randn(64, 30, 8)
    y = torch.randint(0, 4, (64,))
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DrowsinessCNNLSTM(use_cnn=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    loader = synthetic_demo_loader(args.batch_size)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs} loss={total_loss / len(loader):.4f}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"Saved weights to {out_path}")


if __name__ == "__main__":
    main()

"""LSTM detector (same architecture as in the manuscript) + flat-vector helpers."""
from __future__ import annotations

import torch
from torch import nn


class LSTMDetector(nn.Module):
    """Input (B, W, F) -> logit of P(theft at the last hour of the window).

    LSTM(128, sequences) -> Dropout(0.3) -> LSTM(64, last state) -> Dropout(0.3)
    -> Dense(64, ReLU) -> Dropout(0.2) -> Dense(1). The sigmoid is folded into
    BCEWithLogitsLoss during training and applied explicitly at inference."""

    def __init__(self, n_features: int, h1: int = 128, h2: int = 64, d: int = 64):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, h1, batch_first=True)
        self.drop1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(h1, h2, batch_first=True)
        self.drop2 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(h2, d)
        self.drop3 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(d, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        h = self.drop2(out[:, -1])
        h = self.drop3(torch.relu(self.fc1(h)))
        return self.fc2(h).squeeze(-1)


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def get_vector(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()


@torch.no_grad()
def set_vector(model: nn.Module, vec: torch.Tensor) -> None:
    # copy_ (not reassignment) keeps cuDNN's contiguous LSTM weight buffer intact
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.copy_(vec[i:i + n].view_as(p))
        i += n

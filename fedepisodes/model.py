"""Small CNN embedding backbone sized for single-GPU benchmark matrices."""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["SmallCNN"]


class SmallCNN(nn.Module):
    """A ResNet-10-class embedding network.

    Three conv blocks (32-64-128 channels) with BatchNorm, ReLU, and pooling,
    followed by adaptive pooling to 4x4 and a linear embedding projection.
    Adaptive pooling makes the backbone accept any input size >= 8.
    """

    def __init__(self, embed_dim: int = 64, in_channels: int = 3) -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1; got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Linear(128 * 4 * 4, self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        return self.fc(torch.flatten(z, 1))

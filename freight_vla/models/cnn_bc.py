"""CNN behavior-cloning baseline (no language).

Inputs: BEV image + state vector.
Output: continuous action chunk of shape [horizon, 2].
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv(in_c: int, out_c: int, k: int = 3, s: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, stride=s, padding=k // 2),
        nn.GroupNorm(min(8, out_c), out_c),
        nn.SiLU(),
    )


class CNNBackbone(nn.Module):
    """Small CNN for 64x64 inputs. ~80k params."""

    def __init__(self, in_channels: int = 3, out_dim: int = 128, image_size: int = 64):
        super().__init__()
        self.image_size = image_size
        self.stem = _conv(in_channels, 16, 3, 1)
        self.b1 = nn.Sequential(_conv(16, 32, 3, 2), _conv(32, 32, 3, 1))   # /2
        self.b2 = nn.Sequential(_conv(32, 64, 3, 2), _conv(64, 64, 3, 1))   # /4
        self.b3 = nn.Sequential(_conv(64, 128, 3, 2), _conv(128, 128, 3, 1))  # /8
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


class CNNBC(nn.Module):
    """CNN BC, no language."""

    name = "cnn_bc_no_language"

    def __init__(self, state_dim: int = 12, horizon: int = 10, action_dim: int = 2, image_size: int = 64):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.image_size = image_size

        self.cnn = CNNBackbone(in_channels=3, out_dim=128, image_size=image_size)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 64, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, horizon * action_dim),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor, **_unused) -> torch.Tensor:
        img_feat = self.cnn(image)
        st_feat = self.state_mlp(state)
        fused = torch.cat([img_feat, st_feat], dim=-1)
        out = self.head(fused)
        return out.view(-1, self.horizon, self.action_dim).tanh()  # actions in [-1, 1]

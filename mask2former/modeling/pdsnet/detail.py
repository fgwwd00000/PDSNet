"""High-resolution detail stream of PDS-Net (strides 2 / 4 / 8).

A light convolutional stream on the raw image runs in parallel with the frozen
DINOv3 semantic stream and recovers the fine structures that 16 x 16 patch tokens
cannot represent (idea of ViTMatte, Yao et al., Inf. Fusion 2024; DiveSeg computes a
1/4 CNN feature in its adapter but never uses it). The two streams only meet in the
decoder. GroupNorm everywhere, so small single-GPU batches are fine.
"""
from typing import Sequence, Tuple

import torch
import torch.nn as nn

from .utils import gn


class DWBlock(nn.Module):
    """Depth-wise 3x3 + point-wise MLP residual block."""

    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)
        self.norm = gn(c)
        self.pw1 = nn.Conv2d(c, 2 * c, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(2 * c, c, 1)

    def forward(self, x):
        return x + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class DetailStream(nn.Module):
    def __init__(self, channels: Sequence[int] = (32, 64, 128)):
        super().__init__()
        c0, c1, c2 = [int(c) for c in channels]
        self.channels = (c0, c1, c2)
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, 3, 2, 1, bias=False), gn(c0), nn.GELU(),
            nn.Conv2d(c0, c0, 3, 1, 1, bias=False), gn(c0), nn.GELU())
        self.s4 = nn.Sequential(nn.Conv2d(c0, c1, 3, 2, 1, bias=False), gn(c1), nn.GELU(), DWBlock(c1), DWBlock(c1))
        self.s8 = nn.Sequential(nn.Conv2d(c1, c2, 3, 2, 1, bias=False), gn(c2), nn.GELU(), DWBlock(c2), DWBlock(c2))

    def forward(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x_norm: ImageNet-normalised image (B, 3, H, W) -> (H2, H4, H8)."""
        h2 = self.stem(x_norm)
        h4 = self.s4(h2)
        h8 = self.s8(h4)
        return h2, h4, h8

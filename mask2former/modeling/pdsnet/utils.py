"""Small helpers shared by the PDS-Net modules."""
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HW = Tuple[int, int]
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)

# order of the typed degradation maps D produced by the estimator of DAFE
CAST, CONTRAST, BLUR = 0, 1, 2


def gn(c: int) -> nn.GroupNorm:
    """GroupNorm that works for any channel count (single-GPU friendly, no BatchNorm)."""
    g = 32 if c % 32 == 0 else (8 if c % 8 == 0 else 1)
    return nn.GroupNorm(g, c)


def conv_gn(cin: int, cout: int, k: int = 1, s: int = 1, act: bool = False) -> nn.Sequential:
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, bias=False), gn(cout)]
    if act:
        layers.append(nn.GELU())
    return nn.Sequential(*layers)


def crop_resize(img: torch.Tensor, valid_hw: Sequence[HW], size: int) -> torch.Tensor:
    """Resizes the valid (unpadded) region of every image to ``size x size``."""
    outs = []
    for i, (vh, vw) in enumerate(valid_hw):
        outs.append(F.interpolate(img[i:i + 1, :, :vh, :vw].float(), size=(size, size), mode="bilinear",
                                  align_corners=False, antialias=True))
    return torch.cat(outs, 0)


def paste_map(maps: torch.Tensor, valid_hw: Sequence[HW], feat_hw: HW, in_hw: HW) -> torch.Tensor:
    """Maps defined on the valid region of each image (any resolution) are resized and pasted into a
    zero canvas aligned with a feature map of size ``feat_hw`` (padded input canvas ``in_hw``)."""
    B, k = maps.shape[:2]
    Hl, Wl = int(feat_hw[0]), int(feat_hw[1])
    H, W = in_hw
    canvas = maps.new_zeros((B, k, Hl, Wl))
    for i, (vh, vw) in enumerate(valid_hw):
        hl = max(1, min(Hl, int(round(vh * Hl / H))))
        wl = max(1, min(Wl, int(round(vw * Wl / W))))
        canvas[i, :, :hl, :wl] = F.interpolate(maps[i:i + 1], size=(hl, wl), mode="bilinear",
                                               align_corners=False)[0]
    return canvas


def valid_sizes(batched_inputs: List[dict], image_sizes: Sequence[HW], min_side: int = 16) -> List[HW]:
    """Size of the real image content inside every (cropped / padded) input.

    The training mapper stores ``valid_hw`` (FixedSizeCrop pads small images); otherwise the
    image size before batch padding is used."""
    out = []
    for x, (h, w) in zip(batched_inputs, image_sizes):
        vh, vw = x.get("valid_hw", (h, w))
        vh = max(min(int(vh), int(h)), min(min_side, int(h)))
        vw = max(min(int(vw), int(w)), min(min_side, int(w)))
        out.append((vh, vw))
    return out

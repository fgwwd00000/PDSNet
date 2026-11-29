"""DAFE: degradation-aware feature enhancement (Module I of PDS-Net).

DAFE works on the four tapped token maps of the frozen DINOv3 encoder; nothing is
inserted into the encoder and no gradient flows through it.

1. Degradation estimator (light CNN on a thumbnail of the valid image region)
   -> global degradation code d and typed maps D = (colour cast, low contrast, blur).
   It is trained with a self-supervised *typed ranking* loss (adapted from RankIQA,
   Liu et al., ICCV 2017): a degradation of known type is applied inside a random
   smooth region; inside it, the map of that type must rise by a margin and rise more
   than the other two maps; outside it, all maps must stay unchanged. No clean
   reference image and no imaging model is used. The segmentation loss also reaches
   the estimator through CCC / WCS.
2. CCC, cross-channel compensation (extends FiLM, Perez et al., AAAI 2018, with a
   LoRA-style low-rank term, Hu et al., ICLR 2022):
       X~ = X + m(D_cast) * [ a(d) * X + b(d) + U M(d) V^T X ]
   For a channel-attenuated, noisy feature the linear MMSE correction is in general
   non-diagonal; a(d), b(d) is the diagonal (FiLM) part, U M(d) V^T the low-rank
   off-diagonal part (static bases U, V, degradation-conditioned r x r core M(d)).
   No experts and no routing.
3. WCS, Wiener-gated contrast correction (extends local contrast normalisation,
   Jarrett et al., ICCV 2009, with a Wiener-type gate, Wiener 1949):
       X_out = X~ + gamma * (g - 1) * omega * (X~ - mu),
       g = 1 + (g_max - 1) sigmoid(f(D_con, d)),  omega = sigma^2 / (sigma^2 + tau_n^2)
   omega suppresses the stretching where the local variance is at the noise level.

All corrections are zero-initialised, so training starts from the plain frozen encoder.
"""
import math
import random
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import BLUR, CAST, CONTRAST, HW, IMNET_MEAN, IMNET_STD, conv_gn, crop_resize, paste_map

# ----------------------------------------------------------------------------- estimator


class _ConvGN(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.GroupNorm(8, cout), nn.GELU())


class _ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(8, c), nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(8, c))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.body(x))


class DegradationEstimator(nn.Module):
    """About 0.5 M parameters. Input: thumbnails in [0, 1]. Output: d (B, code_dim) and
    D (B, 3, s/4, s/4) in [0, 1], channels ordered (cast, contrast, blur)."""

    def __init__(self, code_dim: int = 64, base: int = 32):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)
        self.stem = _ConvGN(3, base, 3, 2)
        self.down1 = nn.Sequential(_ConvGN(base, 2 * base, 3, 2), _ResBlock(2 * base))
        self.down2 = nn.Sequential(_ConvGN(2 * base, 4 * base, 3, 2), _ResBlock(4 * base))
        self.code_head = nn.Sequential(nn.Linear(4 * base, 128), nn.GELU(), nn.Linear(128, code_dim))
        self.map_head = nn.Sequential(_ConvGN(6 * base, 64, 3, 1), nn.Conv2d(64, 3, 1))

    def forward(self, x01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = (x01 - self.mean) / self.std
        f1 = self.down1(self.stem(x))                       # 1/4
        f2 = self.down2(f1)                                 # 1/8
        d = self.code_head(f2.mean(dim=(2, 3)))
        up = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        dmap = torch.sigmoid(self.map_head(torch.cat([f1, up], 1)))
        return d, dmap


# ----------------------------------------------------------------------------- self-supervision


@torch.no_grad()
def random_smooth_mask(n: int, size: int, device, coverage=(0.2, 0.6)) -> torch.Tensor:
    """Random smooth soft regions (n, 1, size, size) covering 20-60 % of the image."""
    noise = torch.rand(n, 1, 4, 4, device=device)
    m = F.interpolate(noise, size=(size, size), mode="bicubic", align_corners=False)
    out = []
    for i in range(n):
        cov = random.uniform(float(coverage[0]), float(coverage[1]))
        thr = torch.quantile(m[i].flatten(), 1.0 - cov)
        out.append(torch.sigmoid((m[i] - thr) * 30.0))
    return torch.stack(out, 0)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = int(2 * math.ceil(3 * sigma) + 1)
    ax = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    C = x.shape[1]
    p = k // 2
    x = F.pad(x, (p, p, p, p), mode="reflect")
    x = F.conv2d(x, g.view(1, 1, 1, k).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(x, g.view(1, 1, k, 1).repeat(C, 1, 1, 1), groups=C)


@torch.no_grad()
def synth_local_degradation(x: torch.Tensor, types: Sequence[int], masks: torch.Tensor) -> torch.Tensor:
    """Generic image operators (no imaging model): CAST = one colour channel attenuated,
    CONTRAST = contrast compressed towards the mean, BLUR = Gaussian blur."""
    out = []
    for i in range(x.shape[0]):
        xi, m, t = x[i:i + 1], masks[i:i + 1], int(types[i])
        if t == CAST:
            gains = torch.ones(1, 3, 1, 1, device=x.device, dtype=x.dtype)
            gains[0, random.randrange(3)] = random.uniform(0.35, 0.75)
            yi = xi * gains
        elif t == CONTRAST:
            mu = xi.mean(dim=(2, 3), keepdim=True)
            yi = mu + (xi - mu) * random.uniform(0.25, 0.6)
        else:
            yi = gaussian_blur(xi, random.uniform(1.2, 2.8))
        out.append(xi + m * (yi - xi))
    return torch.cat(out, 0).clamp(0.0, 1.0)


def typed_ranking_loss(map_clean: torch.Tensor, map_deg: torch.Tensor, types: Sequence[int],
                       masks: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    """Dense, typed version of RankIQA's ranking pairs.

    inside the region : map_t(deg) - map_t(clean) >= margin                   (rank)
                        map_t rises at least ``margin`` more than map_j, j != t  (type)
    outside the region: all maps unchanged                                    (stay)
    """
    m = F.interpolate(masks.float(), size=map_clean.shape[-2:], mode="area")
    terms = []
    for i, t in enumerate(types):
        t = int(t)
        diff = map_deg[i] - map_clean[i]                                        # (3, h, w)
        w_in, w_out = m[i, 0], 1.0 - m[i, 0]
        n_in, n_out = w_in.sum().clamp_min(1e-6), w_out.sum().clamp_min(1e-6)
        d_t = diff[t]
        rank = (F.relu(margin - d_t) * w_in).sum() / n_in
        others = [j for j in range(diff.shape[0]) if j != t]
        typ = torch.stack([(F.relu(diff[j] - d_t + margin) * w_in).sum() for j in others]).mean() / n_in
        stay = (diff.pow(2).mean(0) * w_out).sum() / n_out
        terms.append(rank + typ + stay)
    return torch.stack(terms).mean()


# ----------------------------------------------------------------------------- CCC / WCS


class CCC(nn.Module):
    """Cross-channel compensation, X~ = X + m(D_cast) * [a(d) X + b(d) + U M(d) V^T X]."""

    def __init__(self, channels: int, code_dim: int = 64, rank: int = 16, mode: str = "both"):
        super().__init__()
        assert mode in ("both", "diag", "lowrank")
        self.mode, self.rank = mode, rank
        if mode in ("both", "lowrank"):
            V = torch.empty(channels, rank)
            U = torch.empty(channels, rank)
            nn.init.orthogonal_(V)
            nn.init.orthogonal_(U)
            self.V = nn.Parameter(V)
            self.U = nn.Parameter(U)
            self.core = nn.Sequential(nn.Linear(code_dim, 128), nn.GELU(), nn.Linear(128, rank * rank))
            nn.init.zeros_(self.core[-1].weight)
            nn.init.zeros_(self.core[-1].bias)
        if mode in ("both", "diag"):
            self.diag = nn.Linear(code_dim, 2 * channels)
            nn.init.zeros_(self.diag.weight)
            nn.init.zeros_(self.diag.bias)
        self.strength = nn.Conv2d(1, 1, 1)  # m(D_cast); zero-init -> m = 0.5 everywhere at the start
        nn.init.zeros_(self.strength.weight)
        nn.init.zeros_(self.strength.bias)

    def forward(self, x: torch.Tensor, d: torch.Tensor, d_cast: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        delta = torch.zeros_like(x)
        if self.mode in ("both", "lowrank"):
            M = self.core(d).view(B, self.rank, self.rank).to(x.dtype)
            z = torch.einsum("bchw,cr->brhw", x, self.V.to(x.dtype))           # V^T X
            z = torch.einsum("brs,bshw->brhw", M, z)                            # M(d) V^T X
            delta = delta + torch.einsum("cr,brhw->bchw", self.U.to(x.dtype), z)
        if self.mode in ("both", "diag"):
            a, b = self.diag(d).to(x.dtype).chunk(2, dim=1)
            delta = delta + a[:, :, None, None] * x + b[:, :, None, None]
        m = torch.sigmoid(self.strength(d_cast.to(x.dtype)))
        return x + m * delta


class WCS(nn.Module):
    """Wiener-gated contrast correction, X_out = X~ + gamma (g - 1) omega (X~ - mu)."""

    def __init__(self, channels: int, code_dim: int = 64, kernel: int = 5, g_max: float = 2.0, groups: int = 8,
                 wiener: bool = True):
        super().__init__()
        self.k, self.g_max, self.wiener = int(kernel), float(g_max), bool(wiener)
        self.G = groups if channels % groups == 0 else 1
        self.gain = nn.Conv2d(1, self.G, 1)          # from the low-contrast map D_con
        self.gain_code = nn.Linear(code_dim, self.G)  # from the global code d
        for m in (self.gain, self.gain_code):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.log_tau2 = nn.Parameter(torch.full((channels,), math.log(0.05)))
        self.gamma = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, d: torch.Tensor, d_con: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        p = self.k // 2
        mu = F.avg_pool2d(xf, self.k, 1, p, count_include_pad=False)
        var = (F.avg_pool2d(xf * xf, self.k, 1, p, count_include_pad=False) - mu * mu).clamp_min(0.0)
        logit = self.gain(d_con.float()) + self.gain_code(d.float())[:, :, None, None]
        g = 1.0 + (self.g_max - 1.0) * torch.sigmoid(logit)
        g = g.repeat_interleave(x.shape[1] // self.G, dim=1)
        if self.wiener:
            omega = var / (var + self.log_tau2.exp()[None, :, None, None])
        else:
            omega = torch.ones_like(var)
        out = xf + self.gamma[None, :, None, None] * (g - 1.0) * omega * (xf - mu)
        return out.to(x.dtype)


# ----------------------------------------------------------------------------- module


class DAFE(nn.Module):
    """Degradation estimator + per-tap CCC/WCS + the semantic pyramid S8 / S16 / S32.

    ``enable=False`` keeps only the plain projections (ablation "w/o DAFE": no estimator,
    no correction, no ranking loss)."""

    def __init__(self, in_dim: int = 1024, hidden: int = 256, n_taps: int = 4, enable: bool = True,
                 code_dim: int = 64, thumb: int = 256, use_ccc: bool = True, ccc_mode: str = "both",
                 ccc_rank: int = 16, use_wcs: bool = True, wcs_kernel: int = 5, wcs_gmax: float = 2.0,
                 wcs_groups: int = 8, wcs_wiener: bool = True, rank_weight: float = 0.1,
                 rank_margin: float = 0.1, detach_for_seg: bool = False, build_pyramid: bool = True):
        super().__init__()
        assert n_taps == 4, "PDS-Net taps four blocks of the encoder"
        self.enable = bool(enable)
        self.thumb = int(thumb)
        self.rank_weight, self.margin = float(rank_weight), float(rank_margin)
        self.detach_for_seg = bool(detach_for_seg)
        self.estimator = DegradationEstimator(code_dim) if self.enable else None
        self.ccc = nn.ModuleList([CCC(in_dim, code_dim, ccc_rank, ccc_mode) for _ in range(n_taps)]) \
            if (self.enable and use_ccc) else None
        self.wcs = nn.ModuleList([WCS(in_dim, code_dim, wcs_kernel, wcs_gmax, wcs_groups, wcs_wiener)
                                  for _ in range(n_taps)]) if (self.enable and use_wcs) else None
        self.has_pyramid = bool(build_pyramid)
        if self.has_pyramid:
            self.proj = nn.ModuleList([conv_gn(in_dim, hidden) for _ in range(n_taps)])
            self.fuse8 = conv_gn(hidden, hidden, 3, act=True)
            self.fuse16 = conv_gn(hidden, hidden, 3, act=True)
            self.down32 = conv_gn(hidden, hidden, 3, 2, act=True)

    # ------------------------------------------------------------------ estimator
    def estimate(self, x01: torch.Tensor, valid_hw: Sequence[HW]):
        """d (B, code), D on the valid region (B, 3, thumb/4, thumb/4), thumbnails (B, 3, thumb, thumb)."""
        thumbs = crop_resize(x01, valid_hw, self.thumb)
        with torch.autocast(device_type=x01.device.type, enabled=False):
            d, dmap = self.estimator(thumbs.float())
        return d, dmap, thumbs

    # ------------------------------------------------------------------ correction of the taps
    def enhance(self, taps: List[torch.Tensor], d: Optional[torch.Tensor], dmap: Optional[torch.Tensor],
                valid_hw: Sequence[HW], in_hw: HW) -> List[torch.Tensor]:
        if not self.enable or d is None or dmap is None:
            return taps
        h, w = taps[0].shape[-2:]
        dm = paste_map(dmap, valid_hw, (h, w), in_hw)
        if self.detach_for_seg:
            d, dm = d.detach(), dm.detach()
        out = []
        for i, t in enumerate(taps):
            if self.ccc is not None:
                t = self.ccc[i](t, d, dm[:, CAST:CAST + 1])
            if self.wcs is not None:
                t = self.wcs[i](t, d, dm[:, CONTRAST:CONTRAST + 1])
            out.append(t)
        return out

    # ------------------------------------------------------------------ semantic pyramid
    def pyramid(self, taps: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """shallow taps (T6, T12) -> S8 (1/8); deep taps (T18, T24) -> S16 (1/16) -> S32 (1/32)."""
        f = [p(t) for p, t in zip(self.proj, taps)]
        s = f[0] + f[1]
        s8 = self.fuse8(F.interpolate(s, size=(2 * s.shape[-2], 2 * s.shape[-1]), mode="bilinear",
                                      align_corners=False))
        s16 = self.fuse16(f[2] + f[3])
        s32 = self.down32(s16)
        return s8, s16, s32

    # ------------------------------------------------------------------ self-supervised loss
    def rank_loss(self, thumbs: torch.Tensor, dmap_clean: torch.Tensor) -> torch.Tensor:
        n = thumbs.shape[0]
        with torch.no_grad():
            types = [random.randrange(3) for _ in range(n)]
            masks = random_smooth_mask(n, thumbs.shape[-1], thumbs.device)
            degraded = synth_local_degradation(thumbs.float(), types, masks)
        with torch.autocast(device_type=thumbs.device.type, enabled=False):
            _, dmap_deg = self.estimator(degraded)
            loss = typed_ranking_loss(dmap_clean.float(), dmap_deg, types, masks, self.margin)
        return self.rank_weight * loss


__all__ = ["DAFE", "CCC", "WCS", "DegradationEstimator", "typed_ranking_loss", "synth_local_degradation",
           "random_smooth_mask", "gaussian_blur", "BLUR", "CAST", "CONTRAST"]

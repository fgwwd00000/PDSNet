"""FBR: frequency-domain boundary refinement (Module II of PDS-Net).

1. Phase-congruency prior P (local energy model, Morrone & Owens 1987; phase
   congruency, Kovesi 1999) with a log-Gabor quadrature bank (Field 1987) applied in
   the Fourier domain:
       PC_o = w(width; c) * max(E_o - T, 0) / sum_s A_so,  E_o = |sum_s R_so|,
   with Kovesi's noise threshold T = mean_n + k sigma_n and frequency-spread weight
   w = sigmoid(10 (width - c)). Changes w.r.t. Kovesi:
     * the centre frequencies, the radial bandwidth and the angular spread are learnable;
     * both thresholds are spatially varying and predicted from the blur map D_blur of
       DAFE: k(x) (noise) and c(x) (frequency spread). A fixed spread cut-off c = 0.5
       suppresses exactly the blurred boundaries, because blur removes their fine scales
       (PC of a step edge drops to 36 % at Gaussian sigma = 1.5, tools/pdsnet/check_ops.py);
       the initial values are Kovesi's constants (k = 2, c = 0.5);
     * PC is computed on luminance and two opponent-colour channels and fused per pixel
       (red attenuation can erase a luminance edge while the chroma edge remains).
   Output (B, 3*O + 1, H, W): PC_o, PC_o |cos phi_o| (line-like), PC_o |sin phi_o|
   (step-like) for every orientation o, and max_o PC_o.

   Proposition 1. Under the narrow-band approximation, a positive contrast scaling, an
   additive component outside every log-Gabor pass-band and a zero-phase blur (real,
   non-negative OTF) only rescale each per-scale response R_s by a positive real factor.
   At step and line features all R_s share one phase, so the phase-alignment ratio
   |sum_s R_s| / sum_s |R_s| stays at 1, while amplitude priors (gradient or
   high-frequency amplitude, e.g. ViT-UWA's HFCP) are rescaled by the same factors.
   The numerical check is in tools/pdsnet/check_ops.py.

2. Phase-guided sub-band compensation (PHC), used whenever the detail stream is fused
   into the decoder (stages 1/8, 1/4, 1/2). With a Haar DWT (Mallat 1989):
       (LL, LH, HL, HH) = DWT(X)
       G_B = sigmoid(phi_B([P_o(B), D_blur]))             B in {LH, HL, HH}
       B'  = B * (1 + alpha_B G_B) + G_B * psi_B(P_o(B))
       F'  = X + gamma * iDWT(0, LH' - LH, HL' - HL, HH' - HH)
   The orientation o(B) matches the sub-band: HL (vertical edges) <- o = 0,
   LH (horizontal edges) <- o = O/2, HH <- max(o = O/4, o = 3O/4). LL is never
   modified and gamma = 0 at initialisation, so FBR starts as plain fusion.

3. Mask refinement at 1/2 resolution: M_1/2 = Up2(M_1/4) + <W e_q, E_2>, where e_q are
   the final query mask embeddings of Mask2Former and W is zero-initialised.
"""
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import HW, conv_gn

# ============================================================================ phase congruency


def _rgb_channels(x: torch.Tensor, color: bool) -> torch.Tensor:
    """(3, h, w) RGB in [0, 1] -> (C, h, w): luminance (+ two opponent channels)."""
    r, g, b = x[0], x[1], x[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    if not color:
        return y[None]
    o1 = (r - g) / math.sqrt(2.0)
    o2 = (r + g - 2.0 * b) / math.sqrt(6.0)
    return torch.stack([y, o1, o2], 0)


class PhaseCongruencyPrior(nn.Module):
    def __init__(self, n_scales: int = 4, n_orients: int = 4, min_wavelength: float = 3.0, mult: float = 2.1,
                 sigma_onf: float = 0.55, learnable: bool = True, color: bool = True, adaptive: bool = True,
                 k_noise: float = 2.0, mode: str = "pc", max_side: int = 1344, max_side_train: int = 512):
        super().__init__()
        assert mode in ("pc", "sobel", "hfamp")
        assert 0.3 < sigma_onf < 0.85
        assert n_orients % 4 == 0, "the sub-band mapping needs O = 4k orientations"
        self.S, self.O, self.mult = int(n_scales), int(n_orients), float(mult)
        self.color, self.adaptive, self.mode = bool(color), bool(adaptive), mode
        self.learnable = bool(learnable)
        self.k_noise = float(k_noise)
        self.max_side, self.max_side_train = int(max_side), int(max_side_train)
        log_f0 = torch.tensor([math.log(1.0 / (min_wavelength * mult ** s)) for s in range(n_scales)])
        sig_raw = torch.tensor(math.log((sigma_onf - 0.3) / (0.85 - sigma_onf)))
        th_raw = torch.tensor(math.log(math.expm1((math.pi / n_orients) / 1.3)))
        if learnable:
            self.log_f0 = nn.Parameter(log_f0)
            self.sig_raw = nn.Parameter(sig_raw)
            self.th_raw = nn.Parameter(th_raw)
        else:
            self.register_buffer("log_f0", log_f0)
            self.register_buffer("sig_raw", sig_raw)
            self.register_buffer("th_raw", th_raw)
        self.register_buffer("orients", torch.arange(n_orients, dtype=torch.float32) * math.pi / n_orients,
                             persistent=False)
        if adaptive:  # k(x) and c(x) from the blur map D_blur; start at Kovesi's constants (k, 0.5)
            self.thr_head = nn.Sequential(nn.Conv2d(1, 8, 3, 1, 1), nn.GELU(), nn.Conv2d(8, 2, 1))
            nn.init.zeros_(self.thr_head[-1].weight)
            with torch.no_grad():
                self.thr_head[-1].bias.copy_(torch.tensor([math.log(math.expm1(self.k_noise)), 0.0]))
        self.out_channels = 3 * self.O + 1

    # ------------------------------------------------------------------ filters
    def _filters(self, h: int, w: int, device) -> torch.Tensor:
        fy = torch.fft.fftfreq(h, device=device)
        fx = torch.fft.fftfreq(w, device=device)
        v, u = torch.meshgrid(fy, fx, indexing="ij")
        r = torch.sqrt(u * u + v * v)
        theta = torch.atan2(-v, u)
        dc = torch.ones_like(r)
        dc[0, 0] = 0.0
        r0 = torch.where(dc > 0, r, torch.ones_like(r))
        lowpass = 1.0 / (1.0 + (r / 0.45) ** 30)
        f0 = self.log_f0.float().exp()
        sig = 0.3 + 0.55 * torch.sigmoid(self.sig_raw.float())
        radial = torch.exp(-(torch.log(r0[None] / f0[:, None, None])) ** 2 / (2.0 * torch.log(sig) ** 2))
        radial = radial * (lowpass * dc)[None]                                      # (S, h, w)
        th_sigma = F.softplus(self.th_raw.float())
        ds = torch.sin(theta[None] - self.orients[:, None, None])
        dcos = torch.cos(theta[None] - self.orients[:, None, None])
        dtheta = torch.atan2(ds, dcos).abs()
        angular = torch.exp(-dtheta ** 2 / (2.0 * th_sigma ** 2))                   # (O, h, w), one-sided
        return radial[:, None] * angular[None]                                      # (S, O, h, w)

    # ------------------------------------------------------------------ amplitude priors (ablation)
    def _sobel(self, x: torch.Tensor) -> torch.Tensor:
        y = x[:1][None]  # luminance (1, 1, h, w)
        k = torch.tensor([
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],    # o = 0   (change along x: vertical edges)
            [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]],    # o = 45
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],    # o = 90  (change along y: horizontal edges)
            [[0, -1, -2], [1, 0, -1], [2, 1, 0]],    # o = 135
        ], dtype=y.dtype, device=y.device)[:, None] / 8.0
        g = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), k).abs()[0] * 4.0  # (4, h, w)
        if self.O != 4:
            g = g.repeat_interleave(self.O // 4, dim=0)
        z = torch.zeros_like(g)
        return torch.cat([g, z, z, g.amax(0, keepdim=True)], 0)

    # ------------------------------------------------------------------ single image
    def _single(self, img: torch.Tensor, kmap: Optional[torch.Tensor]) -> torch.Tensor:
        """img (3, h, w) RGB in [0, 1]; kmap (1, h, w) blur map D_blur (conditions both thresholds) or None."""
        x = _rgb_channels(img.float(), self.color)
        if self.mode == "sobel":
            return self._sobel(x)
        h, w = x.shape[-2:]
        p = int(min(16, h - 1, w - 1))
        xp = F.pad(x[None], (p, p, p, p), mode="reflect")[0]
        xp = xp - xp.mean(dim=(-2, -1), keepdim=True)
        H, W = xp.shape[-2:]
        G = self._filters(H, W, xp.device)
        R = torch.fft.ifft2(torch.fft.fft2(xp)[:, None, None] * G[None])            # (C, S, O, H, W)
        R = R[..., p:p + h, p:p + w]
        A = R.abs()
        if self.mode == "hfamp":
            a = A[:, 0].amax(0) * 4.0                                               # (O, h, w)
            z = torch.zeros_like(a)
            return torch.cat([a, z, z, a.amax(0, keepdim=True)], 0)
        sumA = A.sum(1)                                                             # (C, O, h, w)
        maxA = A.amax(1)
        Esum = R.sum(1)
        E, phi = Esum.abs(), torch.angle(Esum)
        tau = A[:, 0].flatten(2).median(dim=-1).values / math.sqrt(math.log(4.0))  # (C, O), Rayleigh mode
        total_tau = tau * (1.0 - (1.0 / self.mult) ** self.S) / (1.0 - 1.0 / self.mult)
        mean_n = (total_tau * math.sqrt(math.pi / 2.0))[..., None, None]
        sig_n = (total_tau * math.sqrt((4.0 - math.pi) / 2.0))[..., None, None]
        if self.adaptive and kmap is not None:
            z = self.thr_head(kmap[None].float())[0]                                # (2, h, w)
            k, cut = F.softplus(z[:1]), torch.sigmoid(z[1:])                        # noise k(x), spread c(x)
        else:
            k = torch.full((1, h, w), self.k_noise, device=x.device)
            cut = torch.full((1, h, w), 0.5, device=x.device)
        T = mean_n + k[None] * sig_n                                                # (C, O, h, w)
        eps = 1e-6 + 1e-3 * sumA.mean().detach()
        kap = 10.0
        energy = (T + eps) / kap * F.softplus(kap * (E - T) / (T + eps))            # smooth max(E - T, 0)
        width = (sumA / (maxA + eps) - 1.0) / max(self.S - 1, 1)
        weight = torch.sigmoid((width - cut[None]) * 10.0)                          # frequency-spread weight
        pc = weight * energy / (sumA + eps)                                         # (C, O, h, w)
        if pc.shape[0] > 1:  # colour fusion: per pixel and orientation keep the strongest channel
            idx = pc.argmax(0, keepdim=True)
            pc_o = pc.gather(0, idx)[0]
            phi_o = phi.gather(0, idx)[0]
        else:
            pc_o, phi_o = pc[0], phi[0]
        return torch.cat([pc_o, pc_o * phi_o.cos().abs(), pc_o * phi_o.sin().abs(),
                          pc_o.amax(0, keepdim=True)], 0)

    # ------------------------------------------------------------------ batch
    def _forward(self, x01: torch.Tensor, valid_hw: Sequence[HW], dblur: Optional[torch.Tensor]) -> torch.Tensor:
        B, _, H, W = x01.shape
        out = x01.new_zeros((B, self.out_channels, H, W), dtype=torch.float32)
        limit = self.max_side_train if self.training else self.max_side
        for i, (vh, vw) in enumerate(valid_hw):
            img = x01[i, :, :vh, :vw].float()
            s = min(1.0, limit / float(max(vh, vw)))
            sh, sw = (max(8, int(round(vh * s))), max(8, int(round(vw * s)))) if s < 1.0 else (vh, vw)
            if s < 1.0:
                img = F.interpolate(img[None], size=(sh, sw), mode="bilinear", align_corners=False,
                                    antialias=True)[0]
            km = None
            if self.adaptive and dblur is not None:
                km = F.interpolate(dblur[i:i + 1].float(), size=(sh, sw), mode="bilinear", align_corners=False)[0]
            p = self._single(img, km)
            if s < 1.0:
                p = F.interpolate(p[None], size=(vh, vw), mode="bilinear", align_corners=False)[0]
            out[i, :, :vh, :vw] = p
        return out

    def forward(self, x01: torch.Tensor, valid_hw: Sequence[HW], dblur: Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        """x01 (B, 3, H, W) in [0, 1]; dblur (B, 1, h, w) blur map on the valid region (DAFE) or None.
        Returns P (B, 3*O + 1, H, W), zero outside the valid region."""
        with torch.autocast(device_type=x01.device.type, enabled=False):
            if self.training and self.learnable:
                return self._forward(x01, valid_hw, dblur)
            if self.training and self.adaptive and dblur is not None:
                # fixed filters, but the threshold head (and through it the estimator) still learns
                return self._forward(x01, valid_hw, dblur)
            with torch.no_grad():
                return self._forward(x01, valid_hw, dblur)


def band_priors(P: torch.Tensor, n_orients: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """P (B, 3*O + 1, h, w) -> priors of the LH, HL, HH sub-bands, each (B, 3, h, w) =
    [PC_o, line-like, step-like] of the matching orientation."""
    O = int(n_orients)

    def sel(o: int) -> torch.Tensor:
        return torch.stack([P[:, o], P[:, O + o], P[:, 2 * O + o]], 1)

    lh = sel(O // 2)                                   # horizontal edges
    hl = sel(0)                                        # vertical edges
    hh = torch.maximum(sel(O // 4), sel(3 * O // 4))   # diagonal edges
    return lh, hl, hh


# ============================================================================ Haar wavelet


def haar_dwt(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthonormal one-level 2-D Haar DWT. x (B, C, H, W) with even H, W.
    LH: low-pass along x, high-pass along y (horizontal edges); HL: vertical edges; HH: diagonal."""
    B, C, H, W = x.shape
    y = F.pixel_unshuffle(x, 2).reshape(B, C, 4, H // 2, W // 2)
    a, b, c, d = y.unbind(2)  # (even row, even col), (even, odd), (odd, even), (odd, odd)
    ll = (a + b + c + d) * 0.5
    lh = (a + b - c - d) * 0.5
    hl = (a - b + c - d) * 0.5
    hh = (a - b - c + d) * 0.5
    return ll, lh, hl, hh


def haar_idwt(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Exact inverse of :func:`haar_dwt`."""
    a = (ll + lh + hl + hh) * 0.5
    b = (ll + lh - hl - hh) * 0.5
    c = (ll - lh + hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    B, C, h, w = ll.shape
    return F.pixel_shuffle(torch.stack([a, b, c, d], 2).reshape(B, C * 4, h, w), 2)


# ============================================================================ PHC


class PhaseGuidedSubbandCompensation(nn.Module):
    """F' = X + gamma * iDWT(0, dLH, dHL, dHH), dB = alpha_B G_B B + G_B psi_B(P_o(B)).

    ``prior_ch = 1`` is the ablation without an external prior: the gate is computed from
    the mean magnitude of the sub-band itself (self-gating)."""

    def __init__(self, dim: int, prior_ch: int = 3, use_deg: bool = True, hidden: int = 16):
        super().__init__()
        self.prior_ch, self.use_deg = int(prior_ch), bool(use_deg)
        cin = self.prior_ch + (1 if self.use_deg else 0)
        self.phi = nn.ModuleList([nn.Sequential(nn.Conv2d(cin, hidden, 3, 1, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))
                                  for _ in range(3)])
        self.psi = nn.ModuleList([nn.Conv2d(self.prior_ch, dim, 1) for _ in range(3)])
        for m in self.psi:
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        self.alpha = nn.Parameter(torch.zeros(3, dim))
        self.gamma = nn.Parameter(torch.zeros(dim))  # zero-init: identity at the start

    def forward(self, x: torch.Tensor, priors: Optional[Sequence[torch.Tensor]] = None,
                dblur: Optional[torch.Tensor] = None) -> torch.Tensor:
        ll, lh, hl, hh = haar_dwt(x)
        bands = (lh, hl, hh)
        if priors is None:
            priors = [b.abs().mean(1, keepdim=True) for b in bands]
        deltas = []
        for i, (band, pr) in enumerate(zip(bands, priors)):
            pr = pr.to(band.dtype)
            if self.use_deg:
                db = dblur.to(band.dtype) if dblur is not None else torch.zeros_like(pr[:, :1])
                gin = torch.cat([pr, db], 1)
            else:
                gin = pr
            g = torch.sigmoid(self.phi[i](gin))                                     # (B, 1, h/2, w/2)
            deltas.append(self.alpha[i].view(1, -1, 1, 1).to(band.dtype) * g * band + g * self.psi[i](pr))
        res = haar_idwt(torch.zeros_like(ll), *deltas)
        return x + self.gamma.view(1, -1, 1, 1).to(x.dtype) * res


# ============================================================================ decoder


class FBRStage(nn.Module):
    """Up(F_coarse) [+ S] + Proj(H_s) -> (PHC) -> 3x3 conv."""

    def __init__(self, coarse_ch: int, lat_ch: int, dim: int, extra_ch: int = 0,
                 phc: Optional[PhaseGuidedSubbandCompensation] = None):
        super().__init__()
        self.coarse = conv_gn(coarse_ch, dim) if coarse_ch != dim else nn.Identity()  # project, then upsample
        self.lat = conv_gn(lat_ch, dim) if lat_ch > 0 else None
        self.extra = (conv_gn(extra_ch, dim) if extra_ch != dim else nn.Identity()) if extra_ch > 0 else None
        self.phc = phc
        self.out = conv_gn(dim, dim, 3, act=True)

    def forward(self, coarse: torch.Tensor, lat: Optional[torch.Tensor] = None, extra: Optional[torch.Tensor] = None,
                priors=None, dblur: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.coarse(coarse)
        x = F.interpolate(x, size=(2 * x.shape[-2], 2 * x.shape[-1]), mode="bilinear", align_corners=False)
        if extra is not None and self.extra is not None:
            x = x + self.extra(extra)
        if lat is not None and self.lat is not None:
            x = x + self.lat(lat)
        if self.phc is not None:
            x = self.phc(x, priors, dblur)
        return self.out(x)


class FBRDecoder(nn.Module):
    """Top-down decoder of PDS-Net.

    stage 1/8 : Up(S16) + S8 + Proj(H8) -> F8   (memory of the query decoder)
    stage 1/4 : Up(F8) + Proj(H4)       -> E4   (mask features, dim = mask_dim)
    stage 1/2 : Up(E4) + Proj(H2)       -> E2   (refinement features, only with mask refinement)

    ``use_phc=False`` gives the plain-fusion decoder (ablation of Module II)."""

    def __init__(self, hidden: int = 256, mask_dim: int = 256, refine_dim: int = 64,
                 detail_ch: Optional[Sequence[int]] = (32, 64, 128), use_phc: bool = True, prior_type: str = "pc",
                 use_deg: bool = True, with_half: bool = True, n_orients: int = 4):
        super().__init__()
        assert prior_type in ("pc", "sobel", "hfamp", "none")
        self.use_phc, self.prior_type, self.n_orients = bool(use_phc), prior_type, int(n_orients)
        self.uses_prior = self.use_phc and prior_type != "none"
        self.uses_deg = self.use_phc and bool(use_deg)
        prior_ch = 3 if prior_type != "none" else 1
        c2, c4, c8 = [int(c) for c in detail_ch] if detail_ch else (0, 0, 0)

        def mk(dim):
            return PhaseGuidedSubbandCompensation(dim, prior_ch, use_deg) if self.use_phc else None

        self.stage8 = FBRStage(hidden, c8, hidden, extra_ch=hidden, phc=mk(hidden))
        self.stage4 = FBRStage(hidden, c4, mask_dim, phc=mk(mask_dim))
        self.stage2 = FBRStage(mask_dim, c2, refine_dim, phc=mk(refine_dim)) if with_half else None

    def _priors(self, P: Optional[torch.Tensor], stride: int):
        if P is None or not self.uses_prior:
            return None
        return band_priors(F.max_pool2d(P, stride, stride), self.n_orients)

    def forward(self, s8: torch.Tensor, s16: torch.Tensor,
                details: Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]] = (None, None, None),
                P: Optional[torch.Tensor] = None, dblur: Optional[Dict[int, torch.Tensor]] = None):
        """P: prior at input resolution or None; dblur: {16, 8, 4: D_blur canvases} or None.
        The sub-bands of a stage at 1/s live at 1/(2s), which is where P and D_blur are sampled."""
        h2, h4, h8 = details
        db = dblur if (dblur is not None and self.uses_deg) else {}
        f8 = self.stage8(s16, lat=h8, extra=s8, priors=self._priors(P, 16), dblur=db.get(16))
        e4 = self.stage4(f8, lat=h4, priors=self._priors(P, 8), dblur=db.get(8))
        e2 = self.stage2(e4, lat=h2, priors=self._priors(P, 4), dblur=db.get(4)) if self.stage2 is not None else None
        return f8, e4, e2


class MaskRefiner(nn.Module):
    """M_1/2 = Up2(M_1/4) + <W e_q, E_2>; W is zero-initialised (starts as bilinear upsampling)."""

    def __init__(self, embed_dim: int = 256, refine_dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(embed_dim, refine_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, masks4: torch.Tensor, mask_embed: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(masks4, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        return up + torch.einsum("bqc,bchw->bqhw", self.proj(mask_embed).to(e2.dtype), e2)


__all__ = ["PhaseCongruencyPrior", "band_priors", "haar_dwt", "haar_idwt", "PhaseGuidedSubbandCompensation",
           "FBRStage", "FBRDecoder", "MaskRefiner"]

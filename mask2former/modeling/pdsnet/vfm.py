"""Frozen semantic stream of PDS-Net (DINOv3 only).

* The DINOv3 ViT (default ViT-L/16: 300M parameters, patch 16, 4 register tokens,
  RoPE) is loaded either from the official repository through ``torch.hub``
  (``VFM_LOADER = "hub"``) or from a HuggingFace folder (``VFM_LOADER = "hf"``).
* The whole forward runs under ``torch.no_grad()``: no module is inserted into the
  ViT and no gradient flows through it.
* Plan B (off by default) wraps the qkv projections of the last K blocks with
  degradation-conditioned low-rank updates. The rest of the network is still frozen,
  so autograd only records the last K blocks (the graph starts at the first module
  that has trainable parameters).
"""
import logging
import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CondLowRankLinear(nn.Module):
    """y = W x + U M(d) V^T x with static bases U, V and a degradation-conditioned
    r x r core M(d) that is zero at initialisation (same operator family as CCC;
    no experts, no routing). The current code ``d`` is set from outside."""

    def __init__(self, base: nn.Linear, code_dim: int, rank: int = 8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.V = nn.Parameter(torch.randn(base.in_features, rank) / math.sqrt(base.in_features))
        self.U = nn.Parameter(torch.randn(base.out_features, rank) / math.sqrt(rank))
        self.core = nn.Sequential(nn.Linear(code_dim, 64), nn.GELU(), nn.Linear(64, rank * rank))
        nn.init.zeros_(self.core[-1].weight)
        nn.init.zeros_(self.core[-1].bias)
        self._code = None

    def set_code(self, d: Optional[torch.Tensor]):
        self._code = d

    def forward(self, x):
        y = self.base(x)
        if self._code is None:
            return y
        B = x.shape[0]
        M = self.core(self._code.to(x.dtype)).view(B, self.rank, self.rank)
        shape = x.shape
        x3 = x.reshape(B, -1, shape[-1])
        z = torch.einsum("bnc,cr->bnr", x3, self.V.to(x.dtype))
        z = torch.einsum("bnr,bsr->bns", z, M)
        out = torch.einsum("bns,os->bno", z, self.U.to(x.dtype))
        return y + out.reshape(*shape[:-1], -1)


def _find_block_list(model: nn.Module) -> nn.ModuleList:
    for name in ("blocks", "layer", "layers"):
        m = getattr(model, name, None)
        if isinstance(m, nn.ModuleList) and len(m) > 0:
            return m
    enc = getattr(model, "encoder", None)
    if enc is not None:
        return _find_block_list(enc)
    best = None
    for _, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and (best is None or len(m) > len(best)):
            best = m
    if best is None:
        raise RuntimeError("cannot find the transformer blocks of the VFM")
    return best


class FrozenSemanticStream(nn.Module):
    """Returns the tapped token maps [(B, C, H/16, W/16)] of a frozen DINOv3 ViT."""

    def __init__(self, arch: str = "dinov3_vitl16", loader: str = "hub", repo_dir: str = "",
                 weight: str = "", hf_path: str = "", tap_layers: Sequence[int] = (5, 11, 17, 23),
                 planb: bool = False, planb_last_k: int = 4, planb_rank: int = 8, code_dim: int = 64):
        super().__init__()
        assert arch.startswith("dinov3"), "PDS-Net uses DINOv3 only"
        self.arch, self.loader = arch, loader
        self.tap_layers = list(tap_layers)
        if loader == "hub":
            assert repo_dir, "set MODEL.PDSNET.VFM_REPO to a local clone of facebookresearch/dinov3"
            kwargs = {"source": "local"}
            if weight:
                kwargs["weights"] = weight
            else:
                kwargs["pretrained"] = False
                logger.warning("No DINOv3 weight given: the semantic stream is randomly initialised!")
            self.model = torch.hub.load(repo_dir, arch, **kwargs)
            self.patch_size = int(getattr(self.model, "patch_size", 16))
            self.embed_dim = int(getattr(self.model, "embed_dim", 1024))
        elif loader == "hf":
            try:
                from transformers import AutoModel
            except ImportError as e:  # pragma: no cover
                raise ImportError("the HuggingFace loader needs `pip install transformers>=4.56`") from e
            assert hf_path, "set MODEL.PDSNET.VFM_HF_PATH to the local facebook/dinov3-vitl16-pretrain-lvd1689m folder"
            self.model = AutoModel.from_pretrained(hf_path)
            cfg = self.model.config
            self.patch_size = int(getattr(cfg, "patch_size", 16))
            self.embed_dim = int(getattr(cfg, "hidden_size", 1024))
        else:
            raise ValueError(f"unknown VFM loader {loader}")
        self.blocks = _find_block_list(self.model)
        self.depth = len(self.blocks)
        assert max(self.tap_layers) < self.depth, "TAP_LAYERS exceed the VFM depth"
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        # ---- plan B: low-rank calibration of the last K blocks (off by default)
        self.planb = bool(planb)
        self.lowrank = nn.ModuleList()
        if self.planb:
            for bi in range(self.depth - planb_last_k, self.depth):
                blk = self.blocks[bi]
                for name, mod in list(blk.named_modules()):
                    leaf = name.split(".")[-1]
                    if isinstance(mod, nn.Linear) and leaf in ("qkv", "q_proj", "k_proj", "v_proj"):
                        parent = blk.get_submodule(name.rsplit(".", 1)[0]) if "." in name else blk
                        wrapped = CondLowRankLinear(mod, code_dim, planb_rank)
                        setattr(parent, leaf, wrapped)
                        self.lowrank.append(wrapped)
            assert len(self.lowrank) > 0, "plan B could not find qkv projections in the last blocks"
            logger.info("Plan B: %d low-rank calibrated projections in the last %d blocks",
                        len(self.lowrank), planb_last_k)

        # ---- forward hooks collect the tapped block outputs (works for both loaders)
        self._cache = {}
        for li in self.tap_layers:
            self.blocks[li].register_forward_hook(self._make_hook(li))
        self._norm = getattr(self.model, "norm", None)
        if self._norm is None:
            self._norm = getattr(self.model, "layernorm", None)

    def _make_hook(self, li):
        def hook(_module, _inp, out):
            self._cache[li] = out[0] if isinstance(out, (tuple, list)) else out
        return hook

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()  # the VFM always runs in eval mode (no dropout / drop-path)
        return self

    @property
    def size_divisibility(self) -> int:
        return 32  # patch 16 -> 1/16 tokens; 1/32 level and even 1/8 maps for the Haar transform

    def _run(self, x):
        self._cache = {}
        if self.loader == "hf":
            self.model(pixel_values=x)
        else:
            fwd = getattr(self.model, "forward_features", None)
            if fwd is not None:
                fwd(x)
            else:
                self.model(x)

    def forward(self, x: torch.Tensor, code: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """x: ImageNet-normalised RGB (B, 3, H, W), H and W multiples of 16; code: degradation code for plan B."""
        H, W = x.shape[-2:]
        h, w = H // self.patch_size, W // self.patch_size
        if self.planb:
            for q in self.lowrank:
                q.set_code(code)
            self._run(x)  # graph is recorded only from the first calibrated block on
            for q in self.lowrank:
                q.set_code(None)
        else:
            with torch.no_grad():
                self._run(x)
        taps = []
        for li in self.tap_layers:
            t = self._cache[li]
            if self._norm is not None:
                t = self._norm(t)
            t = t[:, t.shape[1] - h * w:]  # drop the class and register tokens
            taps.append(t.transpose(1, 2).reshape(t.shape[0], -1, h, w).contiguous())
        self._cache = {}
        return taps

"""PDS-Net: parallel dual-stream network for underwater instance segmentation.

    frozen DINOv3 semantic stream (no gradient, nothing inserted)
        -> four tapped token maps -> DAFE (Module I) -> S8, S16, S32
    parallel high-resolution detail stream -> H2, H4, H8
    decoder with FBR (Module II): the two streams meet only here -> F8, E4, E2
    Mask2Former query decoder (unchanged) on memory [S32, S16, F8], mask features E4
    -> masks at 1/4, refined at 1/2 with E2 (FBR) -> instances

``MODEL.PDSNET.PIXEL_DECODER = "msdeform"`` replaces the FBR decoder by Mask2Former's
MSDeformAttn pixel decoder on DiveSeg-style resampled taps; with DAFE / detail / FBR
switched off this is the plain "frozen DINOv3 + Mask2Former" baseline of the ablation.
"""
import logging
from typing import Dict, List

import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import ShapeSpec
from detectron2.modeling import META_ARCH_REGISTRY
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import Boxes, ImageList, Instances
from detectron2.utils.memory import retry_if_cuda_oom

from ..matcher import HungarianMatcher
from .criterion import PDSNetCriterion
from .dafe import DAFE
from .detail import DetailStream
from .fbr import FBRDecoder, MaskRefiner, PhaseCongruencyPrior
from .query_decoder import PDSQueryDecoder
from .utils import BLUR, IMNET_MEAN, IMNET_STD, paste_map, valid_sizes
from .vfm import FrozenSemanticStream

logger = logging.getLogger(__name__)


class TapPyramid(nn.Module):
    """Multi-scale interface of the plain baseline (same as DiveSeg's backbone output): the four tapped
    token maps (1/16) are resampled to 1/4, 1/8, 1/16 and 1/32 (res2 ... res5)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def output_shape(self) -> Dict[str, ShapeSpec]:
        return {k: ShapeSpec(channels=self.dim, stride=s)
                for k, s in zip(("res2", "res3", "res4", "res5"), (4, 8, 16, 32))}

    def forward(self, taps: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        t1, t2, t3, t4 = taps
        h, w = t3.shape[-2:]
        return {
            "res2": F.interpolate(t1, size=(4 * h, 4 * w), mode="bilinear", align_corners=False),
            "res3": F.interpolate(t2, size=(2 * h, 2 * w), mode="bilinear", align_corners=False),
            "res4": t3,
            "res5": F.interpolate(t4, size=(h // 2, w // 2), mode="bilinear", align_corners=False),
        }


@META_ARCH_REGISTRY.register()
class PDSNet(nn.Module):
    @configurable
    def __init__(self, *, semantic: FrozenSemanticStream, dafe: DAFE, detail, prior, pixel_decoder_name: str,
                 decoder: nn.Module, tap_pyramid, query_decoder: PDSQueryDecoder, refiner, criterion: nn.Module,
                 num_classes: int, num_queries: int, test_topk_per_image: int, size_divisibility: int,
                 save_frozen_vfm: bool = False):
        super().__init__()
        self.save_frozen_vfm = bool(save_frozen_vfm)
        self.semantic = semantic
        self.dafe = dafe
        self.detail = detail
        self.prior = prior
        self.pixel_decoder_name = pixel_decoder_name
        self.decoder = decoder
        self.tap_pyramid = tap_pyramid
        self.query_decoder = query_decoder
        self.refiner = refiner
        self.criterion = criterion
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.test_topk_per_image = test_topk_per_image
        self.size_divisibility = size_divisibility
        self.register_buffer("pixel_mean", torch.tensor(IMNET_MEAN).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(IMNET_STD).view(-1, 1, 1), False)
        self.keep_vis = False  # tools/pdsnet/visualize.py sets it to keep intermediate maps
        self.vis: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg):
        P, A, B = cfg.MODEL.PDSNET, cfg.MODEL.PDSNET.DAFE, cfg.MODEL.PDSNET.FBR
        mf = cfg.MODEL.MASK_FORMER
        dec_name = P.PIXEL_DECODER
        assert dec_name in ("fbr", "msdeform"), f"unknown MODEL.PDSNET.PIXEL_DECODER {dec_name}"
        if P.PLANB.ENABLE:
            assert A.ENABLE, "plan B is conditioned on the degradation code of DAFE"

        semantic = FrozenSemanticStream(
            arch=P.VFM, loader=P.VFM_LOADER, repo_dir=P.VFM_REPO, weight=P.VFM_WEIGHT, hf_path=P.VFM_HF_PATH,
            tap_layers=P.TAP_LAYERS, planb=P.PLANB.ENABLE, planb_last_k=P.PLANB.LAST_K, planb_rank=P.PLANB.RANK,
            code_dim=A.CODE_DIM)
        in_dim, hidden = semantic.embed_dim, P.HIDDEN_DIM
        mask_dim = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM

        dafe = DAFE(in_dim, hidden, len(P.TAP_LAYERS), enable=A.ENABLE, code_dim=A.CODE_DIM, thumb=A.THUMB,
                    use_ccc=A.CCC, ccc_mode=A.CCC_MODE, ccc_rank=A.CCC_RANK, use_wcs=A.WCS,
                    wcs_kernel=A.WCS_KERNEL, wcs_gmax=A.WCS_GMAX, wcs_groups=A.WCS_GROUPS, wcs_wiener=A.WCS_WIENER,
                    rank_weight=A.RANK_WEIGHT, rank_margin=A.RANK_MARGIN, detach_for_seg=A.DETACH_FOR_SEG,
                    build_pyramid=(dec_name == "fbr"))

        detail = prior = tap_pyramid = refiner = None
        use_bd = False
        if dec_name == "fbr":
            detail = DetailStream(P.DETAIL.CHANNELS) if P.DETAIL.ENABLE else None
            use_phc = bool(B.ENABLE and B.PHC)
            refine = bool(B.ENABLE and B.REFINE)
            use_bd = bool(B.ENABLE and P.LOSS.BOUNDARY_WEIGHT > 0)
            if use_phc and B.PRIOR != "none":
                prior = PhaseCongruencyPrior(
                    n_scales=B.PC_SCALES, n_orients=B.PC_ORIENTS, min_wavelength=B.PC_MIN_WAVELENGTH,
                    mult=B.PC_MULT, sigma_onf=B.PC_SIGMA_ONF, learnable=B.PC_LEARNABLE, color=B.PC_COLOR,
                    adaptive=bool(B.PC_ADAPTIVE_T and A.ENABLE), k_noise=B.PC_K_NOISE, mode=B.PRIOR,
                    max_side=B.PC_MAX_SIDE, max_side_train=B.PC_MAX_SIDE_TRAIN)
            decoder = FBRDecoder(hidden=hidden, mask_dim=mask_dim, refine_dim=B.REFINE_DIM,
                                 detail_ch=(P.DETAIL.CHANNELS if detail is not None else None), use_phc=use_phc,
                                 prior_type=B.PRIOR, use_deg=bool(B.USE_DEG_GATE and A.ENABLE), with_half=refine,
                                 n_orients=B.PC_ORIENTS)
            refiner = MaskRefiner(mask_dim, B.REFINE_DIM) if refine else None
            memory_dim = hidden
        else:
            from ..pixel_decoder.msdeformattn import MSDeformAttnPixelDecoder  # needs the compiled CUDA op

            tap_pyramid = TapPyramid(in_dim)
            decoder = MSDeformAttnPixelDecoder(cfg, tap_pyramid.output_shape())
            memory_dim = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        query_decoder = PDSQueryDecoder(cfg, in_channels=memory_dim, mask_classification=True)

        # ---- criterion: Mask2Former losses (+ boundary-aware point loss of FBR)
        matcher = HungarianMatcher(cost_class=mf.CLASS_WEIGHT, cost_mask=mf.MASK_WEIGHT, cost_dice=mf.DICE_WEIGHT,
                                   num_points=mf.TRAIN_NUM_POINTS)
        weight_dict = {"loss_ce": mf.CLASS_WEIGHT, "loss_mask": mf.MASK_WEIGHT, "loss_dice": mf.DICE_WEIGHT}
        losses = ["labels", "masks"]
        if use_bd:
            weight_dict["loss_bd"] = P.LOSS.BOUNDARY_WEIGHT
            losses.append("boundary")
        if mf.DEEP_SUPERVISION:
            aux = {}
            for i in range(mf.DEC_LAYERS - 1):
                aux.update({k + f"_{i}": v for k, v in weight_dict.items()})
            weight_dict.update(aux)
        criterion = PDSNetCriterion(
            cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES, matcher=matcher, weight_dict=weight_dict, eos_coef=mf.NO_OBJECT_WEIGHT,
            losses=losses, num_points=mf.TRAIN_NUM_POINTS, oversample_ratio=mf.OVERSAMPLE_RATIO,
            importance_sample_ratio=mf.IMPORTANCE_SAMPLE_RATIO, boundary_points=P.LOSS.BOUNDARY_POINTS,
            boundary_band=P.LOSS.BOUNDARY_BAND)

        size_div = max(32, int(mf.SIZE_DIVISIBILITY))
        assert size_div % 32 == 0, "PDS-Net needs inputs padded to a multiple of 32"
        return {
            "semantic": semantic, "dafe": dafe, "detail": detail, "prior": prior, "pixel_decoder_name": dec_name,
            "decoder": decoder, "tap_pyramid": tap_pyramid, "query_decoder": query_decoder, "refiner": refiner,
            "criterion": criterion, "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "num_queries": mf.NUM_OBJECT_QUERIES, "test_topk_per_image": cfg.TEST.DETECTIONS_PER_IMAGE,
            "size_divisibility": size_div, "save_frozen_vfm": P.SAVE_FROZEN_VFM,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    # ------------------------------------------------------------------ checkpoints without the frozen encoder
    # The 300M frozen DINOv3 weights are re-loaded from their own file at construction, so they are not
    # written into every checkpoint (about 1.2 GB less per file). Loading fills them in from the model.
    _FROZEN_PREFIX = "semantic.model."

    def state_dict(self, *args, destination=None, prefix: str = "", keep_vars: bool = False):
        sd = super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)
        if not self.save_frozen_vfm:
            for k in [k for k in sd.keys() if k.startswith(prefix + self._FROZEN_PREFIX)]:
                sd.pop(k)
        return sd

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        if not self.save_frozen_vfm:
            state_dict = dict(state_dict)
            for k, v in super().state_dict().items():
                if k.startswith(self._FROZEN_PREFIX) and k not in state_dict:
                    state_dict[k] = v
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    # ------------------------------------------------------------------ forward
    def forward(self, batched_inputs):
        imgs = [(x["image"].to(self.device).float() / 255.0 - self.pixel_mean) / self.pixel_std
                for x in batched_inputs]
        images = ImageList.from_tensors(imgs, self.size_divisibility)  # pad 0 = ImageNet mean colour
        xn = images.tensor
        x01 = xn * self.pixel_std + self.pixel_mean
        in_hw = (int(xn.shape[-2]), int(xn.shape[-1]))
        valid_hw = valid_sizes(batched_inputs, images.image_sizes)

        # ---- Module I, part 1: degradation estimator (needed first by plan B)
        d = dmap = thumbs = None
        if self.dafe.enable:
            d, dmap, thumbs = self.dafe.estimate(x01, valid_hw)
        if self.keep_vis:  # tools/pdsnet/visualize.py and vis_components.py (any decoder)
            self.vis = {"dmap": dmap, "prior": None, "valid_hw": valid_hw}
        d_seg, dmap_seg = d, dmap
        if dmap is not None and self.dafe.detach_for_seg:
            d_seg, dmap_seg = d.detach(), dmap.detach()

        # ---- frozen semantic stream -> DAFE
        taps = self.semantic(xn, code=d_seg if self.semantic.planb else None)
        taps = self.dafe.enhance(taps, d, dmap, valid_hw, in_hw)

        e2 = None
        if self.pixel_decoder_name == "fbr":
            s8, s16, s32 = self.dafe.pyramid(taps)
            details = self.detail(xn) if self.detail is not None else (None, None, None)
            P = None
            if self.prior is not None:
                kb = dmap_seg[:, BLUR:BLUR + 1] if dmap_seg is not None else None
                P = self.prior(x01, valid_hw, kb)
            dblur = None
            if dmap_seg is not None and self.decoder.uses_deg:
                dblur = {s: paste_map(dmap_seg[:, BLUR:BLUR + 1], valid_hw, (in_hw[0] // s, in_hw[1] // s), in_hw)
                         for s in (16, 8, 4)}
            f8, e4, e2 = self.decoder(s8, s16, details, P, dblur)
            memory, mask_features = [s32, s16, f8], e4
            if self.keep_vis:
                self.vis["prior"] = P
        else:
            mask_features, _, memory = self.decoder.forward_features(self.tap_pyramid(taps))

        outputs = self.query_decoder(memory, mask_features)
        mask_embed = outputs.pop("mask_embed", None)
        if self.refiner is not None and e2 is not None:
            outputs["pred_masks"] = self.refiner(outputs["pred_masks"], mask_embed, e2)

        if self.training:
            targets = self.prepare_targets(batched_inputs, images)
            losses = self.criterion(outputs, targets)
            for k in list(losses.keys()):
                if k in self.criterion.weight_dict:
                    losses[k] = losses[k] * self.criterion.weight_dict[k]
                else:
                    losses.pop(k)
            if self.dafe.enable and self.dafe.rank_weight > 0:
                losses["loss_deg_rank"] = self.dafe.rank_loss(thumbs, dmap)
            return losses
        return self.inference(outputs, batched_inputs, images)

    # ------------------------------------------------------------------ training targets
    def prepare_targets(self, batched_inputs, images: ImageList):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []
        for x in batched_inputs:
            inst = x["instances"].to(self.device)
            gt_masks = inst.gt_masks
            if not torch.is_tensor(gt_masks):  # BitMasks
                gt_masks = gt_masks.tensor
            padded = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
            padded[:, :gt_masks.shape[1], :gt_masks.shape[2]] = gt_masks
            new_targets.append({"labels": inst.gt_classes, "masks": padded})
        return new_targets

    # ------------------------------------------------------------------ inference (as Mask2Former)
    def inference(self, outputs, batched_inputs, images: ImageList):
        mask_cls_results = outputs["pred_logits"]
        mask_pred_results = F.interpolate(outputs["pred_masks"], size=tuple(images.tensor.shape[-2:]),
                                          mode="bilinear", align_corners=False)
        del outputs
        processed = []
        for mask_cls, mask_pred, inp, image_size in zip(mask_cls_results, mask_pred_results, batched_inputs,
                                                        images.image_sizes):
            height = inp.get("height", image_size[0])
            width = inp.get("width", image_size[1])
            mask_pred = retry_if_cuda_oom(sem_seg_postprocess)(mask_pred, image_size, height, width)
            mask_cls = mask_cls.to(mask_pred)
            processed.append({"instances": retry_if_cuda_oom(self.instance_inference)(mask_cls, mask_pred)})
        return processed

    def instance_inference(self, mask_cls, mask_pred):
        image_size = mask_pred.shape[-2:]
        scores = F.softmax(mask_cls, dim=-1)[:, :-1]                                  # (Q, K)
        labels = torch.arange(self.num_classes, device=self.device).unsqueeze(0).repeat(
            self.num_queries, 1).flatten(0, 1)
        k = min(self.test_topk_per_image, scores.numel())
        scores_per_image, topk_indices = scores.flatten(0, 1).topk(k, sorted=False)
        labels_per_image = labels[topk_indices]
        topk_indices = torch.div(topk_indices, self.num_classes, rounding_mode="floor")
        mask_pred = mask_pred[topk_indices]
        result = Instances(image_size)
        result.pred_masks = (mask_pred > 0).float()
        result.pred_boxes = Boxes(torch.zeros(mask_pred.size(0), 4))  # boxes are not evaluated (segm AP only)
        mask_scores = (mask_pred.sigmoid().flatten(1) * result.pred_masks.flatten(1)).sum(1) / (
            result.pred_masks.flatten(1).sum(1) + 1e-6)
        result.scores = scores_per_image * mask_scores
        result.pred_classes = labels_per_image
        return result

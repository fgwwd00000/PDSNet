"""Criterion of PDS-Net: Mask2Former's set criterion (Hungarian matching, CE + point-sampled
BCE / Dice) plus the boundary-aware point loss L_bd of FBR.

Mask2Former and PointRend (Kirillov et al., CVPR 2020) sample the supervised points by
the *predicted* uncertainty, so points that the model is confidently wrong about at the
true boundary are often missed. L_bd adds points sampled uniformly from the
*ground-truth* boundary band (dilation minus erosion of each matched GT mask) and applies
BCE + Dice there. It works at any prediction resolution (point sampling), so it supervises
the refined 1/2-resolution masks and the 1/4-resolution auxiliary masks alike.
"""
import torch
import torch.nn.functional as F

from detectron2.projects.point_rend.point_features import point_sample

from ..criterion import SetCriterion, dice_loss_jit, sigmoid_ce_loss_jit
from ...utils.misc import nested_tensor_from_tensor_list


@torch.no_grad()
def boundary_point_coords(masks: torch.Tensor, num_points: int, band: int = 3) -> torch.Tensor:
    """masks (N, H, W) in {0, 1} -> (N, K, 2) normalised (x, y) in [0, 1], uniformly sampled from the
    boundary band of half width ``band`` pixels and jittered inside each pixel. A mask with an empty
    band falls back to uniform sampling."""
    N, H, W = masks.shape
    m = masks[:, None].float()
    k = 2 * int(band) + 1
    dil = F.max_pool2d(m, k, 1, int(band))
    ero = -F.max_pool2d(-m, k, 1, int(band))
    ring = (dil - ero)[:, 0].flatten(1)                               # (N, H*W)
    idx = torch.multinomial(ring + 1e-6, num_points, replacement=True)
    ys = torch.div(idx, W, rounding_mode="floor").float()
    xs = (idx % W).float()
    jit = torch.rand(N, num_points, 2, device=masks.device)
    return torch.stack([(xs + jit[..., 0]) / W, (ys + jit[..., 1]) / H], dim=-1)


class PDSNetCriterion(SetCriterion):
    def __init__(self, *args, boundary_points: int = 3136, boundary_band: int = 3, **kwargs):
        super().__init__(*args, **kwargs)
        self.boundary_points = int(boundary_points)
        self.boundary_band = int(boundary_band)

    def loss_boundary(self, outputs, targets, indices, num_masks):
        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"][src_idx]                    # (N, h, w)
        if src_masks.shape[0] == 0:
            return {"loss_bd": outputs["pred_masks"].sum() * 0.0}
        target_masks, _ = nested_tensor_from_tensor_list([t["masks"] for t in targets]).decompose()
        target_masks = target_masks.to(src_masks)[tgt_idx]           # (N, H, W)
        with torch.no_grad():
            coords = boundary_point_coords(target_masks, self.boundary_points, self.boundary_band)
            labels = point_sample(target_masks[:, None], coords, align_corners=False).squeeze(1)
        logits = point_sample(src_masks[:, None], coords, align_corners=False).squeeze(1)
        loss = sigmoid_ce_loss_jit(logits, labels, num_masks) + dice_loss_jit(logits, labels, num_masks)
        return {"loss_bd": loss}

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        if loss == "boundary":
            return self.loss_boundary(outputs, targets, indices, num_masks)
        return super().get_loss(loss, outputs, targets, indices, num_masks)

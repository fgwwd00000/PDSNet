"""Query decoder of PDS-Net: the masked-attention transformer decoder of Mask2Former
(Cheng et al., CVPR 2022), used without any change.

The only addition is a forward hook on ``mask_embed`` that keeps the query mask
embeddings e_q of the last layer, which the 1/2-resolution mask refinement of FBR needs.
"""
import torch

from ..transformer_decoder.mask2former_transformer_decoder import MultiScaleMaskedTransformerDecoder


class PDSQueryDecoder(MultiScaleMaskedTransformerDecoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_embed = None
        self.mask_embed.register_forward_hook(self._keep_embed)

    def _keep_embed(self, _module, _inputs, output: torch.Tensor):
        self._last_embed = output  # (B, Q, mask_dim); the last call is the final layer

    def forward(self, x, mask_features, mask=None):
        out = super().forward(x, mask_features, mask)
        out["mask_embed"] = self._last_embed
        self._last_embed = None
        return out

# PDS-Net: parallel dual-stream network for underwater instance segmentation.
# Config keys added on top of the DiveSeg / Mask2Former config (add_maskformer2_config).
from detectron2.config import CfgNode as CN


def add_pdsnet_config(cfg):
    cfg.MODEL.PDSNET = CN()

    # ------------------------------------------------------------------ framework: frozen semantic stream (DINOv3 only)
    cfg.MODEL.PDSNET.VFM = "dinov3_vitl16"          # torch.hub entry of facebookresearch/dinov3
    cfg.MODEL.PDSNET.VFM_LOADER = "hub"             # "hub" (official repo, local clone) or "hf" (transformers)
    cfg.MODEL.PDSNET.VFM_REPO = "./third_party/dinov3"
    cfg.MODEL.PDSNET.VFM_WEIGHT = "./checkpoints/dinov3_vitl16_pretrain_lvd1689m.pth"
    cfg.MODEL.PDSNET.VFM_HF_PATH = ""               # e.g. ./checkpoints/dinov3-vitl16-pretrain-lvd1689m
    cfg.MODEL.PDSNET.TAP_LAYERS = [5, 11, 17, 23]   # 0-based block indices -> T6, T12, T18, T24 of ViT-L
    cfg.MODEL.PDSNET.HIDDEN_DIM = 256
    # "fbr": PDS-Net decoder; "msdeform": Mask2Former's pixel decoder on resampled taps (plain baseline)
    cfg.MODEL.PDSNET.PIXEL_DECODER = "fbr"
    # checkpoints skip the frozen encoder weights (they are re-loaded from VFM_WEIGHT at construction)
    cfg.MODEL.PDSNET.SAVE_FROZEN_VFM = False

    # ------------------------------------------------------------------ framework: detail stream
    cfg.MODEL.PDSNET.DETAIL = CN()
    cfg.MODEL.PDSNET.DETAIL.ENABLE = True
    cfg.MODEL.PDSNET.DETAIL.CHANNELS = [32, 64, 128]  # strides 2 / 4 / 8

    # ------------------------------------------------------------------ Module I: DAFE
    cfg.MODEL.PDSNET.DAFE = CN()
    cfg.MODEL.PDSNET.DAFE.ENABLE = True
    cfg.MODEL.PDSNET.DAFE.CODE_DIM = 64
    cfg.MODEL.PDSNET.DAFE.THUMB = 256             # estimator input; maps D are THUMB/4
    cfg.MODEL.PDSNET.DAFE.CCC = True
    cfg.MODEL.PDSNET.DAFE.CCC_MODE = "both"       # "both" | "diag" (FiLM only) | "lowrank"   (ablation)
    cfg.MODEL.PDSNET.DAFE.CCC_RANK = 16
    cfg.MODEL.PDSNET.DAFE.WCS = True
    cfg.MODEL.PDSNET.DAFE.WCS_KERNEL = 5
    cfg.MODEL.PDSNET.DAFE.WCS_GMAX = 2.0
    cfg.MODEL.PDSNET.DAFE.WCS_GROUPS = 8
    cfg.MODEL.PDSNET.DAFE.WCS_WIENER = True       # ablation: False = plain contrast stretching
    cfg.MODEL.PDSNET.DAFE.RANK_WEIGHT = 0.1       # typed ranking self-supervision of the estimator (0 = off)
    cfg.MODEL.PDSNET.DAFE.RANK_MARGIN = 0.1
    cfg.MODEL.PDSNET.DAFE.DETACH_FOR_SEG = False  # True: the segmentation loss does not update the estimator
    cfg.MODEL.PDSNET.DAFE.LR_MULT = 1.0           # learning-rate multiplier of the estimator

    # ------------------------------------------------------------------ Module II: FBR
    cfg.MODEL.PDSNET.FBR = CN()
    cfg.MODEL.PDSNET.FBR.ENABLE = True            # False: plain fusion, masks at 1/4, no L_bd
    cfg.MODEL.PDSNET.FBR.PHC = True               # phase-guided sub-band compensation
    cfg.MODEL.PDSNET.FBR.REFINE = True            # 1/2-resolution mask refinement
    cfg.MODEL.PDSNET.FBR.REFINE_DIM = 64
    cfg.MODEL.PDSNET.FBR.PRIOR = "pc"             # "pc" | "sobel" | "hfamp" | "none"   (prior ablation)
    cfg.MODEL.PDSNET.FBR.USE_DEG_GATE = True      # the sub-band gates also see D_blur
    cfg.MODEL.PDSNET.FBR.PC_SCALES = 4
    cfg.MODEL.PDSNET.FBR.PC_ORIENTS = 4
    cfg.MODEL.PDSNET.FBR.PC_MIN_WAVELENGTH = 3.0
    cfg.MODEL.PDSNET.FBR.PC_MULT = 2.1
    cfg.MODEL.PDSNET.FBR.PC_SIGMA_ONF = 0.55
    cfg.MODEL.PDSNET.FBR.PC_LEARNABLE = True      # learnable log-Gabor bank
    cfg.MODEL.PDSNET.FBR.PC_COLOR = True          # luminance + two opponent channels
    cfg.MODEL.PDSNET.FBR.PC_ADAPTIVE_T = True     # ablation: False = Kovesi's global threshold
    cfg.MODEL.PDSNET.FBR.PC_K_NOISE = 2.0
    cfg.MODEL.PDSNET.FBR.PC_MAX_SIDE = 1344       # PC is computed at most at this resolution (test)
    cfg.MODEL.PDSNET.FBR.PC_MAX_SIDE_TRAIN = 512  # ... and during training (memory)

    # ------------------------------------------------------------------ boundary-aware point loss L_bd (FBR)
    cfg.MODEL.PDSNET.LOSS = CN()
    cfg.MODEL.PDSNET.LOSS.BOUNDARY_WEIGHT = 2.0   # 0 = off
    cfg.MODEL.PDSNET.LOSS.BOUNDARY_POINTS = 3136  # points per matched mask
    cfg.MODEL.PDSNET.LOSS.BOUNDARY_BAND = 3       # half width (pixels, input resolution) of the GT boundary band

    # ------------------------------------------------------------------ plan B (only if the go/no-go check fails)
    cfg.MODEL.PDSNET.PLANB = CN()
    cfg.MODEL.PDSNET.PLANB.ENABLE = False
    cfg.MODEL.PDSNET.PLANB.LAST_K = 4
    cfg.MODEL.PDSNET.PLANB.RANK = 8

    # ------------------------------------------------------------------ data (mapper "pdsnet_instance")
    cfg.INPUT.TEST_RESIZE_SHORT = 0   # 0 = DiveSeg protocol (no test-time resize)
    cfg.INPUT.TEST_RESIZE_MAX = 1333

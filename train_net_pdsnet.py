"""Training / evaluation script of PDS-Net (single GPU, detectron2).

    python train_net_pdsnet.py --num-gpus 1 \
        --config-file configs/UIIS/instance-segmentation/pdsnet/pdsnet_dinov3_vitl16_480.yaml

    python train_net_pdsnet.py --num-gpus 1 --eval-only \
        --config-file configs/UIIS/instance-segmentation/pdsnet/pdsnet_dinov3_vitl16_480.yaml \
        MODEL.WEIGHTS out_put/PDSNet_UIIS_L/model_final.pth

Differences to DiveSeg's train_net.py: no hard-coded CUDA_VISIBLE_DEVICES, the PDS-Net
mapper (no style image), segm-only COCO evaluation (Mask2Former predicts no boxes), frozen
parameters are excluded from the optimizer, and the estimator of DAFE can get its own
learning-rate multiplier.
"""
import copy
import itertools
import logging
import os
import warnings
from collections import OrderedDict
from typing import Any, Dict, List, Set

import torch

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, build_detection_test_loader, build_detection_train_loader
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from detectron2.evaluation import COCOEvaluator, verify_results
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger

from mask2former import (
    COCOInstanceNewBaselineDatasetMapper,
    PDSNetInstanceDatasetMapper,
    add_maskformer2_config,
    add_pdsnet_config,
)
from mask2former.data.datasets import register_pdsnet_sweeps  # noqa: F401  (robustness-sweep datasets)

warnings.filterwarnings("ignore", category=UserWarning)


def _mapper(cfg, is_train: bool):
    name = cfg.INPUT.DATASET_MAPPER_NAME
    if name == "pdsnet_instance":
        return PDSNetInstanceDatasetMapper(cfg, is_train)
    if name == "coco_instance_new_baseline":
        return COCOInstanceNewBaselineDatasetMapper(cfg, is_train)
    raise ValueError(f"unsupported INPUT.DATASET_MAPPER_NAME {name} for PDS-Net")


class Trainer(DefaultTrainer):
    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(cfg, mapper=_mapper(cfg, True))

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        return build_detection_test_loader(cfg, dataset_name, mapper=_mapper(cfg, False))

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference", dataset_name)
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if evaluator_type != "coco":
            raise NotImplementedError(f"no evaluator for {dataset_name} ({evaluator_type})")
        return COCOEvaluator(dataset_name, tasks=("segm",), output_dir=output_folder)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        defaults = {"lr": cfg.SOLVER.BASE_LR, "weight_decay": cfg.SOLVER.WEIGHT_DECAY}
        norm_types = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d, torch.nn.SyncBatchNorm,
                      torch.nn.GroupNorm, torch.nn.InstanceNorm1d, torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d,
                      torch.nn.LayerNorm, torch.nn.LocalResponseNorm)
        # zero-initialised scales and filter parameters of DAFE / FBR: no weight decay
        no_decay_names = {"gamma", "alpha", "log_tau2", "log_f0", "sig_raw", "th_raw"}
        est_mult = cfg.MODEL.PDSNET.DAFE.LR_MULT

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for module_name, module in model.named_modules():
            for pname, value in module.named_parameters(recurse=False):
                if not value.requires_grad or value in memo:
                    continue
                memo.add(value)
                hp = copy.copy(defaults)
                if module_name.startswith("dafe.estimator"):
                    hp["lr"] = hp["lr"] * est_mult
                if isinstance(module, norm_types):
                    hp["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY_NORM
                elif isinstance(module, torch.nn.Embedding):
                    hp["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY_EMBED
                elif pname in no_decay_names:
                    hp["weight_decay"] = 0.0
                params.append({"params": [value], **hp})

        def maybe_add_full_model_gradient_clipping(optim):
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (cfg.SOLVER.CLIP_GRADIENTS.ENABLED and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                      and clip_norm_val > 0.0)

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        if cfg.SOLVER.OPTIMIZER == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(params, cfg.SOLVER.BASE_LR)
        elif cfg.SOLVER.OPTIMIZER == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM)
        else:
            raise NotImplementedError(f"no optimizer type {cfg.SOLVER.OPTIMIZER}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer


def setup(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    add_pdsnet_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="mask2former")
    return cfg


def log_parameters(model):
    logger = logging.getLogger("mask2former")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups = OrderedDict()
    for name, p in model.named_parameters():
        if p.requires_grad:
            key = name.split(".")[0]
            groups[key] = groups.get(key, 0) + p.numel()
    logger.info("parameters: total %.2fM | trainable %.2fM | frozen %.2fM", total / 1e6, trainable / 1e6,
                (total - trainable) / 1e6)
    logger.info("trainable by part: " + ", ".join(f"{k} {v / 1e6:.2f}M" for k, v in groups.items()))


def main(args):
    cfg = setup(args)
    if args.eval_only:
        model = Trainer.build_model(cfg)
        log_parameters(model)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=args.resume)
        res = Trainer.test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
        return res
    trainer = Trainer(cfg)
    log_parameters(trainer.model)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(main, args.num_gpus, num_machines=args.num_machines, machine_rank=args.machine_rank,
           dist_url=args.dist_url, args=(args,))

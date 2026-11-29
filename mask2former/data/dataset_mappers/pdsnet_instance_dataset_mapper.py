"""Dataset mapper of PDS-Net (``INPUT.DATASET_MAPPER_NAME = "pdsnet_instance"``).

Same augmentation as DiveSeg's ``coco_instance_new_baseline`` mapper (flip, large-scale
jitter, fixed-size crop), with two differences:
  * no Fourier "style image" (``image_a``) is computed: PDS-Net does not use it;
  * the size of the real image content inside the padded crop is stored as ``valid_hw``,
    so that the degradation estimator and the phase-congruency prior ignore the padding.
Optional test-time resize (``INPUT.TEST_RESIZE_SHORT > 0``); 0 keeps DiveSeg's protocol.
"""
import copy
import logging

import numpy as np
import torch

from detectron2.config import configurable
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T

from .coco_instance_new_baseline_dataset_mapper import convert_coco_poly_to_mask

__all__ = ["PDSNetInstanceDatasetMapper"]


def build_pdsnet_transforms(cfg, is_train: bool):
    aug = []
    if is_train:
        size = cfg.INPUT.IMAGE_SIZE
        if cfg.INPUT.RANDOM_FLIP != "none":
            aug.append(T.RandomFlip(horizontal=cfg.INPUT.RANDOM_FLIP == "horizontal",
                                    vertical=cfg.INPUT.RANDOM_FLIP == "vertical"))
        aug.extend([
            T.ResizeScale(min_scale=cfg.INPUT.MIN_SCALE, max_scale=cfg.INPUT.MAX_SCALE,
                          target_height=size, target_width=size),
            T.FixedSizeCrop(crop_size=(size, size)),
        ])
    elif cfg.INPUT.TEST_RESIZE_SHORT > 0:
        aug.append(T.ResizeShortestEdge(short_edge_length=cfg.INPUT.TEST_RESIZE_SHORT,
                                        max_size=cfg.INPUT.TEST_RESIZE_MAX, sample_style="choice"))
    return aug


class PDSNetInstanceDatasetMapper:
    @configurable
    def __init__(self, is_train: bool = True, *, tfm_gens, image_format):
        self.tfm_gens = tfm_gens
        self.img_format = image_format
        self.is_train = is_train
        logging.getLogger(__name__).info(
            "[PDSNetInstanceDatasetMapper] transforms ({}): {}".format("train" if is_train else "test", tfm_gens))

    @classmethod
    def from_config(cls, cfg, is_train: bool = True):
        return {"is_train": is_train, "tfm_gens": build_pdsnet_transforms(cfg, is_train),
                "image_format": cfg.INPUT.FORMAT}

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)

        valid = np.ones(image.shape[:2], dtype=np.uint8)
        image, transforms = T.apply_transform_gens(self.tfm_gens, image)
        valid = transforms.apply_segmentation(valid) == 1   # padding gets 0 or 255 depending on the version
        rows, cols = np.nonzero(valid.any(axis=1))[0], np.nonzero(valid.any(axis=0))[0]
        vh = int(rows.max()) + 1 if rows.size else image.shape[0]
        vw = int(cols.max()) + 1 if cols.size else image.shape[1]
        dataset_dict["valid_hw"] = (vh, vw)
        image_shape = image.shape[:2]
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))

        if not self.is_train:
            dataset_dict.pop("annotations", None)
            return dataset_dict

        if "annotations" in dataset_dict:
            for anno in dataset_dict["annotations"]:
                anno.pop("keypoints", None)
            annos = [utils.transform_instance_annotations(obj, transforms, image_shape)
                     for obj in dataset_dict.pop("annotations") if obj.get("iscrowd", 0) == 0]
            instances = utils.annotations_to_instances(annos, image_shape)
            instances.gt_boxes = instances.gt_masks.get_bounding_boxes()
            instances = utils.filter_empty_instances(instances)
            h, w = instances.image_size
            if hasattr(instances, "gt_masks"):
                instances.gt_masks = convert_coco_poly_to_mask(instances.gt_masks.polygons, h, w)
            dataset_dict["instances"] = instances
        return dataset_dict

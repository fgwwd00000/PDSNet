"""Registers the synthetic robustness sweeps written by tools/pdsnet/make_sweep.py.

Layout: <PDSNET_SWEEP_ROOT or data/sweeps>/<base dataset>/<type>_<level>/<images>
Registered name: "<base dataset>_sweep_<type>_<level>" (same annotations as the base dataset).
"""
import os

from detectron2.data import DatasetCatalog, MetadataCatalog

from .register_UIIS import custom_dataset_loader

SWEEP_ROOT = os.environ.get("PDSNET_SWEEP_ROOT", os.path.join("data", "sweeps"))


def register_sweeps(root: str = SWEEP_ROOT):
    names = []
    if not os.path.isdir(root):
        return names
    known = set(DatasetCatalog.list())
    for base in sorted(os.listdir(root)):
        if base not in known:
            continue
        meta = MetadataCatalog.get(base)
        for sub in sorted(os.listdir(os.path.join(root, base))):
            img_root = os.path.join(root, base, sub)
            name = f"{base}_sweep_{sub}"
            if not os.path.isdir(img_root) or name in known:
                continue
            DatasetCatalog.register(name, lambda j=meta.json_file, r=img_root: custom_dataset_loader(j, r))
            MetadataCatalog.get(name).set(
                json_file=meta.json_file, image_root=img_root, evaluator_type="coco",
                thing_classes=meta.thing_classes,
                thing_dataset_id_to_contiguous_id=meta.thing_dataset_id_to_contiguous_id)
            names.append(name)
    return names


register_sweeps()

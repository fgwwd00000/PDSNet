# PDSNet
PDS-Net: A Degradation-Aware Parallel Dual-Stream Network for Underwater Instance Segmentation

# PDS-Net: A Degradation-Aware Parallel Dual-Stream Network for Underwater Instance Segmentation
本仓库在 DiveSeg（AAAI 2026）代码基础上实现 PDS-Net。


## 1. 环境

DINOv3 官方仓库要求 PyTorch ≥ 2.7.1

```bash
conda create -n pdsnet python=3.11 -y && conda activate pdsnet
pip install torch==2.7.1 torchvision --index-url https://download.pytorch.org/whl/cu126
pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install -r requirements.txt
cd mask2former/modeling/pixel_decoder/ops && sh make.sh && cd -
```

DINOv3 有两种加载方式，任选其一：

- **官方仓库（默认，`VFM_LOADER: "hub"`）**：`git clone https://github.com/facebookresearch/dinov3 third_party/dinov3`，
  在 Meta 的下载页申请权限后用 wget 下载 ViT-L/16（LVD-1689M）权重，放到 `checkpoints/`。然后把配置里的
  `MODEL.PDSNET.VFM_WEIGHT` 改成实际文件名（形如 `dinov3_vitl16_pretrain_lvd1689m-xxxxxxxx.pth`）。
- **HuggingFace（`VFM_LOADER: "hf"`）**：`pip install "transformers>=4.56"`，把 `facebook/dinov3-vitl16-pretrain-lvd1689m`
  下载到本地，设置 `MODEL.PDSNET.VFM_HF_PATH`。


## 2. 训练与测试

```bash
# UIIS
python train_net_pdsnet.py --num-gpus 1 --config-file configs/UIIS/instance-segmentation/pdsnet/pdsnet_dinov3_vitl16_480.yaml
# USIS10K（多类 / 类别无关）
python train_net_pdsnet.py --num-gpus 1 --config-file configs/USIS10K/instance-segmentation/pdsnet/pdsnet_dinov3_vitl16_480.yaml
python train_net_pdsnet.py --num-gpus 1 --config-file configs/USIS10K/Class_Agnostic/pdsnet/pdsnet_dinov3_vitl16_480.yaml
# 测试
python train_net_pdsnet.py --num-gpus 1 --eval-only --config-file <同上> MODEL.WEIGHTS out_put/PDSNet_UIIS_L/model_final.pth
```



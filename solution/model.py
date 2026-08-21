"""模型构建：5 通道输入的 YOLOv8（RGB + 红外 + 深度），支持预训练权重迁移。"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel


def build_model(cfg: dict, num_channels: int = 5, num_classes: int = 12) -> DetectionModel:
    """构建 ch=5、nc=12 的 YOLOv8 检测模型。

    - 第一层卷积通道数由 3 改为 num_channels（RGB + 红外 + 深度）。
    - 若 cfg['pretrained'] 为 True，下载 COCO 预训练权重并迁移：
      形状一致的层（backbone/neck/box 头）直接拷贝；第一层新增通道用 RGB 均值初始化；
      分类头（nc=80 -> 12）形状不匹配，保留随机初始化。
    """
    model = DetectionModel(cfg["model"] + ".yaml", ch=num_channels, nc=num_classes)

    if cfg.get("pretrained", True):
        try:
            _transfer_pretrained(model, cfg["model"])
            print(f"[model] 已迁移 COCO 预训练权重到 {num_channels} 通道输入")
        except Exception as e:
            print(f"[model] 预训练权重迁移失败（{e}），改用随机初始化")

    # 训练损失所需超参（与 ultralytics 默认一致）
    model.args = SimpleNamespace(
        box=7.5, cls=0.5, dfl=1.5, label_smoothing=0.0,
        # 兼容个别版本对以下字段的访问
        pose=12.0, kobj=1.0, nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.0, copy_paste=0.0,
    )
    return model


def _transfer_pretrained(model: DetectionModel, model_name: str) -> None:
    """把 COCO 预训练权重（同名 .pt）迁移到新结构。"""
    from pathlib import Path
    local = Path(__file__).resolve().parent / f"{model_name}.pt"
    # 优先用本地同名 .pt（在 solution 目录），不存在再走 YOLO 自动下载
    src = YOLO(str(local) if local.exists() else f"{model_name}.pt")
    src_state = src.model.state_dict()
    dst_state = model.state_dict()

    stem_key = "model.0.conv.weight"
    for k, v in dst_state.items():
        if k == stem_key and v.shape[1] > 3:
            src_w = src_state[stem_key]  # [out, 3, k, k]
            new_w = v.clone()
            new_w[:, :3] = src_w
            new_w[:, 3:] = src_w.mean(dim=1, keepdim=True)  # 新增通道用 RGB 均值
            dst_state[k] = new_w
        elif k in src_state and src_state[k].shape == v.shape:
            dst_state[k] = src_state[k]

    model.load_state_dict(dst_state)

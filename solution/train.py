"""训练入口：多模态 YOLOv8 训练循环（含进度条、AMP、checkpoint、周期 mAP 评估）。

用法：
    python train.py [--config config.yaml] [--epochs 200] [--batch 16] [--imgsz 640]
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import common
from dataset import build_datasets, train_collate
from infer import eval_map
from model import build_model


def make_optimizer(model, lr0: float, momentum: float = 0.937, weight_decay: float = 0.0005):
    """YOLO 风格 SGD：bias 不衰减、BN 不衰减、bias 用更低 lr。"""
    g0, g1, g2 = [], [], []  # conv 权重 / BN 权重 / bias
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            g2.append(p)
        elif "bn" in name or ".bn" in name:
            g1.append(p)
        else:
            g0.append(p)
    return torch.optim.SGD(
        [
            {"params": g0},
            {"params": g1, "weight_decay": 0.0},
            {"params": g2, "lr": lr0 * 0.1, "weight_decay": 0.0},
        ],
        lr=lr0, momentum=momentum, nesterov=True, weight_decay=weight_decay,
    )


def lr_at(step: int, warmup_steps: int, total_steps: int, lr0: float, final_factor: float = 0.01) -> float:
    """线性 warmup + 余弦退火。"""
    if step < warmup_steps:
        return lr0 * (0.1 + 0.9 * step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr0 * final_factor + 0.5 * (lr0 - lr0 * final_factor) * (1 + math.cos(math.pi * progress))


def save_ckpt(path: Path, model, epoch: int, best_map: float, imgsz: int, nc: int, ch: int) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_map": best_map,
            "names": common.NAMES,
            "imgsz": imgsz,
            "nc": nc,
            "ch": ch,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--lr0", type=float, default=None)
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    root = Path(cfg["root"])
    weights_dir = Path(cfg["weights_dir"])
    weights_dir.mkdir(parents=True, exist_ok=True)

    nc = len(cfg["names"])
    ch = 5  # RGB(3) + 红外(1) + 深度(1)
    imgsz = args.imgsz or cfg["imgsz"]
    epochs = args.epochs or cfg["epochs"]
    batch = args.batch or cfg["batch"]
    lr0 = args.lr0 or cfg["lr0"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    print(f"设备: {device}   模型: {cfg['model']}   imgsz={imgsz}   epochs={epochs}   batch={batch}")

    # 数据
    train_ds, val_ds = build_datasets(
        cfg["processed_dir"], imgsz=imgsz,
        mosaic_prob=cfg.get("mosaic_prob", 0.0),
        copy_paste_prob=cfg.get("copy_paste_prob", 0.0),
    )
    print(f"训练样本: {len(train_ds)}   验证样本: {len(val_ds)}")
    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, num_workers=cfg.get("workers", 4),
        collate_fn=train_collate, pin_memory=True, persistent_workers=cfg.get("workers", 4) > 0,
        drop_last=True,
    )

    # 模型
    model = build_model(cfg, num_channels=ch, num_classes=nc).to(device)

    # 断点续训
    start_epoch = 0
    best_map = 0.0
    last_path = weights_dir / "last.pt"
    if cfg.get("resume") and last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_map = ckpt.get("best_map", 0.0)
        print(f"从 {last_path} 续训，起始 epoch={start_epoch}，当前 best mAP={best_map:.4f}")

    optimizer = make_optimizer(model, lr0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    steps_per_epoch = len(train_loader)
    warmup_epochs = min(3, max(1, epochs // 10))
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = epochs * steps_per_epoch
    eval_interval = max(1, min(5, epochs // 10))  # 每 N 个 epoch 评估一次

    global_step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", ncols=120)
        running = {"box_loss": 0.0, "cls_loss": 0.0, "dfl_loss": 0.0}
        t0 = time.time()

        for step, batch in enumerate(pbar):
            lr = lr_at(global_step, warmup_steps, total_steps, lr0)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss, loss_dict = model(batch)
                total = loss.sum()

            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            for k in running:
                running[k] += float(loss_dict[k].detach())
            global_step += 1

            pbar.set_postfix({
                "box": f"{running['box_loss'] / (step + 1):.3f}",
                "cls": f"{running['cls_loss'] / (step + 1):.3f}",
                "dfl": f"{running['dfl_loss'] / (step + 1):.3f}",
                "lr": f"{lr:.5f}",
            })

        # epoch 结束，存 last
        save_ckpt(last_path, model, epoch, best_map, imgsz, nc, ch)

        # 周期评估
        do_eval = (epoch + 1) % eval_interval == 0 or (epoch + 1) == epochs
        if do_eval:
            mAP, ap_cls = eval_map(model, val_ds, conf_thr=0.001, iou_thr=0.7, device=str(device))
            line = f"[Epoch {epoch + 1}] mAP@0.5:0.95 = {mAP:.4f}   ({time.time() - t0:.1f}s)"
            print("\n" + line)
            for name, ap in zip(common.NAMES, ap_cls):
                print(f"    {name:<16s} {ap:.4f}")
            if mAP > best_map:
                best_map = mAP
                save_ckpt(weights_dir / "best.pt", model, epoch, best_map, imgsz, nc, ch)
                print(f"    >> 新最佳，已存 best.pt (mAP={best_map:.4f})")

    print(f"\n训练完成。best mAP@0.5:0.95 = {best_map:.4f}，权重在 {weights_dir}")


if __name__ == "__main__":
    main()

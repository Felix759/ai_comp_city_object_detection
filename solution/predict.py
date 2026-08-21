"""推理：对测试集生成 YOLO txt 提交文件（每图一个）。

输出格式（每行 6 列，坐标归一化）：
    class_id cx cy w h confidence

用法：
    python predict.py [--config config.yaml] [--weights runs/best.pt]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

import common
from infer import run_detection
from model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default=None)
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    nc = len(cfg["names"])
    ch = 5
    imgsz = cfg["imgsz"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    weights = Path(args.weights) if args.weights else Path(cfg["weights_dir"]) / "best.pt"
    if not weights.exists():
        weights = Path(cfg["weights_dir"]) / "last.pt"
    print(f"使用权重: {weights}   设备: {device}")

    # 只建架构，加载自己的权重（不再走 COCO 预训练迁移）
    cfg_pred = dict(cfg)
    cfg_pred["pretrained"] = False
    model = build_model(cfg_pred, num_channels=ch, num_classes=nc).to(device)
    ckpt = torch.load(weights, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    manifest = common.load_manifest(cfg["processed_dir"])
    test_entries = manifest["test"]
    out_dir = Path(cfg["submission_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    conf_thr = cfg.get("conf_thr", 0.001)
    iou_thr = cfg.get("iou_thr", 0.7)

    for e in tqdm(test_entries, desc="推理", ncols=100):
        img = common.load_5ch(e)  # (H, W, 5) uint8
        h0, w0 = img.shape[:2]
        dets = run_detection(model, img, imgsz, conf_thr, iou_thr, device=str(device))  # [N,6] xyxy

        lines = []
        for d in dets:
            x1, y1, x2, y2, conf, cls = d
            cx = ((x1 + x2) / 2) / w0
            cy = ((y1 + y2) / 2) / h0
            w = (x2 - x1) / w0
            h = (y2 - y1) / h0
            lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.6f}")

        with open(out_dir / f"{e['stem']}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    print(f"完成。提交文件已写入: {out_dir}   （共 {len(test_entries)} 个 txt）")


if __name__ == "__main__":
    main()

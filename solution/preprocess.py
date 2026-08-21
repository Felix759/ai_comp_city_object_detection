"""离线预处理：深度图归一化 + 红外灰度/拉伸 -> 新的 processed 目录。

- 不改动原始训练集/测试集文件夹。
- 可见光直接复用原始文件（避免二次压缩），红外/深度统一保存为 8bit PNG。
- 生成 manifest.json，记录每个样本三个模态及标签的绝对路径。
- 训练集按 seed 划分为 train/val。

用法：
    python preprocess.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import common


def collect_stems(directory: Path) -> list[str]:
    """收集目录下所有 png/jpg 的 stem（去扩展名），排序保证确定性。"""
    exts = {".png", ".jpg", ".jpeg"}
    return sorted(p.stem for p in directory.iterdir() if p.suffix.lower() in exts)


def process_split(cfg: dict, split: str, stems: list[str], manifest: dict) -> None:
    """处理一个 split 的所有样本，写红外/深度到 processed，并填充 manifest。"""
    processed = Path(cfg["processed_dir"])
    if split in ("train", "val"):
        root = Path(cfg["train_root"])
        has_label = True
    else:
        root = Path(cfg["test_root"])
        has_label = False

    vis_dir = root / "visible"
    ir_dir = root / "infrared"
    dep_dir = root / "depth"
    lab_dir = root / "labels"

    out_ir = processed / "train" / "infrared" if split in ("train", "val") else processed / "test" / "infrared"
    out_dep = processed / "train" / "depth" if split in ("train", "val") else processed / "test" / "depth"
    out_ir.mkdir(parents=True, exist_ok=True)
    out_dep.mkdir(parents=True, exist_ok=True)

    lo, hi = cfg.get("depth_percentile", [1.0, 99.0])
    stretch = cfg.get("infrared_stretch", True)

    for stem in tqdm(stems, desc=f"预处理 {split}", ncols=100):
        try:
            vis_path = common.find_image(stem, vis_dir)
        except FileNotFoundError:
            continue  # 某模态缺失则跳过（一般不会发生）

        # 深度
        dep = common.read_depth(common.find_image(stem, dep_dir), lo, hi)
        dep_out = out_dep / (stem + ".png")
        Image.fromarray(dep).save(dep_out)

        # 红外
        ir = common.read_infrared(common.find_image(stem, ir_dir), stretch)
        ir_out = out_ir / (stem + ".png")
        Image.fromarray(ir).save(ir_out)

        entry = {
            "stem": stem,
            "visible": str(vis_path),
            "infrared": str(ir_out),
            "depth": str(dep_out),
        }
        if has_label:
            entry["label"] = str(lab_dir / (stem + ".txt"))
        manifest[split].append(entry)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    processed = Path(cfg["processed_dir"])
    (processed / "train").mkdir(parents=True, exist_ok=True)
    (processed / "test").mkdir(parents=True, exist_ok=True)

    train_root = Path(cfg["train_root"])
    test_root = Path(cfg["test_root"])

    train_stems = collect_stems(train_root / "visible")
    test_stems = collect_stems(test_root / "visible")
    print(f"训练集样本数: {len(train_stems)}   测试集样本数: {len(test_stems)}")

    # 划分 train/val
    rng = np.random.default_rng(cfg.get("seed", 42))
    order = rng.permutation(len(train_stems))
    n_val = int(len(train_stems) * cfg.get("val_ratio", 0.1))
    val_idx = set(order[:n_val].tolist())
    train_list = [s for i, s in enumerate(train_stems) if i not in val_idx]
    val_list = [s for i, s in enumerate(train_stems) if i in val_idx]
    print(f"划分: train={len(train_list)}  val={len(val_list)}")

    manifest = {"names": common.NAMES, "train": [], "val": [], "test": []}

    # 先处理 train/val（红外、深度落到 processed/train/ 下）
    process_split(cfg, "train", train_list, manifest)
    process_split(cfg, "val", val_list, manifest)
    # 处理 test
    process_split(cfg, "test", test_stems, manifest)

    # 排序保证顺序稳定
    for k in ("train", "val", "test"):
        manifest[k].sort(key=lambda x: x["stem"])

    with open(processed / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    print(f"完成。manifest 及预处理图像已写入: {processed}")


if __name__ == "__main__":
    main()

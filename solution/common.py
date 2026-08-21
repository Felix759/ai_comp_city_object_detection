"""公共工具：配置加载、类别、图像读取与归一化。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

NAMES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck",
    "tricycle", "awning-tricycle", "bus", "motor", "barrier", "others",
]

_IMG_EXTS = (".png", ".jpg", ".jpeg")

# 脚本所在目录：用于把相对路径（如 config.yaml）解析成绝对路径，避免依赖启动时的 cwd
_THIS_DIR = Path(__file__).resolve().parent


def load_config(path: str = "config.yaml") -> dict:
    """加载 UTF-8 的 yaml 配置（相对路径按本脚本所在目录解析）。"""
    p = Path(path)
    if not p.is_absolute():
        p = _THIS_DIR / p
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_image(stem: str, directory) -> Path:
    """按 stem 在目录里匹配 png/jpg/jpeg，返回第一个存在的路径。"""
    d = Path(directory)
    for ext in _IMG_EXTS:
        p = d / (stem + ext)
        if p.exists():
            return p
    raise FileNotFoundError(f"在 {directory} 中找不到 {stem} 对应的图像")


def percentile_stretch(arr: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """对单通道图做百分位截断 + min-max 拉伸到 0-255（uint8）。

    对 16bit 深度图 / 低对比度红外图都适用，尺度无关，抗离群点。
    """
    a = arr.astype(np.float32)
    p_lo, p_hi = np.percentile(a, [lo, hi])
    if p_hi - p_lo < 1e-3:
        return np.zeros_like(arr, dtype=np.uint8)
    a = np.clip(a, p_lo, p_hi)
    a = (a - p_lo) / (p_hi - p_lo) * 255.0
    return a.astype(np.uint8)


def read_depth(path: Path, lo: float = 1.0, hi: float = 99.0, stretch: bool = True) -> np.ndarray:
    """读取深度图，统一为 8bit 单通道。

    原始 16bit png 需归一化（stretch=True，预处理时用）；
    已预处理成 8bit 的文件读入时不再拉伸（stretch=False，训练/推理时用）。
    """
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.ndim == 3:  # 8bit RGB 存的灰度，取第一个通道
        arr = arr[:, :, 0]
    if stretch:
        arr = percentile_stretch(arr, lo, hi)
    return arr.astype(np.uint8)


def read_infrared(path: Path, stretch: bool = True) -> np.ndarray:
    """读取红外图，转单通道灰度，可选对比度拉伸。"""
    im = Image.open(path).convert("L")
    arr = np.asarray(im)
    if stretch:
        arr = percentile_stretch(arr)
    return arr


def read_visible_rgb(path: Path) -> np.ndarray:
    """读取可见光图为 RGB uint8 三通道 (H, W, 3)。"""
    return np.asarray(Image.open(path).convert("RGB"))


def load_manifest(processed_dir) -> dict:
    """读取预处理生成的 manifest.json。"""
    p = Path(processed_dir) / "manifest.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_5ch(entry: dict) -> np.ndarray:
    """把一个 manifest 样本读成 5 通道 uint8 图 (H, W, 5)：RGB(3)+红外(1)+深度(1)。"""
    rgb = read_visible_rgb(Path(entry["visible"]))
    ir = read_infrared(Path(entry["infrared"]), stretch=False)   # 预处理已拉伸
    depth = read_depth(Path(entry["depth"]), stretch=False)      # 预处理已 8bit
    return np.concatenate([rgb, ir[..., None], depth[..., None]], axis=-1)

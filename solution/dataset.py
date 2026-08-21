"""多模态数据集：RGB + 红外 + 深度 堆叠为 5 通道输入，含训练增强。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import common


def load_label_txt(path: Path) -> np.ndarray:
    """读取 YOLO 标签，返回 (N, 5) float32，列 = [cls, cx, cy, w, h]（归一化）。"""
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                p = line.strip().split()
                if len(p) < 5:
                    continue
                cls, cx, cy, w, h = float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
                # 清洗脏标签：归一化坐标 clamp 到 [0,1]（个别标注有 1.003 这类浮点误差）
                cx = min(max(cx, 0.0), 1.0)
                cy = min(max(cy, 0.0), 1.0)
                w = min(max(w, 0.0), 1.0)
                h = min(max(h, 0.0), 1.0)
                if w <= 0 or h <= 0:
                    continue
                rows.append([cls, cx, cy, w, h])
    except FileNotFoundError:
        pass
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.array(rows, dtype=np.float32)


def color_jitter(rgb: np.ndarray, h: float = 0.15) -> np.ndarray:
    """对 RGB 三通道做亮度/对比度/饱和度抖动（只作用于可见光，红外/深度不参与）。"""
    x = rgb.astype(np.float32)
    b = np.random.uniform(1 - h, 1 + h)
    x *= b
    c = np.random.uniform(1 - h, 1 + h)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * c + mean
    s = np.random.uniform(1 - h, 1 + h)
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * s
    return np.clip(x, 0, 255).astype(np.uint8)


def letterbox(img: np.ndarray, imgsz: int, boxes_xywh_norm: np.ndarray, pad: int = 114):
    """等比缩放 + 补边到 imgsz×imgsz，同时把归一化标签映射到补边后的坐标系。

    Args:
        img: (H, W, C) uint8
        imgsz: 目标边长
        boxes_xywh_norm: (N, 4) 相对原图的归一化 xywh
    Returns:
        out: (imgsz, imgsz, C)
        boxes_out: (N, 4) 相对补边后图像的归一化 xywh
        (r, top, left, h0, w0): 缩放比、pad 偏移、原图尺寸
    """
    h0, w0 = img.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    nh, nw = round(h0 * r), round(w0 * r)

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    out = np.full((imgsz, imgsz, img.shape[2]), pad, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized

    if len(boxes_xywh_norm):
        b = boxes_xywh_norm.copy()
        b[:, 0] = (b[:, 0] * w0 * r + left) / imgsz
        b[:, 1] = (b[:, 1] * h0 * r + top) / imgsz
        b[:, 2] = b[:, 2] * w0 * r / imgsz
        b[:, 3] = b[:, 3] * h0 * r / imgsz
        boxes_out = b
    else:
        boxes_out = boxes_xywh_norm
    return out, boxes_out, (r, top, left, h0, w0)


def _resize_pad_to(img: np.ndarray, target_h: int, target_w: int,
                   boxes_xywh_norm: np.ndarray, pad: int = 114):
    """等比缩放 + 补边到 target_h×target_w（可非正方形），标签重归一化到目标画布。

    与 letterbox 同逻辑，只是目标尺寸可为矩形，供 mosaic 各象限使用。
    """
    h0, w0 = img.shape[:2]
    r = min(target_h / h0, target_w / w0)
    nh, nw = round(h0 * r), round(w0 * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (target_h - nh) // 2
    left = (target_w - nw) // 2
    out = np.full((target_h, target_w, img.shape[2]), pad, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized

    if len(boxes_xywh_norm):
        b = boxes_xywh_norm.copy()
        b[:, 0] = (b[:, 0] * w0 * r + left) / target_w
        b[:, 1] = (b[:, 1] * h0 * r + top) / target_h
        b[:, 2] = b[:, 2] * w0 * r / target_w
        b[:, 3] = b[:, 3] * h0 * r / target_h
        boxes_out = b
    else:
        boxes_out = boxes_xywh_norm
    return out, boxes_out


def mosaic4(imgs: list, boxes_list: list, cls_list: list, imgsz: int, pad: int = 114):
    """4 图拼贴（Mosaic）：随机中心点把 4 张 5 通道图拼成 imgsz×imgsz。

    Args:
        imgs: list[(H,W,5) uint8]，4 张图
        boxes_list: list[(N,4) 归一化 xywh]，相对各自原图
        cls_list: list[(N,1)]
    Returns:
        canvas: (imgsz, imgsz, 5) uint8
        cls_out: (M,1)
        boxes_out: (M,4) 相对画布的归一化 xywh
    """
    xc = int(np.random.uniform(imgsz * 0.3, imgsz * 0.7))
    yc = int(np.random.uniform(imgsz * 0.3, imgsz * 0.7))
    canvas = np.full((imgsz, imgsz, imgs[0].shape[2]), pad, dtype=np.uint8)

    # 四个象限 (起始y, 起始x, 高, 宽)：左上 / 右上 / 左下 / 右下
    quads = [
        (0, 0, yc, xc),
        (0, xc, yc, imgsz - xc),
        (yc, 0, imgsz - yc, xc),
        (yc, xc, imgsz - yc, imgsz - xc),
    ]

    all_cls, all_boxes = [], []
    for k, (img, boxes, cls) in enumerate(zip(imgs, boxes_list, cls_list)):
        sy, sx, qh, qw = quads[k]
        qh, qw = max(1, qh), max(1, qw)
        patch, boxes_q = _resize_pad_to(img, qh, qw, boxes, pad)
        canvas[sy:sy + qh, sx:sx + qw] = patch
        if len(boxes_q):
            b = boxes_q.copy()
            b[:, 0] = (b[:, 0] * qw + sx) / imgsz
            b[:, 1] = (b[:, 1] * qh + sy) / imgsz
            b[:, 2] = b[:, 2] * qw / imgsz
            b[:, 3] = b[:, 3] * qh / imgsz
            all_boxes.append(b)
        all_cls.append(cls)

    cls_out = np.concatenate(all_cls, 0) if all_cls else np.zeros((0, 1), dtype=np.float32)
    boxes_out = np.concatenate(all_boxes, 0) if all_boxes else np.zeros((0, 4), dtype=np.float32)
    return canvas, cls_out, boxes_out


class MultimodalDataset(Dataset):
    """读取 manifest 中的样本，堆叠 5 通道，做增强/letterbox。"""

    def __init__(self, entries: list[dict], imgsz: int = 640, augment: bool = False,
                 mosaic_prob: float = 0.0, copy_paste_prob: float = 0.0):
        self.entries = entries
        self.imgsz = imgsz
        self.augment = augment
        self.mosaic_prob = mosaic_prob
        self.copy_paste_prob = copy_paste_prob

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx: int):
        e = self.entries[idx]

        # 5 通道: RGB(3) + 红外(1) + 深度(1)
        img = common.load_5ch(e)  # (H, W, 5)

        # 标签
        lab = load_label_txt(Path(e["label"]))
        cls = lab[:, 0:1]
        boxes_orig = lab[:, 1:5].copy()  # 归一化到原图

        if self.augment:
            if np.random.rand() < self.mosaic_prob:
                img, cls, boxes_orig = self._apply_mosaic(img, cls, boxes_orig)
            else:
                # 随机水平翻转（图像 + 标签一起）
                if np.random.rand() < 0.5:
                    img = img[:, ::-1].copy()
                    boxes_orig[:, 0] = 1.0 - boxes_orig[:, 0]
                # 颜色抖动只对 RGB
                img[:, :, :3] = color_jitter(img[:, :, :3])
                # Copy-Paste：从随机样本粘贴目标矩形到 RGB（只增强可见光）
                if np.random.rand() < self.copy_paste_prob:
                    img, cls, boxes_orig = self._apply_copy_paste(img, cls, boxes_orig)

        # letterbox + 标签重归一化
        img, boxes_lb, meta = letterbox(img, self.imgsz, boxes_orig)

        # 转 tensor
        img_t = torch.from_numpy(np.ascontiguousarray(img)).float().permute(2, 0, 1) / 255.0  # [5,H,W]
        cls_t = torch.from_numpy(cls.reshape(-1)).float()
        boxes_lb_t = torch.from_numpy(boxes_lb).float()
        boxes_orig_t = torch.from_numpy(boxes_orig).float()

        return {
            "img": img_t,
            "cls": cls_t,
            "bboxes": boxes_lb_t,     # 相对 letterbox 后图像（喂给 loss）
            "orig_boxes": boxes_orig_t,  # 相对原图（用于 mAP 评估）
            "h0": meta[3],
            "w0": meta[4],
            "r": meta[0],
            "pad_top": meta[1],
            "pad_left": meta[2],
        }

    def _apply_mosaic(self, img: np.ndarray, cls: np.ndarray, boxes: np.ndarray):
        """Mosaic：当前样本 + 随机 3 张图拼贴。boxes 相对原图归一化。"""
        imgs, boxes_list, cls_list = [img], [boxes], [cls]
        n = len(self.entries)
        for _ in range(3):
            e2 = self.entries[np.random.randint(0, n)]
            img2 = common.load_5ch(e2)
            lab2 = load_label_txt(Path(e2["label"]))
            b2 = lab2[:, 1:5].copy() if len(lab2) else np.zeros((0, 4), dtype=np.float32)
            c2 = lab2[:, 0:1].copy() if len(lab2) else np.zeros((0, 1), dtype=np.float32)
            if np.random.rand() < 0.5:
                img2 = img2[:, ::-1].copy()
                if len(b2):
                    b2[:, 0] = 1.0 - b2[:, 0]
            imgs.append(img2)
            boxes_list.append(b2)
            cls_list.append(c2)
        return mosaic4(imgs, boxes_list, cls_list, self.imgsz)

    def _apply_copy_paste(self, img: np.ndarray, cls: np.ndarray, boxes: np.ndarray):
        """Copy-Paste：从随机样本复制 1~3 个目标矩形粘贴到当前图 RGB，并追加标签。"""
        n = len(self.entries)
        e2 = self.entries[np.random.randint(0, n)]
        src_img = common.load_5ch(e2)
        src_lab = load_label_txt(Path(e2["label"]))
        if len(src_lab) == 0:
            return img, cls, boxes

        h0, w0 = img.shape[:2]
        sh, sw = src_img.shape[:2]
        new_cls, new_boxes = [cls], [boxes]
        for _ in range(np.random.randint(1, 4)):
            j = np.random.randint(0, len(src_lab))
            c, scx, scy, sbw, sbh = src_lab[j]
            # 跳过过大目标：粘贴后几乎盖满整图，且容易越界
            if sbw > 0.8 or sbh > 0.8:
                continue
            sx1, sx2 = int((scx - sbw / 2) * sw), int((scx + sbw / 2) * sw)
            sy1, sy2 = int((scy - sbh / 2) * sh), int((scy + sbh / 2) * sh)
            sx1, sx2 = max(0, sx1), min(sw, sx2)
            sy1, sy2 = max(0, sy1), min(sh, sy2)
            if sx2 - sx1 < 2 or sy2 - sy1 < 2:
                continue
            patch = src_img[sy1:sy2, sx1:sx2, :3]  # 只复制可见光 RGB

            bx, by = sbw, sbh
            # 粘贴位置 clamp 在图像内，保证 tx2<=w0、ty2<=h0，避免切片越界
            px = float(np.random.uniform(0, max(0.0, 1.0 - bx)))
            py = float(np.random.uniform(0, max(0.0, 1.0 - by)))
            tx1, ty1 = int(px * w0), int(py * h0)
            tx2, ty2 = int((px + bx) * w0), int((py + by) * h0)
            tx2, ty2 = min(w0, tx2), min(h0, ty2)
            if tx2 - tx1 < 2 or ty2 - ty1 < 2:
                continue
            patch_r = cv2.resize(patch, (tx2 - tx1, ty2 - ty1), interpolation=cv2.INTER_LINEAR)
            img[ty1:ty2, tx1:tx2, :3] = patch_r

            new_boxes.append(np.array([[px + bx / 2, py + by / 2, bx, by]], dtype=np.float32))
            new_cls.append(np.array([[c]], dtype=np.float32))

        return img, np.concatenate(new_cls, 0), np.concatenate(new_boxes, 0)


def train_collate(batch: list[dict]) -> dict:
    """把一批样本拼成 loss 需要的 batch dict。"""
    images = torch.stack([b["img"] for b in batch], 0)
    cls_list, box_list, idx_list = [], [], []
    for i, b in enumerate(batch):
        n = b["cls"].shape[0]
        cls_list.append(b["cls"])
        box_list.append(b["bboxes"])
        idx_list.append(torch.full((n,), i, dtype=torch.float32))
    cls = torch.cat(cls_list, 0) if cls_list else torch.zeros(0)
    bboxes = torch.cat(box_list, 0) if box_list else torch.zeros(0, 4)
    batch_idx = torch.cat(idx_list, 0) if idx_list else torch.zeros(0)
    return {"img": images, "cls": cls, "bboxes": bboxes, "batch_idx": batch_idx}


def build_datasets(processed_dir: str, imgsz: int = 640,
                   mosaic_prob: float = 0.0, copy_paste_prob: float = 0.0) -> tuple[MultimodalDataset, MultimodalDataset]:
    """从 manifest 构建训练/验证数据集。"""
    manifest = common.load_manifest(processed_dir)
    train_ds = MultimodalDataset(manifest["train"], imgsz=imgsz, augment=True,
                                 mosaic_prob=mosaic_prob, copy_paste_prob=copy_paste_prob)
    val_ds = MultimodalDataset(manifest["val"], imgsz=imgsz, augment=False)
    return train_ds, val_ds

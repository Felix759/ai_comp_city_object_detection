"""推理与评估：前向 + NMS + 坐标回映射 + COCO mAP@0.5:0.95。"""
from __future__ import annotations

import numpy as np
import torch
import torchvision  # noqa: F401  必须导入：让 non_max_suppression 走 torchvision 快速 NMS（否则回退到 3.5s/图 的慢速内核）
from tqdm import tqdm

from ultralytics.utils.nms import non_max_suppression

import common
from dataset import letterbox


def run_detection(model, img_5ch: np.ndarray, imgsz: int, conf_thr: float, iou_thr: float, device: str = "cuda"):
    """对单张 (H, W, 5) uint8 图像做检测，返回原图坐标下的 [N, 6] = x1,y1,x2,y2,conf,cls。"""
    lb, _, meta = letterbox(img_5ch, imgsz, np.zeros((0, 4), dtype=np.float32))
    r, top, left, h0, w0 = meta

    x = torch.from_numpy(np.ascontiguousarray(lb)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    x = x.to(device)
    with torch.no_grad():
        y, _ = model(x)

    dets = non_max_suppression(y, conf_thr, iou_thr, nc=model.model[-1].nc)[0]
    if dets is None or dets.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)
    dets = dets.cpu().numpy()

    dets[:, 0] = (dets[:, 0] - left) / r
    dets[:, 1] = (dets[:, 1] - top) / r
    dets[:, 2] = (dets[:, 2] - left) / r
    dets[:, 3] = (dets[:, 3] - top) / r
    dets[:, 0] = np.clip(dets[:, 0], 0, w0)
    dets[:, 1] = np.clip(dets[:, 1], 0, h0)
    dets[:, 2] = np.clip(dets[:, 2], 0, w0)
    dets[:, 3] = np.clip(dets[:, 3], 0, h0)
    return dets


def _run_from_sample(model, sample: dict, conf_thr: float, iou_thr: float, device: str):
    """对数据集返回的已 letterbox 样本做检测，返回原图坐标 [N, 6]。"""
    x = sample["img"].unsqueeze(0).to(device)
    with torch.no_grad():
        y, _ = model(x)
    dets = non_max_suppression(y, conf_thr, iou_thr, nc=model.model[-1].nc)[0]
    if dets is None or dets.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)
    dets = dets.cpu().numpy()
    r, top, left = sample["r"], sample["pad_top"], sample["pad_left"]
    h0, w0 = sample["h0"], sample["w0"]
    dets[:, 0] = (dets[:, 0] - left) / r
    dets[:, 1] = (dets[:, 1] - top) / r
    dets[:, 2] = (dets[:, 2] - left) / r
    dets[:, 3] = (dets[:, 3] - top) / r
    dets[:, 0] = np.clip(dets[:, 0], 0, w0)
    dets[:, 1] = np.clip(dets[:, 1], 0, h0)
    dets[:, 2] = np.clip(dets[:, 2], 0, w0)
    dets[:, 3] = np.clip(dets[:, 3], 0, h0)
    return dets


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: [N,4] xyxy, b: [M,4] xyxy -> [N, M] IoU。"""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def _match(dets: np.ndarray, gts: np.ndarray, iou_thr: float) -> np.ndarray:
    """贪心匹配，返回 dets 每行是否为 TP。dets: [N,5](含 score)，gts: [M,4]。"""
    N, M = len(dets), len(gts)
    tp = np.zeros(N, dtype=bool)
    if N == 0 or M == 0:
        return tp
    matched = np.zeros(M, dtype=bool)
    order = np.argsort(-dets[:, 4])
    for i in order:
        ious = box_iou_xyxy(dets[i:i + 1, :4], gts)[0]
        ious[matched] = 0.0
        j = int(ious.argmax())
        if ious[j] >= iou_thr:
            tp[i] = True
            matched[j] = True
    return tp


def _ap(scores: np.ndarray, tp: np.ndarray, npos: int) -> float:
    """101 点插值 AP。scores 与 tp 一一对应。"""
    if npos == 0:
        return np.nan
    order = np.argsort(-scores)
    tp = tp[order]
    fp = 1 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / npos
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        cand = precisions[recalls >= t]
        ap += float(cand.max()) if len(cand) else 0.0
    return ap / 101.0


def eval_map(model, val_ds, conf_thr: float = 0.001, iou_thr: float = 0.7, device: str = "cuda"):
    """在验证集上计算 mAP@0.5:0.95 及每类 AP。"""
    nc = model.model[-1].nc
    model.eval()

    dets_per_cls = {c: [] for c in range(nc)}
    gts_per_cls = {c: [] for c in range(nc)}

    for idx in tqdm(range(len(val_ds)), desc="评估", ncols=100):
        sample = val_ds[idx]
        dets = _run_from_sample(model, sample, conf_thr, iou_thr, device)  # [N,6]

        cls = sample["cls"].numpy()
        orig = sample["orig_boxes"].numpy()  # [M,4] xywh 归一化
        h0, w0 = sample["h0"], sample["w0"]
        if len(orig):
            g_xywh = orig * np.array([w0, h0, w0, h0], dtype=np.float32)
            g_xyxy = np.stack([
                g_xywh[:, 0] - g_xywh[:, 2] / 2,
                g_xywh[:, 1] - g_xywh[:, 3] / 2,
                g_xywh[:, 0] + g_xywh[:, 2] / 2,
                g_xywh[:, 1] + g_xywh[:, 3] / 2,
            ], axis=1)
        else:
            g_xyxy = np.zeros((0, 4), dtype=np.float32)

        for c in range(nc):
            dets_per_cls[c].append(dets[dets[:, 5] == c][:, :5])
            gts_per_cls[c].append(g_xyxy[cls == c])

    ap_per_cls = []
    for c in range(nc):
        aps = []
        for iou_t in np.arange(0.5, 1.0, 0.05):
            scores, tps, npos = [], [], 0
            for d, g in zip(dets_per_cls[c], gts_per_cls[c]):
                npos += len(g)
                tp = _match(d, g, iou_t)
                scores.append(d[:, 4])
                tps.append(tp)
            if npos == 0:
                aps.append(np.nan)
                continue
            aps.append(_ap(np.concatenate(scores), np.concatenate(tps), npos))
        aps = np.asarray(aps)
        ap_per_cls.append(float(np.nanmean(aps)) if not np.all(np.isnan(aps)) else np.nan)

    mean_ap = float(np.nanmean(ap_per_cls))
    return mean_ap, ap_per_cls

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train Fixed-Channel YOLOv3-tiny -> Pure-Integer CIN SNN on VOC-3 (car/person/bicycle).

Paper-faithful pipeline (TCE 2025 "An FPGA Accelerator Design of Spiking Neural
Network for Energy-Efficient Object Detection", Sec. III):

  Stage 1a  Wide YOLOv3-tiny (16/32/64/128/256/512/1024 + MDBL-aligned topology)
            initialized from Darknet COCO pretrained weights; trained with
            (i)  L1 sparsity regularization on BatchNorm gamma (network slimming)
            (ii) LeakyReLU negative-slope annealed 0.1 -> 0 (ends as pure ReLU)
  Stage 1b  Structured channel pruning to the EXACT FPGA-frozen per-layer counts
            C_fixed (top-|gamma| per layer, exact Concat([route_up, conv5]) remap)
  Stage 1c  Fine-tune the weight-inherited Fixed-Channel ReLU ANN (target mAP50 > 50%)
  Stage 2   Lossless Conv+BN folding -> Scale-Aware Pseudo-Quantization QAT (8-bit STE)
            -> bake the fake-quantized weights into the model
  Stage 3   Data-based layer-wise activation calibration (P99.9 of post-ReLU outputs)
            -> threshold & bias normalization (paper Eq.7/10-12):
                 V_th^(l)  = lambda_l / lambda_{l-1}          (lambda_0 = 1.0, [0,255] pixels)
                 B_snn^(l) = B_folded^(l) / lambda_{l-1}
               -> integer export  W_int = round(W*S_l), B_int = round(B_snn*S_l),
                  V_th_int = round(V_th*S_l), S_l = 127/max|W_l|
  Stage 4   Static-val evaluation: reset() + same image repeated T steps (CIN soft
            reset accumulates), detection heads averaged over T steps and
            dequantized as   float = (1/T) * sum_t o_t * (lambda_prev / S_head)
            (verified against the float ANN head outputs via MSE);
            video CIN mode (T=1, no cross-frame reset) kept for the 5-frame golden demo
  Stage 5   FPGA ROM export (bit-exact .mem + golden vectors) + RTL VTH sync.

HARDWARE LOCKS (never touched by this script):
  - Per-layer fixed output channels: conv1=8, conv2=16, conv3=24, conv4=48,
    conv5=116, conv6=112, conv7=364, conv8=128, h1_conv=32, route_conv=44,
    h2_conv=64, heads=24 (all 4-aligned; Concat input 44+116=160)
  - MDBL operator order (pool positions, stride-1 pool after conv6, route tap
    before pool5, upsample+concat), 8-bit weights, 32-bit bias/threshold,
    CIN subtractive soft reset, Frame-0 T=8 warmup then T=1 continuous.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict IEEE-754 FP32 conv/matmul (no TF32) so CPU/GPU training + bit-exact checks hold
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.pruning_and_fusion import (
    apply_bn_l1_regularization,
    fuse_yolov3_tiny_bn,
    prune_to_fixed_channels,
)
from core.quantization_and_cin import (
    IntegerYOLOv3TinySNN,
    QuantizedLayerParams,
    apply_qat_step_forward,
    calibrate_and_quantize_snn,
    pseudo_quantize_weight_bias,
)
from export.fpga_exporter import export_fpga_artifacts, verify_fpga_exports
from models.yolov3_tiny_snn import ConvBNReLU, PRUNABLE_LAYER_NAMES, YOLOv3TinyANN

TARGET_CLASSES: Tuple[str, ...] = ("car", "person", "bicycle")
CLS_TO_ID: Dict[str, int] = {c: i for i, c in enumerate(TARGET_CLASSES)}
# COCO-80 class indices for slicing the Darknet 255-channel pretrained heads
COCO_ID_OF: Dict[str, int] = {"car": 2, "person": 0, "bicycle": 1}

# ---------------------------------------------------------------------------
# HARDWARE LOCK: per-layer output channels frozen by the routed ZU15EG RTL.
# ---------------------------------------------------------------------------
FIXED_HW_CHANNELS: Dict[str, int] = {
    "conv1": 8,
    "conv2": 16,
    "conv3": 24,
    "conv4": 48,
    "conv5": 116,
    "conv6": 112,
    "conv7": 364,
    "conv8": 128,
    "h1_conv": 32,
    "route_conv": 44,
    "h2_conv": 64,
}

WIDE_CHANNEL_CFG: Dict[str, int] = {
    "conv1": 16, "conv2": 32, "conv3": 64, "conv4": 128,
    "conv5": 256, "conv6": 512, "conv7": 1024, "conv8": 256,
    "h1_conv": 512, "route_conv": 128, "h2_conv": 256,
}

# Minimum on-screen (256x256) box size kept in the dataset: below this a box is
# smaller than half a 16x16-grid cell and only injects decode noise.
MIN_BOX_PX: float = 8.0

CKPT_DIR = ROOT / "checkpoints"


def set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 1. VOC-3 Dataset (256x256 uint8 cache) + IoU-kmeans anchor clustering
# ============================================================================


def _parse_one_voc_entry(args: Tuple[Path, Path, str, int]) -> Optional[Tuple[str, np.ndarray, np.ndarray]]:
    ann_dir, jpg_dir, img_id, _ = args
    xml_path = ann_dir / f"{img_id}.xml"
    jpg_path = jpg_dir / f"{img_id}.jpg"
    if not xml_path.is_file() or not jpg_path.is_file():
        return None
    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception:
        return None

    size_node = root.find("size")
    orig_w = float(size_node.findtext("width", "0")) if size_node is not None else 0.0
    orig_h = float(size_node.findtext("height", "0")) if size_node is not None else 0.0

    boxes: List[List[float]] = []
    for obj in root.findall("object"):
        if int(obj.findtext("difficult", "0")) == 1:
            continue
        cname = obj.findtext("name", "").strip()
        if cname not in CLS_TO_ID:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        if xmax > xmin + 2.0 and ymax > ymin + 2.0:
            boxes.append([float(CLS_TO_ID[cname]), xmin, ymin, xmax, ymax])

    return (img_id, np.array([orig_w, orig_h], dtype=np.float32), np.array(boxes, dtype=np.float32))


def _load_and_resize_rgb(args: Tuple[Path, int]) -> np.ndarray:
    jpg_path, img_size = args
    with Image.open(str(jpg_path)) as im:
        rgb = im.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.uint8)


def kmeans_anchors(
    wh_px: np.ndarray,
    n_clusters: int = 6,
    iters: int = 200,
    seed: int = 2026,
) -> Tuple[Tuple[Tuple[float, float], ...], Tuple[Tuple[float, float], ...]]:
    """IoU-distance k-means over GT box sizes (in 256x256 pixels).

    Returns (head1_anchors, head2_anchors): the 3 LARGEST clusters feed the 8x8
    stride-32 head, the 3 SMALLEST feed the 16x16 stride-16 head.
    """
    rng = np.random.RandomState(seed)
    wh = wh_px.astype(np.float64)
    if wh.shape[0] < n_clusters * 4:
        # Degenerate dataset: fall back to scaled YOLOv3-tiny priors (x 256/416)
        base = np.array([[10, 14], [23, 27], [37, 58], [81, 82], [135, 169], [344, 319]], dtype=np.float64)
        scaled = base * (256.0 / 416.0)
        small, large = scaled[:3], scaled[3:]
        return (
            tuple(map(tuple, map(lambda v: v.tolist(), large))),
            tuple(map(tuple, map(lambda v: v.tolist(), small))),
        )

    areas = wh[:, 0] * wh[:, 1]
    order = np.argsort(areas)
    idx = np.linspace(0, len(order) - 1, n_clusters).round().astype(int)
    centers = wh[order[idx]].copy()

    for _ in range(iters):
        min_w = np.minimum(wh[:, None, 0], centers[None, :, 0])
        min_h = np.minimum(wh[:, None, 1], centers[None, :, 1])
        inter = min_w * min_h
        gt_a = (wh[:, 0] * wh[:, 1])[:, None]
        an_a = (centers[:, 0] * centers[:, 1])[None, :]
        iou = inter / (gt_a + an_a - inter + 1e-9)
        assign = iou.argmax(axis=1)
        for c in range(n_clusters):
            m = assign == c
            if m.any():
                centers[c] = wh[m].mean(axis=0)
            else:
                centers[c] = wh[rng.choice(len(wh))]

    centers = centers[np.argsort(centers[:, 0] * centers[:, 1])]
    small = [tuple(round(float(v), 1) for v in c) for c in centers[:3]]
    large = [tuple(round(float(v), 1) for v in c) for c in centers[3:]]
    return (tuple(large), tuple(small))


def load_or_build_voc3_cache(
    voc_root: Path,
    cache_dir: Path,
    img_size: int = 256,
    neg_ratio: float = 0.08,
    seed: int = 2026,
) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"voc3_car_person_bicycle_{img_size}_v2.pt"  # v2: 8px filter + kmeans anchors
    if cache_file.is_file():
        print(f"[Data] Loading cached VOC-3 dataset from {cache_file}...", flush=True)
        return torch.load(str(cache_file), map_location="cpu", weights_only=False)

    voc2007 = voc_root / "VOC2007"
    if not voc2007.is_dir():
        raise FileNotFoundError(f"VOC2007 folder not found under {voc_root}")

    ann_dir = voc2007 / "Annotations"
    jpg_dir = voc2007 / "JPEGImages"
    sets_dir = voc2007 / "ImageSets" / "Main"

    rng = random.Random(seed)
    splits_data: Dict[str, Any] = {}
    train_wh_all: List[np.ndarray] = []

    for split in ("train", "val"):
        split_txt = sets_dir / f"{split}.txt"
        ids = [ln.strip() for ln in split_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"[Data] Scanning {len(ids)} XML annotations for '{split}'...", flush=True)

        tasks = [(ann_dir, jpg_dir, i, img_size) for i in ids]
        with ThreadPoolExecutor(max_workers=12) as ex:
            parsed = list(ex.map(_parse_one_voc_entry, tasks))

        pos_items, neg_items = [], []
        for item in parsed:
            if item is None:
                continue
            img_id, orig_wh, boxes_xyxy = item
            if boxes_xyxy.shape[0] > 0:
                pos_items.append((img_id, orig_wh, boxes_xyxy))
            else:
                neg_items.append((img_id, orig_wh, np.zeros((0, 5), dtype=np.float32)))

        rng.shuffle(neg_items)
        n_neg = int(len(pos_items) * neg_ratio) if split == "train" else min(100, len(neg_items))
        selected = pos_items + neg_items[:n_neg]
        if split == "train":
            rng.shuffle(selected)

        print(
            f"[Data] Decoding & resizing {len(selected)} '{split}' images "
            f"({len(pos_items)} positive + {n_neg} background) to {img_size}x{img_size}...",
            flush=True,
        )
        img_tasks = [(jpg_dir / f"{it[0]}.jpg", img_size) for it in selected]
        with ThreadPoolExecutor(max_workers=12) as ex:
            chw_list = list(ex.map(_load_and_resize_rgb, img_tasks))

        imgs_u8 = torch.from_numpy(np.stack(chw_list, axis=0))
        labels_norm: List[torch.Tensor] = []
        img_ids_kept: List[str] = []
        n_dropped_small = 0

        for img_id, orig_wh, boxes_xyxy in selected:
            img_ids_kept.append(img_id)
            ow, oh = float(orig_wh[0]), float(orig_wh[1])
            if ow <= 1.0 or oh <= 1.0:
                with Image.open(str(jpg_dir / f"{img_id}.jpg")) as im:
                    ow, oh = float(im.width), float(im.height)
            if boxes_xyxy.shape[0] == 0:
                labels_norm.append(torch.zeros((0, 5), dtype=torch.float32))
                continue
            cls_col = boxes_xyxy[:, 0]
            x1 = np.clip(boxes_xyxy[:, 1] / ow, 0.0, 1.0)
            y1 = np.clip(boxes_xyxy[:, 2] / oh, 0.0, 1.0)
            x2 = np.clip(boxes_xyxy[:, 3] / ow, 0.0, 1.0)
            y2 = np.clip(boxes_xyxy[:, 4] / oh, 0.0, 1.0)
            bw = np.clip(x2 - x1, 1e-3, 1.0)
            bh = np.clip(y2 - y1, 1e-3, 1.0)
            cx = np.clip(x1 + 0.5 * bw, 0.0, 1.0)
            cy = np.clip(y1 + 0.5 * bh, 0.0, 1.0)
            # Filter degenerate tiny boxes: at 256x256 with a 16x16 detection grid,
            # boxes < 8 px per side are sub-half-cell noise for both training and AP eval.
            keep = (bw * img_size >= MIN_BOX_PX) & (bh * img_size >= MIN_BOX_PX)
            n_dropped_small += int((~keep).sum())
            arr5 = np.stack([cls_col, cx, cy, bw, bh], axis=1)[keep].astype(np.float32)
            labels_norm.append(torch.from_numpy(arr5))
            if split == "train" and keep.any():
                train_wh_all.append(np.stack([bw[keep] * img_size, bh[keep] * img_size], axis=1))

        print(f"[Data] '{split}': dropped {n_dropped_small} boxes smaller than {MIN_BOX_PX:.0f}px", flush=True)
        splits_data[split] = {
            "images_u8": imgs_u8,
            "labels": labels_norm,
            "ids": img_ids_kept,
        }

    anchors = kmeans_anchors(np.concatenate(train_wh_all, axis=0), n_clusters=6, seed=seed)
    splits_data["anchors"] = anchors
    print(f"[Data] IoU-kmeans anchors @256px -> head1(8x8)={anchors[0]} head2(16x16)={anchors[1]}", flush=True)

    torch.save(splits_data, str(cache_file))
    print(f"[Data] Saved dataset cache -> {cache_file}", flush=True)
    return splits_data


# ============================================================================
# 2. GPU Augmentation & CIoU Detection Loss
# ============================================================================


def sample_augmented_batch(
    images_u8: torch.Tensor,
    labels_list: List[torch.Tensor],
    indices: List[int],
    device: torch.device,
    augment: bool = True,
    mosaic_prob: float = 0.45,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build GPU batch `[B, 3, 256, 256]` float32 integer-rounded in `[0, 255]` + targets `[M, 6]`."""
    n_total = images_u8.shape[0]
    bsz = len(indices)
    h = w = int(images_u8.shape[2])
    out_imgs = torch.empty((bsz, 3, h, w), device=device, dtype=torch.float32)
    target_rows: List[torch.Tensor] = []

    for b_i, ds_idx in enumerate(indices):
        if augment and random.random() < mosaic_prob:
            xc = random.randint(88, 168)
            yc = random.randint(88, 168)
            canvas = torch.full((3, h, w), 114.0, device=device, dtype=torch.float32)
            quad_ids = [ds_idx] + [random.randrange(n_total) for _ in range(3)]
            mos_lbls: List[torch.Tensor] = []
            placements = (
                (0, 0, xc, yc),
                (xc, 0, w, yc),
                (0, yc, xc, h),
                (xc, yc, w, h),
            )
            for q_id, (x1p, y1p, x2p, y2p) in zip(quad_ids, placements):
                pw_q, ph_q = x2p - x1p, y2p - y1p
                im_q = images_u8[q_id].to(device=device, dtype=torch.float32)
                lb_q = labels_list[q_id].clone()
                if random.random() < 0.5:
                    im_q = torch.flip(im_q, dims=[2])
                    if lb_q.numel() > 0:
                        lb_q[:, 1] = 1.0 - lb_q[:, 1]
                im_rs = F.interpolate(im_q.unsqueeze(0), size=(ph_q, pw_q), mode="bilinear", align_corners=False)[0]
                canvas[:, y1p:y2p, x1p:x2p] = im_rs
                if lb_q.numel() > 0:
                    bx1 = (lb_q[:, 1] - 0.5 * lb_q[:, 3]) * pw_q + x1p
                    by1 = (lb_q[:, 2] - 0.5 * lb_q[:, 4]) * ph_q + y1p
                    bx2 = (lb_q[:, 1] + 0.5 * lb_q[:, 3]) * pw_q + x1p
                    by2 = (lb_q[:, 2] + 0.5 * lb_q[:, 4]) * ph_q + y1p
                    bw_px = (bx2 - bx1).clamp(min=0.0)
                    bh_px = (by2 - by1).clamp(min=0.0)
                    keep = (bw_px >= MIN_BOX_PX) & (bh_px >= MIN_BOX_PX)
                    if keep.any():
                        sub = torch.stack(
                            [
                                lb_q[keep, 0],
                                (0.5 * (bx1[keep] + bx2[keep])) / w,
                                (0.5 * (by1[keep] + by2[keep])) / h,
                                bw_px[keep] / w,
                                bh_px[keep] / h,
                            ],
                            dim=1,
                        )
                        mos_lbls.append(sub)
            out_imgs[b_i] = canvas
            lbl = torch.cat(mos_lbls, dim=0) if mos_lbls else torch.zeros((0, 5), dtype=torch.float32)
        else:
            img_one = images_u8[ds_idx].to(device=device, dtype=torch.float32)
            lbl = labels_list[ds_idx].clone()
            if augment and random.random() < 0.5:
                img_one = torch.flip(img_one, dims=[2])
                if lbl.numel() > 0:
                    lbl[:, 1] = 1.0 - lbl[:, 1]
            if augment and random.random() < 0.55:
                sc = random.uniform(0.72, 1.18)
                nh, nw = max(32, int(round(h * sc))), max(32, int(round(w * sc)))
                resized = F.interpolate(img_one.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)[0]
                if sc <= 1.0:
                    canvas = torch.full((3, h, w), 114.0, device=device, dtype=torch.float32)
                    dy, dx = random.randint(0, h - nh), random.randint(0, w - nw)
                    canvas[:, dy : dy + nh, dx : dx + nw] = resized
                    img_one = canvas
                    if lbl.numel() > 0:
                        lbl[:, 1] = (lbl[:, 1] * nw + dx) / w
                        lbl[:, 2] = (lbl[:, 2] * nh + dy) / h
                        lbl[:, 3] *= nw / float(w)
                        lbl[:, 4] *= nh / float(h)
                else:
                    sy, sx = random.randint(0, nh - h), random.randint(0, nw - w)
                    img_one = resized[:, sy : sy + h, sx : sx + w]
                    if lbl.numel() > 0:
                        x1 = ((lbl[:, 1] - 0.5 * lbl[:, 3]) * nw - sx).clamp(0.0, float(w)) / w
                        y1 = ((lbl[:, 2] - 0.5 * lbl[:, 4]) * nh - sy).clamp(0.0, float(h)) / h
                        x2 = ((lbl[:, 1] + 0.5 * lbl[:, 3]) * nw - sx).clamp(0.0, float(w)) / w
                        y2 = ((lbl[:, 2] + 0.5 * lbl[:, 4]) * nh - sy).clamp(0.0, float(h)) / h
                        bw, bh = x2 - x1, y2 - y1
                        keep = (bw * w >= MIN_BOX_PX) & (bh * h >= MIN_BOX_PX)
                        lbl = torch.stack([lbl[:, 0], 0.5 * (x1 + x2), 0.5 * (y1 + y2), bw, bh], dim=1)[keep]
            out_imgs[b_i] = img_one

        if lbl.numel() > 0:
            b_col = torch.full((lbl.shape[0], 1), float(b_i), dtype=torch.float32)
            target_rows.append(torch.cat([b_col, lbl], dim=1))

    if augment:
        alpha = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.82, 1.18)
        beta = torch.empty((bsz, 1, 1, 1), device=device).uniform_(-16.0, 16.0)
        out_imgs = (out_imgs * alpha + beta).clamp_(0.0, 255.0)

    out_imgs = torch.round(out_imgs).clamp_(0.0, 255.0)
    targets = (
        torch.cat(target_rows, dim=0).to(device)
        if target_rows
        else torch.zeros((0, 6), device=device, dtype=torch.float32)
    )
    return out_imgs, targets


def bbox_ciou_xywh(pred_xywh: torch.Tensor, gt_xywh: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    px1, py1 = pred_xywh[:, 0] - 0.5 * pred_xywh[:, 2], pred_xywh[:, 1] - 0.5 * pred_xywh[:, 3]
    px2, py2 = pred_xywh[:, 0] + 0.5 * pred_xywh[:, 2], pred_xywh[:, 1] + 0.5 * pred_xywh[:, 3]
    gx1, gy1 = gt_xywh[:, 0] - 0.5 * gt_xywh[:, 2], gt_xywh[:, 1] - 0.5 * gt_xywh[:, 3]
    gx2, gy2 = gt_xywh[:, 0] + 0.5 * gt_xywh[:, 2], gt_xywh[:, 1] + 0.5 * gt_xywh[:, 3]

    inter_w = (torch.min(px2, gx2) - torch.max(px1, gx1)).clamp(min=0.0)
    inter_h = (torch.min(py2, gy2) - torch.max(py1, gy1)).clamp(min=0.0)
    inter = inter_w * inter_h

    area_p = pred_xywh[:, 2].clamp(min=1e-4) * pred_xywh[:, 3].clamp(min=1e-4)
    area_g = gt_xywh[:, 2].clamp(min=1e-4) * gt_xywh[:, 3].clamp(min=1e-4)
    union = area_p + area_g - inter + 1e-6
    iou = inter / union

    cw = (torch.max(px2, gx2) - torch.min(px1, gx1)).clamp(min=1e-4)
    ch = (torch.max(py2, gy2) - torch.min(py1, gy1)).clamp(min=1e-4)
    c2 = cw * cw + ch * ch + 1e-6
    rho2 = (pred_xywh[:, 0] - gt_xywh[:, 0]) ** 2 + (pred_xywh[:, 1] - gt_xywh[:, 1]) ** 2

    v = (4.0 / (math.pi ** 2)) * torch.pow(
        torch.atan(gt_xywh[:, 2] / gt_xywh[:, 3].clamp(min=1e-4))
        - torch.atan(pred_xywh[:, 2] / pred_xywh[:, 3].clamp(min=1e-4)),
        2,
    )
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + 1e-6)
    ciou = iou - (rho2 / c2 + alpha * v)
    return ciou, iou


class BalancedCIoUYOLOLoss(nn.Module):
    """Calibrated CIoU + IoU-aware objectness loss (anchors are data-clustered)."""

    def __init__(
        self,
        nc: int = 3,
        img_size: int = 256,
        anchors: Tuple[Tuple[Tuple[float, float], ...], ...] = None,
        w_box: float = 0.25,
        w_cls: float = 0.20,
        head_obj_weights: Tuple[float, float] = (2.5, 10.0),
        anchor_t: float = 4.0,
    ) -> None:
        super().__init__()
        self.nc = nc
        self.img_size = img_size
        self.anchors = anchors
        self.w_box = w_box
        self.w_cls = w_cls
        self.head_obj_weights = head_obj_weights
        self.anchor_t = anchor_t
        self.bce = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(self, preds: Tuple[torch.Tensor, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        device = preds[0].device
        bsz = preds[0].shape[0]
        total_loss = torch.zeros((), device=device)

        all_anc = torch.tensor([a for ha in self.anchors for a in ha], dtype=torch.float32, device=device)
        if targets.numel() > 0:
            gt_wh = (targets[:, 4:6] * self.img_size).clamp(min=2.0)
            ratio = gt_wh[:, None, :] / all_anc[None, :, :]
            anc_match = torch.max(ratio, 1.0 / ratio).max(dim=2)[0] < self.anchor_t
            iw = torch.min(gt_wh[:, None, 0], all_anc[None, :, 0])
            ih = torch.min(gt_wh[:, None, 1], all_anc[None, :, 1])
            inter = iw * ih
            a_ious = inter / (gt_wh[:, 0] * gt_wh[:, 1])[:, None].add(
                (all_anc[:, 0] * all_anc[:, 1])[None, :] - inter + 1e-6
            )
            best_anc = a_ious.argmax(dim=1)
            anc_match[torch.arange(targets.shape[0], device=device), best_anc] = True
        else:
            anc_match = torch.zeros((0, 6), dtype=torch.bool, device=device)

        for h_idx, pred in enumerate(preds):
            n_anc = len(self.anchors[h_idx])
            g = pred.shape[2]
            stride = self.img_size / float(g)
            h_anc = torch.tensor(self.anchors[h_idx], dtype=torch.float32, device=device)

            p = pred.view(bsz, n_anc, 5 + self.nc, g, g).permute(0, 1, 3, 4, 2).contiguous()
            gy, gx = torch.meshgrid(
                torch.arange(g, device=device, dtype=torch.float32),
                torch.arange(g, device=device, dtype=torch.float32),
                indexing="ij",
            )
            pred_cx = (torch.sigmoid(p[..., 0]) + gx[None, None]) * stride
            pred_cy = (torch.sigmoid(p[..., 1]) + gy[None, None]) * stride
            pred_pw = torch.exp(p[..., 2].clamp(-5.0, 5.0)) * h_anc[None, :, 0, None, None]
            pred_ph = torch.exp(p[..., 3].clamp(-5.0, 5.0)) * h_anc[None, :, 1, None, None]
            pred_obj = p[..., 4]
            pred_cls = p[..., 5:]

            obj_tgt = torch.zeros_like(pred_obj)
            a_start, a_end = h_idx * n_anc, (h_idx + 1) * n_anc
            sub_match = anc_match[:, a_start:a_end]
            t_idx, a_local = torch.where(sub_match)

            head_loss = torch.zeros((), device=device)
            if t_idx.numel() > 0:
                mt = targets[t_idx]
                bi = mt[:, 0].long().clamp(0, bsz - 1)
                ci = mt[:, 1].long().clamp(0, self.nc - 1)
                gi = (mt[:, 2] * g).long().clamp(0, g - 1)
                gj = (mt[:, 3] * g).long().clamp(0, g - 1)

                gt_px = torch.stack(
                    [mt[:, 2] * self.img_size, mt[:, 3] * self.img_size, mt[:, 4] * self.img_size, mt[:, 5] * self.img_size],
                    dim=1,
                )
                pr_px = torch.stack(
                    [pred_cx[bi, a_local, gj, gi], pred_cy[bi, a_local, gj, gi], pred_pw[bi, a_local, gj, gi], pred_ph[bi, a_local, gj, gi]],
                    dim=1,
                )
                ciou, iou_det = bbox_ciou_xywh(pr_px, gt_px)
                loss_box = (1.0 - ciou).mean()

                iou_scores = iou_det.detach().clamp(0.05, 1.0).to(obj_tgt.dtype)
                obj_tgt[bi, a_local, gj, gi] = iou_scores

                cls_tgt = torch.zeros((t_idx.numel(), self.nc), dtype=pred_cls.dtype, device=device)
                cls_tgt[torch.arange(t_idx.numel(), device=device), ci] = 1.0
                loss_cls = self.bce(pred_cls[bi, a_local, gj, gi], cls_tgt)

                head_loss = head_loss + self.w_box * loss_box + self.w_cls * loss_cls

            loss_obj = self.bce(pred_obj, obj_tgt)
            head_loss = head_loss + self.head_obj_weights[h_idx] * loss_obj
            total_loss = total_loss + head_loss

        return total_loss


# ============================================================================
# 3. Darknet COCO Pretrained Weight Loader (wide-model Stage 1a initialization)
# ============================================================================


def load_darknet_yolov3_tiny_pretrained(
    model: YOLOv3TinyANN,
    weights_path: Path,
    verbose: bool = True,
) -> Dict[str, int]:
    """
    Load Darknet `yolov3-tiny.weights` (COCO-80, 416x416, [0,1] input) into the wide
    YOLOv3TinyANN (VOC-3 heads, [0,255] input).

    Mapping notes:
    - Darknet layer order matches ours exactly: conv1..conv8, h1_conv, h1_out,
      route_conv, h2_conv, h2_out (MDBL-aligned topology, identical pooling).
    - Darknet normalizes inputs to [0,1]; our FPGA feeds [0,255]. conv1 weights
      (and only conv1) are divided by 255 so activations match; BN stats transfer
      unchanged because conv1 output units are identical.
    - 255-channel heads are sliced to 24 = 3 anchors x (5 + 3): per anchor the
      5 box/obj channels are kept and our 3 classes map to COCO ids
      car=2, person=0, bicycle=1.
    """
    DARKNET_ORDER = (
        "conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7", "conv8",
        "h1_conv", "h1_out", "route_conv", "h2_conv", "h2_out",
    )

    with open(str(weights_path), "rb") as f:
        major, minor, revision = np.fromfile(f, dtype=np.int32, count=3)
        if major * 10 + minor >= 2:
            np.fromfile(f, dtype=np.int64, count=1)  # `seen` counter
        else:
            np.fromfile(f, dtype=np.int32, count=1)
        blob = np.fromfile(f, dtype=np.float32)

    ptr = 0

    def take(n: int) -> torch.Tensor:
        nonlocal ptr
        assert ptr + n <= blob.size, f"Darknet weights truncated at {ptr}+{n} / {blob.size}"
        arr = torch.from_numpy(blob[ptr : ptr + n].copy())
        ptr += n
        return arr

    # Channel selection for the 255 -> 24 head slicing
    sel_idx = []
    for a in range(3):
        sel_idx.extend([a * 85 + j for j in range(5)])
        sel_idx.extend([a * 85 + 5 + COCO_ID_OF[c] for c in TARGET_CLASSES])
    sel_idx = torch.tensor(sel_idx, dtype=torch.long)

    loaded = {}
    for name in DARKNET_ORDER:
        if name in ("h1_out", "h2_out"):
            conv: nn.Conv2d = getattr(model, name)
            dn_out = 255
            k = conv.kernel_size[0]
            bias = take(dn_out)
            wts = take(dn_out * conv.in_channels * k * k).view(dn_out, conv.in_channels, k, k)
            with torch.no_grad():
                conv.weight.copy_(wts.index_select(0, sel_idx))
                conv.bias.copy_(bias.index_select(0, sel_idx))
            loaded[name] = 24
        else:
            blk: ConvBNReLU = getattr(model, name)
            oc = blk.conv.out_channels
            ic = blk.conv.in_channels
            k = blk.conv.kernel_size[0]
            beta = take(oc)     # Darknet BN order: beta, gamma, mean, var, weights
            gamma = take(oc)
            mean = take(oc)
            var = take(oc)
            wts = take(oc * ic * k * k).view(oc, ic, k, k)
            scale = 255.0 if name == "conv1" else 1.0
            with torch.no_grad():
                blk.conv.weight.copy_(wts / scale)
                blk.bn.weight.copy_(gamma)
                blk.bn.bias.copy_(beta)
                blk.bn.running_mean.copy_(mean)
                blk.bn.running_var.copy_(var)
            loaded[name] = oc

    if ptr != blob.size:
        raise RuntimeError(f"Darknet weights not fully consumed: {ptr}/{blob.size} floats")
    if verbose:
        print(
            f"[Darknet] Loaded yolov3-tiny COCO pretrained weights ({blob.size} floats, "
            f"v{major}.{minor}) into wide model; heads sliced 255->24 (car/person/bicycle).",
            flush=True,
        )
    return loaded


def init_head_biases(model: YOLOv3TinyANN) -> None:
    """Cold-start head bias prior (only used when no pretrained weights available)."""
    with torch.no_grad():
        for head_conv in (model.h1_out, model.h2_out):
            b_view = head_conv.bias.view(3, 8)
            b_view[:, 4] = -4.2
            b_view[:, 5:] = -1.5


# ============================================================================
# 4. Scale-Aware QAT baking (Stage 2) + Clipped-ReLU QAT (Spiking-YOLO style)
# ============================================================================


@torch.no_grad()
def bake_fake_quantized_weights(fused_model: YOLOv3TinyANN, num_bits: int = 8) -> Dict[str, float]:
    """
    Bake round-trip fake-quantized weights into a BN-fused model so that its plain
    float forward IS the deployed integer network (W' = round(W*S)/S with
    S = 127/max|W|). The mapping is idempotent w.r.t. re-quantization at export:
    max|W'| == max|W| (the max element maps to qmax), hence identical S and
    identical integer tensors.
    """
    scales: Dict[str, float] = {}
    layer_names = ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7", "conv8",
                   "h1_conv", "h1_out", "route_conv", "h2_conv", "h2_out")
    for n in layer_names:
        conv = getattr(fused_model, n) if n in ("h1_out", "h2_out") else getattr(fused_model, n).conv
        w_q, b_q, s = pseudo_quantize_weight_bias(conv.weight, conv.bias, num_bits=num_bits)
        conv.weight.copy_(w_q)
        conv.bias.copy_(b_q)
        scales[n] = s
    return scales


class ClippedReLU(nn.Module):
    """
    ReLU hard-clamped at the layer's SNN threshold lambda (STE backward).
    Training with this activation makes the network adapt to the saturating
    firing-rate ceiling it will face after ANN->SNN conversion at low T, and
    (critically) lets gradient pressure DENSIFY naturally sparse deep layers.
    """

    def __init__(self, lam: float) -> None:
        super().__init__()
        self.lam = float(lam)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.minimum(F.relu(x), torch.as_tensor(self.lam, device=x.device, dtype=x.dtype))


@torch.no_grad()
def compute_clip_lambdas(
    model: YOLOv3TinyANN,
    calib_imgs_u8: torch.Tensor,
    device: torch.device,
    target_rate: float = 0.20,
    floor_percentile: float = 25.0,
    cap_percentile: float = 99.5,
) -> Dict[str, float]:
    """
    Per-layer SNN thresholds lambda_l chosen so the expected firing rate
    E[clip(a, lambda)]/lambda lands near `target_rate`, bounded by
    [P{floor_percentile}, P{cap_percentile}] of the positive activations.

    Why not the paper's M_l = max (their T=200 tolerates 1% rates): our hardware
    readout window is T=8..16, where a threshold 4-84x above the typical
    activation starves deep layers (first-spike latency alone exceeds the
    window). The clipping cost is then TRAINED AWAY by fine-tuning/QAT with
    ClippedReLU (Spiking-YOLO, the paper's ref [28], does exactly this).
    """
    model.eval()
    rec_pos: Dict[str, List[torch.Tensor]] = {n: [] for n in PRUNABLE_LAYER_NAMES}
    rec_mean: Dict[str, List[float]] = {n: [] for n in PRUNABLE_LAYER_NAMES}
    for st in range(0, len(calib_imgs_u8), 32):
        xv = calib_imgs_u8[st : st + 32].to(device=device, dtype=torch.float32)
        _, _, feats = model(xv, return_intermediates=True)
        for n in PRUNABLE_LAYER_NAMES:
            v = feats[n].detach().reshape(-1)
            pos = v[v > 0]
            if pos.numel() > 1_000_000:
                pos = pos[:: math.ceil(pos.numel() / 1_000_000)]
            rec_pos[n].append(pos.cpu())
            rec_mean[n].append(float(v.mean().item()) if v.numel() else 0.0)

    lambdas: Dict[str, float] = {}
    for n in PRUNABLE_LAYER_NAMES:
        pos = torch.cat(rec_pos[n])
        mean_act = sum(rec_mean[n]) / max(1, len(rec_mean[n]))
        if pos.numel() == 0:
            lambdas[n] = 1.0
            continue
        p_floor = float(torch.quantile(pos, floor_percentile / 100.0).item())
        p_cap = float(torch.quantile(pos, cap_percentile / 100.0).item())
        lam_rate = mean_act / max(target_rate, 1e-6)
        lambdas[n] = float(min(max(lam_rate, p_floor), max(p_floor, p_cap)))
    return lambdas


def make_clipped_qat_forward(lambdas: Dict[str, float]):
    """
    Build a QAT forward pass whose activations are hard-clamped at the per-layer
    SNN thresholds lambda_l. The clamp uses torch.minimum so the backward pass
    is a clean STE (gradient flows only where a < lambda, exactly matching the
    SNN's saturating firing rate of 100%).
    """

    def qat_forward(m: YOLOv3TinyANN, x: torch.Tensor):
        def qc(conv: nn.Conv2d, inp: torch.Tensor, lam: float) -> torch.Tensor:
            wq, bq, _ = pseudo_quantize_weight_bias(conv.weight, conv.bias, num_bits=8)
            z = F.conv2d(inp, wq, bq, stride=conv.stride, padding=conv.padding)
            return torch.minimum(F.relu(z), torch.as_tensor(lam, device=z.device, dtype=z.dtype))

        def qhead(conv: nn.Conv2d, inp: torch.Tensor) -> torch.Tensor:
            wq, bq, _ = pseudo_quantize_weight_bias(conv.weight, conv.bias, num_bits=8)
            return F.conv2d(inp, wq, bq)

        f1 = qc(m.conv1.conv, x, lambdas["conv1"]); p1 = m.pool1(f1)
        f2 = qc(m.conv2.conv, p1, lambdas["conv2"]); p2 = m.pool2(f2)
        f3 = qc(m.conv3.conv, p2, lambdas["conv3"]); p3 = m.pool3(f3)
        f4 = qc(m.conv4.conv, p3, lambdas["conv4"]); p4 = m.pool4(f4)
        f5 = qc(m.conv5.conv, p4, lambdas["conv5"]); p5 = m.pool5(f5)
        f6 = qc(m.conv6.conv, p5, lambdas["conv6"]); p6 = m.pool6_s1(f6)
        f7 = qc(m.conv7.conv, p6, lambdas["conv7"])
        f8 = qc(m.conv8.conv, f7, lambdas["conv8"])

        h1 = qc(m.h1_conv.conv, f8, lambdas["h1_conv"])
        o1 = qhead(m.h1_out, h1)

        r = qc(m.route_conv.conv, f8, lambdas["route_conv"])
        up = m.upsample(r)
        cat = torch.cat([up, f5], dim=1)
        h2 = qc(m.h2_conv.conv, cat, lambdas["h2_conv"])
        o2 = qhead(m.h2_out, h2)
        return o1, o2

    return qat_forward


# ============================================================================
# 5. Decoding & mAP@0.5 evaluation
# ============================================================================


def decode_and_nms_single(
    h1_fp: np.ndarray,
    h2_fp: np.ndarray,
    anchors: Tuple[Tuple[Tuple[float, float], ...], ...],
    conf_thres: float = 0.05,
    iou_thres: float = 0.45,
) -> np.ndarray:
    cands: List[List[float]] = []
    for h_idx, pred in enumerate((h1_fp, h2_fp)):
        anc = np.asarray(anchors[h_idx], dtype=np.float32)
        g = pred.shape[1]
        stride = 256.0 / float(g)
        p = pred.reshape(3, 8, g, g).transpose(0, 2, 3, 1)
        gy, gx = np.meshgrid(np.arange(g, dtype=np.float32), np.arange(g, dtype=np.float32), indexing="ij")
        sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        cx = (sig(p[..., 0]) + gx[None]) * stride
        cy = (sig(p[..., 1]) + gy[None]) * stride
        pw = np.exp(np.clip(p[..., 2], -5.0, 5.0)) * anc[:, 0, None, None]
        ph = np.exp(np.clip(p[..., 3], -5.0, 5.0)) * anc[:, 1, None, None]
        obj = sig(p[..., 4])
        cls_p = sig(p[..., 5:])
        cid = np.argmax(cls_p, axis=-1)
        sc = obj * np.max(cls_p, axis=-1)
        ai, yy, xx = np.where(sc >= conf_thres)
        for a, y, x in zip(ai.tolist(), yy.tolist(), xx.tolist()):
            w_b, h_b = float(pw[a, y, x]), float(ph[a, y, x])
            c_x, c_y = float(cx[a, y, x]), float(cy[a, y, x])
            cands.append([
                max(0.0, c_x - 0.5 * w_b),
                max(0.0, c_y - 0.5 * h_b),
                min(256.0, c_x + 0.5 * w_b),
                min(256.0, c_y + 0.5 * h_b),
                float(sc[a, y, x]),
                float(cid[a, y, x]),
            ])
    if not cands:
        return np.zeros((0, 6), dtype=np.float32)

    arr = np.array(cands, dtype=np.float32)
    kept: List[np.ndarray] = []
    for cls_v in range(3):
        sub = arr[arr[:, 5] == cls_v]
        if sub.shape[0] == 0:
            continue
        sub = sub[np.argsort(-sub[:, 4])]
        active = np.ones(sub.shape[0], dtype=bool)
        for i in range(sub.shape[0]):
            if not active[i]:
                continue
            kept.append(sub[i])
            if i + 1 < sub.shape[0]:
                rem = np.where(active[i + 1 :])[0] + (i + 1)
                if rem.size > 0:
                    ix1 = np.maximum(sub[i, 0], sub[rem, 0])
                    iy1 = np.maximum(sub[i, 1], sub[rem, 1])
                    ix2 = np.minimum(sub[i, 2], sub[rem, 2])
                    iy2 = np.minimum(sub[i, 3], sub[rem, 3])
                    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                    aa = (sub[i, 2] - sub[i, 0]) * (sub[i, 3] - sub[i, 1])
                    ab = (sub[rem, 2] - sub[rem, 0]) * (sub[rem, 3] - sub[rem, 1])
                    ious = inter / (aa + ab - inter + 1e-9)
                    active[rem[ious > iou_thres]] = False
    out = np.stack(kept, axis=0)
    return out[np.argsort(-out[:, 4])]


def compute_voc_ap50(
    all_preds: List[np.ndarray],
    all_labels: List[torch.Tensor],
) -> Dict[str, Any]:
    aps: Dict[str, float] = {}
    for cls_id, cname in enumerate(TARGET_CLASSES):
        det_records: List[Tuple[float, int, np.ndarray]] = []
        gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        n_gt = 0
        for img_i, lbl in enumerate(all_labels):
            if lbl.numel() > 0:
                m = lbl[:, 0].long() == cls_id
                if m.any():
                    sub = lbl[m].numpy()
                    cx, cy, bw, bh = sub[:, 1] * 256.0, sub[:, 2] * 256.0, sub[:, 3] * 256.0, sub[:, 4] * 256.0
                    gboxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
                    gt_by_img[img_i] = (gboxes, np.zeros(len(gboxes), dtype=bool))
                    n_gt += len(gboxes)
            pr = all_preds[img_i]
            if pr.shape[0] > 0:
                pm = pr[:, 5] == cls_id
                for row in pr[pm]:
                    det_records.append((float(row[4]), img_i, row[:4]))

        if n_gt == 0:
            aps[cname] = 0.0
            continue
        det_records.sort(key=lambda x: -x[0])
        tp = np.zeros(len(det_records), dtype=np.float64)
        fp = np.zeros(len(det_records), dtype=np.float64)
        for d_i, (_, img_i, box) in enumerate(det_records):
            if img_i not in gt_by_img:
                fp[d_i] = 1.0
                continue
            gboxes, used = gt_by_img[img_i]
            ix1 = np.maximum(box[0], gboxes[:, 0])
            iy1 = np.maximum(box[1], gboxes[:, 1])
            ix2 = np.minimum(box[2], gboxes[:, 2])
            iy2 = np.minimum(box[3], gboxes[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            aa = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            ab = (gboxes[:, 2] - gboxes[:, 0]) * (gboxes[:, 3] - gboxes[:, 1])
            ious = inter / (aa + ab - inter + 1e-9)
            best_j = int(np.argmax(ious))
            if ious[best_j] >= 0.50 and not used[best_j]:
                tp[d_i] = 1.0
                used[best_j] = True
            else:
                fp[d_i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / float(n_gt)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([1.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps[cname] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    aps["mAP50"] = float(sum(aps[c] for c in TARGET_CLASSES) / len(TARGET_CLASSES))
    return aps


# ============================================================================
# 6. Pure-Integer CIN SNN Static Inference (reset + T-step head accumulation)
# ============================================================================


# FP32 GEMM over integer operands is bit-exact while every partial sum stays
# <= 2^24 (verified: cuBLAS sgemm is deterministic for identical inputs, and
# exact when all intermediate sums are integers below 2^24). cuDNN conv2d is
# NOT used because its reduction order is non-deterministic. If a layer's
# worst-case amplitude (sum|w| + |b|) exceeds the guard, we split the K
# reduction into chunks whose partial sums stay below it.
_EXACT_INT_LIMIT = 1 << 24


def _int_gemm_conv2d(
    x_f32: torch.Tensor,
    w_f32: torch.Tensor,
    b_f32: torch.Tensor,
    stride: int,
    padding: int,
) -> torch.Tensor:
    """
    Bit-exact integer conv on GPU via unfold + chunked FP32 GEMM.

    x_f32/w_f32/b_f32 carry exact integer values in float32 registers.
    The K dimension (ic*kH*kW) is split so every GEMM partial sum remains an
    exact integer < 2^24; chunks are accumulated in int32 between GEMMs.
    Output dtype: int32.
    """
    bsz, ic, h, w_img = x_f32.shape
    oc, _, kh, kw = w_f32.shape
    cols = F.unfold(x_f32, kernel_size=(kh, kw), stride=stride, padding=padding)  # [B, ic*kh*kw, L]
    L = cols.shape[-1]
    k_total = ic * kh * kw

    # chunk K so that worst-case partial sum < 2^24:
    # per-chunk bound = chunk_k * 255 * 127 (input <=255 only for layer1; spikes are 0/1)
    max_in = 255.0
    max_w = 127.0
    chunk_k = max(1, int(_EXACT_INT_LIMIT / (max_in * max_w)))

    w_mat = w_f32.reshape(oc, k_total).transpose(0, 1)  # [K, oc]
    out = None
    for k0 in range(0, k_total, chunk_k):
        k1 = min(k_total, k0 + chunk_k)
        # [B, L, chunk_k] @ [chunk_k, oc] -> [B, L, oc]; broadcast w over batch
        part = torch.matmul(cols[:, k0:k1, :].transpose(1, 2), w_mat[None, k0:k1, :].expand(bsz, -1, -1))
        # part: [B, L, oc], exact integers < 2^24
        part_i32 = part.round().to(torch.int32)
        out = part_i32 if out is None else out + part_i32
    out = out + b_f32.to(torch.int32).view(1, 1, -1)  # [B, L, oc] + bias
    oh = ow = int(round(math.sqrt(L))) if h == w_img else None
    if oh is None:
        raise NotImplementedError("non-square feature maps not supported")
    return out.transpose(1, 2).reshape(bsz, oc, oh, ow).contiguous()


@torch.no_grad()
def run_snn_static_gpu(
    snn_model: IntegerYOLOv3TinySNN,
    imgs_u8_batch: torch.Tensor,
    device: torch.device,
    steps: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Static-image protocol (paper's discrete-inference setting, T=8..16):
      1. All membrane potentials start from ZERO (fresh `vmem` dict per call).
      2. The SAME image is fed for `steps` consecutive steps; CIN soft reset
         accumulates V_mem across steps exactly like the FPGA.
      3. Detection-head integer outputs are SUMMED over the T steps and divided
         by T -> time-averaged firing-rate readout.

    Bit-exactness: integer values ride in float32 registers; every conv is an
    unfold + chunked FP32 GEMM whose partial sums are provably < 2^24 (hence
    exact); accumulation across chunks/steps is int32. Matches the CPU int32
    hardware model bit-for-bit.

    Returns (h1_avg, h2_avg) in raw integer units (float64 carrier) + mean firing rates.
    """
    lp = snn_model.layer_params
    w_gpu = {k: v.weight_int.to(device=device, dtype=torch.float32) for k, v in lp.items()}
    b_gpu = {k: v.bias_int.to(device=device, dtype=torch.float32) for k, v in lp.items()}
    vth = {k: int(v.v_th_int) for k, v in lp.items()}
    vmem: Dict[str, torch.Tensor] = {}

    x = imgs_u8_batch.to(device=device, dtype=torch.float32)  # exact ints in fp32
    rate_acc: Dict[str, float] = {k: 0.0 for k, v in lp.items() if v.has_cin}

    def _cin_step(name: str, inp: torch.Tensor) -> torch.Tensor:
        p = lp[name]
        acc = _int_gemm_conv2d(inp, w_gpu[name], b_gpu[name], p.stride, p.padding)  # int32
        vm = vmem.get(name)
        v_new = acc if vm is None else (vm + acc)
        v_new = torch.clamp(v_new, -(1 << 31), (1 << 31) - 1)
        spk = (v_new >= vth[name]).to(torch.int32)
        vmem[name] = v_new - spk * vth[name]
        rate_acc[name] += float(spk.to(torch.float64).mean().item()) / steps
        return spk.to(torch.float32)  # 0/1 exact in fp32 for downstream unfold

    h1_sum = torch.zeros((x.shape[0], 24, 8, 8), device=device, dtype=torch.int64)
    h2_sum = torch.zeros((x.shape[0], 24, 16, 16), device=device, dtype=torch.int64)

    for _ in range(steps):
        s1 = _cin_step("conv1", x)
        p1 = F.max_pool2d(s1, 2, 2)
        s2 = _cin_step("conv2", p1)
        p2 = F.max_pool2d(s2, 2, 2)
        s3 = _cin_step("conv3", p2)
        p3 = F.max_pool2d(s3, 2, 2)
        s4 = _cin_step("conv4", p3)
        p4 = F.max_pool2d(s4, 2, 2)
        s5 = _cin_step("conv5", p4)
        p5 = F.max_pool2d(s5, 2, 2)
        s6 = _cin_step("conv6", p5)
        p6 = F.max_pool2d(F.pad(s6, (0, 1, 0, 1)), 2, 1)
        s7 = _cin_step("conv7", p6)
        s8 = _cin_step("conv8", s7)

        s9 = _cin_step("h1_conv", s8)
        h1_sum += _int_gemm_conv2d(s9, w_gpu["h1_out"], b_gpu["h1_out"], 1, 0)

        sr = _cin_step("route_conv", s8)
        up = sr.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        cat = torch.cat([up, s5], dim=1)
        s12 = _cin_step("h2_conv", cat)
        h2_sum += _int_gemm_conv2d(s12, w_gpu["h2_out"], b_gpu["h2_out"], 1, 0)

    return h1_sum.to(torch.float64) / steps, h2_sum.to(torch.float64) / steps, rate_acc


@torch.no_grad()
def evaluate_snn_static_map50(
    snn_model: IntegerYOLOv3TinySNN,
    val_imgs_u8: torch.Tensor,
    val_labels: List[torch.Tensor],
    device: torch.device,
    anchors: Tuple[Tuple[Tuple[float, float], ...], ...],
    steps: int = 8,
    max_samples: int = 1031,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Static-val mAP50 with the correct protocol: per-batch reset + T-step average.

    Dequantization BEFORE sigmoid/exp decoding (issue #4 fix):
        float_head = (1/T) * sum_t o_t * (lambda_prev / S_head)
    which reproduces the Stage-1 float ANN head outputs in distribution.
    """
    n = min(max_samples, val_imgs_u8.shape[0])
    s1_scale = snn_model.layer_params["h1_out"].dequant_out_scale   # lambda_prev / S_head
    s2_scale = snn_model.layer_params["h2_out"].dequant_out_scale
    preds_all: List[np.ndarray] = []
    rate_sum: Dict[str, float] = {}
    n_batches = 0
    bsz = 32
    for st in range(0, n, bsz):
        h1_avg, h2_avg, rates = run_snn_static_gpu(snn_model, val_imgs_u8[st : st + bsz], device, steps=steps)
        h1_np = h1_avg.cpu().numpy().astype(np.float32) * s1_scale
        h2_np = h2_avg.cpu().numpy().astype(np.float32) * s2_scale
        for i in range(h1_np.shape[0]):
            preds_all.append(decode_and_nms_single(h1_np[i], h2_np[i], anchors, conf_thres=0.05, iou_thres=0.45))
        for k, v in rates.items():
            rate_sum[k] = rate_sum.get(k, 0.0) + v
        n_batches += 1
    mean_rates = {k: v / max(1, n_batches) for k, v in rate_sum.items()}
    return compute_voc_ap50(preds_all, val_labels[:n]), mean_rates


@torch.no_grad()
def evaluate_ann_map50(
    model: nn.Module,
    val_imgs_u8: torch.Tensor,
    val_labels: List[torch.Tensor],
    device: torch.device,
    anchors: Tuple[Tuple[Tuple[float, float], ...], ...],
    max_samples: int = 1031,
) -> Dict[str, Any]:
    n = min(max_samples, val_imgs_u8.shape[0])
    model.eval()
    preds_all: List[np.ndarray] = []
    for st in range(0, n, 64):
        xv = val_imgs_u8[st : st + 64].to(device=device, dtype=torch.float32)
        p1, p2 = model(xv)
        p1_np, p2_np = p1.detach().cpu().numpy(), p2.detach().cpu().numpy()
        for i in range(p1_np.shape[0]):
            preds_all.append(decode_and_nms_single(p1_np[i], p2_np[i], anchors, conf_thres=0.05, iou_thres=0.45))
    return compute_voc_ap50(preds_all, val_labels[:n])


@torch.no_grad()
def verify_ann_snn_head_mse(
    fused_baked_model: YOLOv3TinyANN,
    snn_model: IntegerYOLOv3TinySNN,
    val_imgs_u8: torch.Tensor,
    device: torch.device,
    steps: int = 8,
    n_images: int = 128,
) -> Dict[str, float]:
    """Print & return the MSE between Stage-1 ANN head outputs and the dequantized
    T-step-averaged SNN head outputs (issue #4 acceptance check)."""
    n = min(n_images, val_imgs_u8.shape[0])
    fused_baked_model.eval()
    lp = snn_model.layer_params
    s1_scale, s2_scale = lp["h1_out"].dequant_out_scale, lp["h2_out"].dequant_out_scale

    mse1 = mse2 = 0.0
    max1 = max2 = 0.0
    cos1_num = cos1_den_a = cos1_den_b = 0.0
    cos2_num = cos2_den_a = cos2_den_b = 0.0
    n_done = 0
    for st in range(0, n, 32):
        xv = val_imgs_u8[st : st + 32].to(device=device, dtype=torch.float32)
        a1, a2 = fused_baked_model(xv)
        h1_avg, h2_avg, _ = run_snn_static_gpu(snn_model, val_imgs_u8[st : st + 32], device, steps=steps)
        s1 = h1_avg * s1_scale
        s2 = h2_avg * s2_scale
        d1 = (a1 - s1).pow(2)
        d2 = (a2 - s2).pow(2)
        mse1 += float(d1.sum().item())
        mse2 += float(d2.sum().item())
        max1 = max(max1, float((a1 - s1).abs().max().item()))
        max2 = max(max2, float((a2 - s2).abs().max().item()))
        cos1_num += float((a1 * s1).sum().item())
        cos1_den_a += float(a1.pow(2).sum().item())
        cos1_den_b += float(s1.pow(2).sum().item())
        cos2_num += float((a2 * s2).sum().item())
        cos2_den_a += float(a2.pow(2).sum().item())
        cos2_den_b += float(s2.pow(2).sum().item())
        n_done += a1.numel() + a2.numel()

    e1 = mse1 / max(1, int(np.prod((n, 24, 8, 8))))
    e2 = mse2 / max(1, int(np.prod((n, 24, 16, 16))))
    cos1 = cos1_num / (math.sqrt(cos1_den_a) * math.sqrt(cos1_den_b) + 1e-12)
    cos2 = cos2_num / (math.sqrt(cos2_den_a) * math.sqrt(cos2_den_b) + 1e-12)

    print(
        f"  [Head-MSE @T={steps}] ANN vs SNN-dequant  |  h1(8x8): MSE={e1:.5f} maxAbs={max1:.3f} cos={cos1:.5f}"
        f"  |  h2(16x16): MSE={e2:.5f} maxAbs={max2:.3f} cos={cos2:.5f}",
        flush=True,
    )
    return {"h1_mse": e1, "h2_mse": e2, "h1_cos": cos1, "h2_cos": cos2, "h1_max_abs": max1, "h2_max_abs": max2}


@torch.no_grad()
def check_cpu_gpu_bit_exact(
    snn_model: IntegerYOLOv3TinySNN,
    imgs_u8: torch.Tensor,
    device: torch.device,
    steps: int = 8,
) -> float:
    """CPU int32 hardware model vs GPU FP64 simulator must agree bit-for-bit."""
    snn_model.reset_potentials()
    h1_sum = torch.zeros((imgs_u8.shape[0], 24, 8, 8), dtype=torch.int64)
    h2_sum = torch.zeros((imgs_u8.shape[0], 24, 16, 16), dtype=torch.int64)
    rates: Dict[str, float] = {}
    for _ in range(steps):
        h1, h2, rates, _ = snn_model.forward_single_step(imgs_u8)
        h1_sum += h1.to(torch.int64)
        h2_sum += h2.to(torch.int64)
    g1, g2, _ = run_snn_static_gpu(snn_model, imgs_u8, device, steps=steps)
    assert torch.equal(h1_sum.double() / steps, g1.cpu().double()), "CPU int32 vs GPU FP64 head-1 mismatch!"
    assert torch.equal(h2_sum.double() / steps, g2.cpu().double()), "CPU int32 vs GPU FP64 head-2 mismatch!"
    mean_fr = sum(rates.values()) / max(1, len(rates))
    return mean_fr


# ============================================================================
# 7. RTL V_th parameter sync (data values only; RTL structure untouched)
# ============================================================================


def sync_rtl_vth_parameters(rtl_top_path: Path, snn_model: IntegerYOLOv3TinySNN) -> Dict[str, int]:
    vth_map = {
        "VTH_1": snn_model.layer_params["conv1"].v_th_int,
        "VTH_2": snn_model.layer_params["conv2"].v_th_int,
        "VTH_3": snn_model.layer_params["conv3"].v_th_int,
        "VTH_4": snn_model.layer_params["conv4"].v_th_int,
        "VTH_5": snn_model.layer_params["conv5"].v_th_int,
        "VTH_6": snn_model.layer_params["conv6"].v_th_int,
        "VTH_7": snn_model.layer_params["conv7"].v_th_int,
        "VTH_8": snn_model.layer_params["conv8"].v_th_int,
        "VTH_9": snn_model.layer_params["h1_conv"].v_th_int,
        "VTH_11": snn_model.layer_params["route_conv"].v_th_int,
        "VTH_12": snn_model.layer_params["h2_conv"].v_th_int,
    }
    text = rtl_top_path.read_text(encoding="utf-8")
    for param_name, val in vth_map.items():
        pattern = rf"(parameter\s+signed\s+\[31:0\]\s+{param_name}\s*=\s*)32'sd\d+"
        text, n_rep = re.subn(pattern, rf"\g<1>32'sd{int(val)}", text)
        if n_rep != 1:
            raise RuntimeError(f"Failed to update {param_name} in {rtl_top_path} (matches={n_rep})")
    rtl_top_path.write_text(text, encoding="utf-8")
    return vth_map


# ============================================================================
# 8. Generic detector training loop (Stage 1a / 1c / Stage 2 QAT)
# ============================================================================


def train_detector(
    model: nn.Module,
    forward_fn,
    train_imgs_u8: torch.Tensor,
    train_labels: List[torch.Tensor],
    val_imgs_u8: torch.Tensor,
    val_labels: List[torch.Tensor],
    anchors,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    head_lr_mult: float,
    tag: str,
    eval_every: int = 4,
    leaky_anneal_epochs: int = 0,
    l1_gamma: float = 0.0,
    smoke: bool = False,
    max_eval: Optional[int] = None,
) -> Tuple[float, Dict[str, Any]]:
    criterion = BalancedCIoUYOLOLoss(nc=3, img_size=256, anchors=anchors).to(device)

    head_ids = {"h1_out", "h2_out"}
    decay, no_decay, head_p, head_b = [], [], [], []
    for n_name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = any(n_name.startswith(h) for h in head_ids)
        if p.ndim <= 1 or n_name.endswith(".bias"):
            (head_b if is_head else no_decay).append(p)
        else:
            (head_p if is_head else decay).append(p)
    param_groups = [
        {"params": decay, "lr": lr, "weight_decay": 2e-4},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        {"params": head_p, "lr": lr * head_lr_mult, "weight_decay": 2e-4},
        {"params": head_b, "lr": lr * head_lr_mult, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.02)

    n_train = len(train_imgs_u8)
    best_map = -1.0
    best_state: Optional[Dict[str, Any]] = None
    best_ap: Dict[str, Any] = {}
    max_eval_n = max_eval if max_eval is not None else len(val_imgs_u8)

    for ep in range(1, epochs + 1):
        # LeakyReLU negative-slope annealing 0.1 -> 0 (ends as pure ReLU)
        if leaky_anneal_epochs > 0:
            slope = 0.1 * max(0.0, 1.0 - (ep - 1) / float(leaky_anneal_epochs))
            for name in PRUNABLE_LAYER_NAMES:
                act = getattr(model, name).act
                if isinstance(act, nn.LeakyReLU):
                    act.negative_slope = slope

        model.train()
        perm = list(range(n_train))
        random.shuffle(perm)
        ep_loss, n_steps = 0.0, 0
        use_aug = ep <= max(1, epochs - 6)
        mos_p = 0.45 if ep <= max(1, epochs - 12) else 0.0

        for st in range(0, n_train, batch_size):
            batch_idx = perm[st : st + batch_size]
            xb, yb = sample_augmented_batch(train_imgs_u8, train_labels, batch_idx, device, augment=use_aug, mosaic_prob=mos_p)
            optimizer.zero_grad(set_to_none=True)
            preds = forward_fn(model, xb)
            loss = criterion(preds, yb)
            loss.backward()
            if l1_gamma > 0.0:
                apply_bn_l1_regularization(model, l1_gamma)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_steps += 1
            if smoke and n_steps >= 2:
                break
        scheduler.step()

        if ep % eval_every == 0 or ep == epochs or smoke:
            ap_res = evaluate_ann_map50(model, val_imgs_u8, val_labels, device, anchors, max_samples=max_eval_n)
            print(
                f"  [{tag} Ep {ep:02d}/{epochs}] loss={ep_loss/max(1,n_steps):.4f} | "
                f"mAP50={ap_res['mAP50']*100:.2f}% (car={ap_res['car']*100:.1f}%, "
                f"person={ap_res['person']*100:.1f}%, bicycle={ap_res['bicycle']*100:.1f}%)",
                flush=True,
            )
            if ap_res["mAP50"] > best_map:
                best_map = ap_res["mAP50"]
                best_state = copy.deepcopy(model.state_dict())
                best_ap = ap_res
            if smoke:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_map, best_ap


# ============================================================================
# 9. Main pipeline
# ============================================================================


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--voc-root",
        default=os.environ.get("VOC_ROOT", str(ROOT / "VOCdevkit")),
        help="Path to VOCdevkit directory (or set VOC_ROOT env var)",
    )
    ap.add_argument("--cache-dir", default=str(ROOT / "data_voc3_cache"))
    ap.add_argument("--darknet-weights", default=str(ROOT / "checkpoints" / "yolov3-tiny.weights"))
    ap.add_argument("--wide-epochs", type=int, default=24)
    ap.add_argument("--leaky-anneal-epochs", type=int, default=16)
    ap.add_argument("--finetune-epochs", type=int, default=30)
    ap.add_argument("--qat-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--finetune-batch-size", type=int, default=64)
    ap.add_argument("--l1-gamma", type=float, default=3e-4)
    ap.add_argument("--target-rate", type=float, default=0.20,
                    help="target mean firing rate per layer; lambda = E[a]/target bounded by "
                         "[P25, P99.5] of positive activations (T=8-friendly)")
    ap.add_argument("--percentile", type=float, default=99.5,
                    help="fallback calibration percentile when no clip lambdas are available")
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--calib-images", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force-stage", default="", help="comma list of stages to rerun: wide,prune,finetune,qat,calibrate")
    ap.add_argument("--smoke-test", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t_global = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 96, flush=True)
    print(" VOC-3 YOLOv3-tiny -> SNN+CIN  |  Paper-faithful pipeline v2", flush=True)
    print("   Wide(Darknet+L1gamma+LeakyAnneal) -> FixedChannelPrune -> ReLU finetune", flush=True)
    print("   -> BNfold -> 8bit QAT -> lambda calibration -> Integer CIN SNN -> FPGA export", flush=True)
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    print(f" HARDWARE LOCK: channels={FIXED_HW_CHANNELS}", flush=True)
    print("=" * 96, flush=True)

    force = {s.strip() for s in args.force_stage.split(",") if s.strip()}
    smoke = args.smoke_test
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    splits = load_or_build_voc3_cache(Path(args.voc_root), Path(args.cache_dir), img_size=256, seed=args.seed)
    train_imgs_u8: torch.Tensor = splits["train"]["images_u8"]
    train_labels: List[torch.Tensor] = splits["train"]["labels"]
    val_imgs_u8: torch.Tensor = splits["val"]["images_u8"]
    val_labels: List[torch.Tensor] = splits["val"]["labels"]
    anchors = splits.get("anchors")
    if anchors is None:  # legacy cache without anchors: recluster from train labels
        wh = np.concatenate(
            [np.stack([l[:, 3].numpy() * 256, l[:, 4].numpy() * 256], axis=1) for l in train_labels if l.numel() > 0]
        )
        anchors = kmeans_anchors(wh, seed=args.seed)
    print(f"[Data] Train={len(train_imgs_u8)} Val={len(val_imgs_u8)} | anchors h1={anchors[0]} h2={anchors[1]}", flush=True)

    n_eval_full = 16 if smoke else len(val_imgs_u8)

    # ------------------------------------------------------- Stage 1a: wide
    wide_ckpt = CKPT_DIR / "stage1a_wide_voc3.pt"
    if wide_ckpt.is_file() and "wide" not in force:
        print(f"\n[Stage 1a] Loading cached wide model from {wide_ckpt}", flush=True)
        wide_model = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256, channel_cfg=WIDE_CHANNEL_CFG, fused=False).to(device)
        wide_model.load_state_dict(torch.load(str(wide_ckpt), map_location=device, weights_only=False)["state_dict"])
    else:
        print(f"\n[Stage 1a] Wide YOLOv3-tiny ({WIDE_CHANNEL_CFG}) <- Darknet COCO pretrained", flush=True)
        wide_model = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256, channel_cfg=WIDE_CHANNEL_CFG, fused=False).to(device)
        dn_path = Path(args.darknet_weights)
        if dn_path.is_file():
            load_darknet_yolov3_tiny_pretrained(wide_model, dn_path)
        else:
            print(f"  [WARN] Darknet weights not found at {dn_path}; cold-start heads", flush=True)
            init_head_biases(wide_model)
        # Darknet was trained with LeakyReLU(0.1): match it, then anneal to 0 (= ReLU)
        for name in PRUNABLE_LAYER_NAMES:
            getattr(wide_model, name).act = nn.LeakyReLU(0.1).to(device)

        wide_epochs = 1 if smoke else args.wide_epochs
        anneal_ep = 0 if smoke else args.leaky_anneal_epochs
        wide_map, _ = train_detector(
            wide_model,
            forward_fn=lambda m, x: m(x),
            train_imgs_u8=train_imgs_u8, train_labels=train_labels,
            val_imgs_u8=val_imgs_u8, val_labels=val_labels,
            anchors=anchors, device=device,
            epochs=wide_epochs, batch_size=args.batch_size,
            lr=2e-3, head_lr_mult=5.0,
            tag="Wide-L1g",
            eval_every=4 if not smoke else 1,
            leaky_anneal_epochs=anneal_ep,
            l1_gamma=0.0 if smoke else args.l1_gamma,
            smoke=smoke, max_eval=n_eval_full,
        )
        # Safety: force pure ReLU semantics for pruning/selection & downstream stages
        for name in PRUNABLE_LAYER_NAMES:
            getattr(wide_model, name).act = nn.ReLU().to(device)
        if not smoke:
            torch.save({"state_dict": wide_model.cpu().state_dict(), "anchors": anchors, "val_map50": wide_map}, str(wide_ckpt))
            wide_model.to(device)
        print(f"  [Stage 1a] Wide model done (best mAP50={wide_map*100:.2f}%), saved -> {wide_ckpt.name}", flush=True)

    # --------------------------------------------- Stage 1b: fixed prune
    print(f"\n[Stage 1b] Pruning wide -> FPGA-fixed channels (top-|gamma|, Concat remapped)", flush=True)
    fixed_model, prune_report = prune_to_fixed_channels(wide_model, FIXED_HW_CHANNELS)
    for name in PRUNABLE_LAYER_NAMES:
        s = prune_report["layer_stats"][name]
        print(
            f"  {name:12s}: {s['orig_channels']:5d} -> {s['fixed_channels']:4d} ch "
            f"(kept |g| mean {s['gamma_mean_kept']:.4f} vs pruned {s['gamma_mean_pruned']})",
            flush=True,
        )
    print(
        f"  Params: {prune_report['orig_params']/1e6:.2f}M -> {prune_report['fixed_params']/1e6:.2f}M "
        f"({prune_report['param_reduction_pct']:.1f}% cut) | Concat in = 44+116 = 160 (4-aligned OK)",
        flush=True,
    )
    del wide_model

    # ------------------------------- Stage 1c: fixed finetune (two-phase)
    # Phase A (ReLU): recover pruned-network accuracy; the Darknet-inherited deep
    #   layers (conv5-8) are nearly silent right after pruning and NEED an
    #   unconstrained fine-tune to re-densify before any clipping is applied.
    # Phase B (ClippedReLU): re-measure lambdas on the recovered model and
    #   fine-tune again with saturating activations so the network adapts to the
    #   firing-rate ceiling it will face in the T=8 SNN (Spiking-YOLO style).
    fixed_relu_ckpt = CKPT_DIR / "stage1c_fixed_voc3.pt"
    fixed_ckpt = CKPT_DIR / "stage1c_fixed_clipped_voc3.pt"

    if fixed_ckpt.is_file() and "finetune" not in force:
        print(f"\n[Stage 1c] Loading cached clipped fixed-channel model from {fixed_ckpt}", flush=True)
        fixed_model = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256, channel_cfg=FIXED_HW_CHANNELS, fused=False).to(device)
        ck1c = torch.load(str(fixed_ckpt), map_location=device, weights_only=False)
        fixed_model.load_state_dict(ck1c["state_dict"])
        clip_lambdas = ck1c["clip_lambdas"]
    else:
        # ---- Phase A: plain ReLU recovery fine-tune ----
        if fixed_relu_ckpt.is_file():
            print(f"\n[Stage 1c-A] Loading cached ReLU fine-tuned model from {fixed_relu_ckpt}", flush=True)
            fixed_model = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256, channel_cfg=FIXED_HW_CHANNELS, fused=False).to(device)
            fixed_model.load_state_dict(torch.load(str(fixed_relu_ckpt), map_location=device, weights_only=False)["state_dict"])
        else:
            print(f"\n[Stage 1c-A] ReLU recovery fine-tune ({args.finetune_epochs} epochs)", flush=True)
            ft_epochs = 1 if smoke else args.finetune_epochs
            fixed_map, fixed_ap = train_detector(
                fixed_model,
                forward_fn=lambda m, x: m(x),
                train_imgs_u8=train_imgs_u8, train_labels=train_labels,
                val_imgs_u8=val_imgs_u8, val_labels=val_labels,
                anchors=anchors, device=device,
                epochs=ft_epochs, batch_size=args.finetune_batch_size,
                lr=8e-4, head_lr_mult=3.0,
                tag="Fixed-ReLU",
                eval_every=3 if not smoke else 1,
                smoke=smoke, max_eval=n_eval_full,
            )
            if not smoke:
                torch.save({"state_dict": fixed_model.cpu().state_dict(), "anchors": anchors}, str(fixed_relu_ckpt))
                fixed_model.to(device)

        ann_ap = evaluate_ann_map50(fixed_model, val_imgs_u8, val_labels, device, anchors, max_samples=n_eval_full)
        print(
            f"  [Stage 1c-A] ReLU ANN baseline mAP50 = {ann_ap['mAP50']*100:.2f}% "
            f"(car={ann_ap['car']*100:.1f}%, person={ann_ap['person']*100:.1f}%, bicycle={ann_ap['bicycle']*100:.1f}%)",
            flush=True,
        )

        # ---- Phase B: ClippedReLU conversion-adapted fine-tune ----
        clip_lambdas = compute_clip_lambdas(
            fixed_model, train_imgs_u8[:256], device, target_rate=args.target_rate
        )
        print(f"\n[Stage 1c-B] clip lambdas (target rate {args.target_rate:.0%}): "
              + ", ".join(f"{k}={v:.3f}" for k, v in clip_lambdas.items()), flush=True)
        for name in PRUNABLE_LAYER_NAMES:
            getattr(fixed_model, name).act = ClippedReLU(clip_lambdas[name]).to(device)

        clip_epochs = 1 if smoke else max(4, args.finetune_epochs // 2)
        print(f"[Stage 1c-B] Clipped-ReLU fine-tune ({clip_epochs} epochs)", flush=True)
        clip_map, _ = train_detector(
            fixed_model,
            forward_fn=lambda m, x: m(x),
            train_imgs_u8=train_imgs_u8, train_labels=train_labels,
            val_imgs_u8=val_imgs_u8, val_labels=val_labels,
            anchors=anchors, device=device,
            epochs=clip_epochs, batch_size=args.finetune_batch_size,
            lr=3e-4, head_lr_mult=2.0,
            tag="Fixed-ClipReLU",
            eval_every=2 if not smoke else 1,
            smoke=smoke, max_eval=n_eval_full,
        )
        ann_ap = evaluate_ann_map50(fixed_model, val_imgs_u8, val_labels, device, anchors, max_samples=n_eval_full)
        print(
            f"  [Stage 1c-B] Clipped ANN baseline mAP50 = {ann_ap['mAP50']*100:.2f}% "
            f"(car={ann_ap['car']*100:.1f}%, person={ann_ap['person']*100:.1f}%, bicycle={ann_ap['bicycle']*100:.1f}%)",
            flush=True,
        )
        if not smoke:
            torch.save(
                {"state_dict": fixed_model.cpu().state_dict(), "anchors": anchors,
                 "val_map50": ann_ap["mAP50"], "clip_lambdas": clip_lambdas},
                str(fixed_ckpt),
            )
            fixed_model.to(device)

    # -------------------------------------- Stage 2: BN fold + clipped-ReLU QAT
    qat_ckpt = CKPT_DIR / "stage2_qat_baked_voc3.pt"
    if qat_ckpt.is_file() and "qat" not in force:
        print(f"\n[Stage 2] Loading cached BN-folded + QAT-baked model from {qat_ckpt}", flush=True)
        fused_baked = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256, channel_cfg=FIXED_HW_CHANNELS, fused=True).to(device)
        fused_baked.load_state_dict(torch.load(str(qat_ckpt), map_location=device, weights_only=False)["state_dict"])
        clip_lambdas = torch.load(str(qat_ckpt), map_location="cpu", weights_only=False).get("clip_lambdas")
        if clip_lambdas is None:
            clip_lambdas = compute_clip_lambdas(fused_baked, train_imgs_u8[:256], device, target_rate=args.target_rate)
    else:
        print("\n[Stage 2] Lossless Conv+BN folding ...", flush=True)
        fused_model, fold_err = fuse_yolov3_tiny_bn(fixed_model)
        print(f"  Fold verification max rel-err = {fold_err:.3e} (lossless)", flush=True)
        # Re-attach the SAME clipping levels on the folded model (folding resets .act)
        for name in PRUNABLE_LAYER_NAMES:
            getattr(fused_model, name).act = ClippedReLU(clip_lambdas[name]).to(device)

        qat_epochs = 1 if smoke else args.qat_epochs
        if qat_epochs > 0:
            print(f"  Clipped-ReLU Scale-Aware QAT ({qat_epochs} epochs, 8-bit STE, clamp@lambda)...", flush=True)
            clipped_fwd = make_clipped_qat_forward(clip_lambdas)
            qat_map, _ = train_detector(
                fused_model,
                forward_fn=clipped_fwd,
                train_imgs_u8=train_imgs_u8, train_labels=train_labels,
                val_imgs_u8=val_imgs_u8, val_labels=val_labels,
                anchors=anchors, device=device,
                epochs=qat_epochs, batch_size=args.finetune_batch_size,
                lr=1.5e-4, head_lr_mult=1.0,
                tag="ClippedQAT",
                eval_every=2 if not smoke else 1,
                smoke=smoke, max_eval=n_eval_full,
            )
        # Bake round-trip weights so float forward == deployed integer network
        bake_fake_quantized_weights(fused_model, num_bits=8)
        fused_baked = fused_model
        qat_ap = evaluate_ann_map50(fused_baked, val_imgs_u8, val_labels, device, anchors, max_samples=n_eval_full)
        print(f"  [Stage 2] Clipped-QAT-baked ANN mAP50 = {qat_ap['mAP50']*100:.2f}%", flush=True)
        if not smoke:
            torch.save(
                {"state_dict": fused_baked.cpu().state_dict(), "anchors": anchors,
                 "val_map50": qat_ap["mAP50"], "clip_lambdas": clip_lambdas},
                str(qat_ckpt),
            )
            fused_baked.to(device)

    # -------------------------- Stage 3: lambda calibration + integer export
    print(f"\n[Stage 3] Threshold & bias normalization with clip lambdas (paper Eq.7/10-12)", flush=True)
    n_calib = min(args.calib_images, len(train_imgs_u8))
    calib_idx = np.linspace(0, len(train_imgs_u8) - 1, n_calib).round().astype(int)
    calib_imgs = train_imgs_u8[torch.from_numpy(calib_idx)]
    snn_model = calibrate_and_quantize_snn(
        fused_baked, calib_imgs, num_bits=8, lambdas_override=clip_lambdas
    )
    print(
        "  layer     | lambda_l | V_th=lam_l/lam_{l-1} | S_l      | V_th_int | dequant(lam_prev/S)",
        flush=True,
    )
    for hw_id, mod_name in IntegerYOLOv3TinySNN.LAYER_ORDER:
        p = snn_model.layer_params[mod_name]
        lam = p.act_lambda if p.has_cin else float("nan")
        print(
            f"  {hw_id:8s} ({mod_name:11s}) | {lam:7.3f} | {p.v_th_float:19.4f} | {p.scale_s:8.1f} | {p.v_th_int:8d} | {p.dequant_out_scale:.6f}",
            flush=True,
        )
    if not smoke:
        torch.save(
            {
                "layer_params": snn_model.layer_params,
                "channel_cfg": FIXED_HW_CHANNELS,
                "anchors": anchors,
                "clip_lambdas": clip_lambdas,
                "target_rate": args.target_rate,
            },
            str(CKPT_DIR / "stage3_integer_snn_voc3.pt"),
        )

    # ------------------------------------- Stage 4: evaluation & verification
    print(f"\n[Stage 4] Static-val evaluation (reset + T-step average) & ANN-consistency checks", flush=True)
    ann_ap = evaluate_ann_map50(fused_baked, val_imgs_u8, val_labels, device, anchors, max_samples=n_eval_full)
    print(
        f"  ANN (float, QAT-baked) mAP50 = {ann_ap['mAP50']*100:.2f}% "
        f"(car={ann_ap['car']*100:.1f}%, person={ann_ap['person']*100:.1f}%, bicycle={ann_ap['bicycle']*100:.1f}%)",
        flush=True,
    )

    t_eval = args.warmup_steps if smoke else args.warmup_steps
    snn_ap, mean_rates = evaluate_snn_static_map50(
        snn_model, val_imgs_u8, val_labels, device, anchors, steps=t_eval, max_samples=n_eval_full
    )
    print(
        f"  SNN (static, T={t_eval})   mAP50 = {snn_ap['mAP50']*100:.2f}% "
        f"(car={snn_ap['car']*100:.1f}%, person={snn_ap['person']*100:.1f}%, bicycle={snn_ap['bicycle']*100:.1f}%) "
        f"| drop vs ANN = {(ann_ap['mAP50']-snn_ap['mAP50'])*100:.2f} pts",
        flush=True,
    )
    if not smoke:
        snn_ap16, _ = evaluate_snn_static_map50(
            snn_model, val_imgs_u8, val_labels, device, anchors, steps=16, max_samples=n_eval_full
        )
        print(f"  SNN (static, T=16)  mAP50 = {snn_ap16['mAP50']*100:.2f}% (rate-resolution ceiling)", flush=True)

    verify_ann_snn_head_mse(fused_baked, snn_model, val_imgs_u8, device, steps=t_eval, n_images=min(128, n_eval_full))
    mean_fr = check_cpu_gpu_bit_exact(snn_model, val_imgs_u8[:4], device, steps=t_eval)
    print(f"  CPU int32 vs GPU FP64: bit-identical OK | mean T={t_eval} firing rate = {mean_fr*100:.2f}%", flush=True)
    fr_str = ", ".join(f"{k}={v*100:.1f}%" for k, v in mean_rates.items())
    print(f"  Per-layer firing rates (T={t_eval}): {fr_str}", flush=True)

    if smoke:
        print("\n[SmokeTest] PASSED end-to-end! No exports/RTL touched.", flush=True)
        return 0

    # ------------------------------------------------- Stage 5: FPGA export
    print("\n[Stage 5] FPGA export (bit-exact ROMs + golden vectors) & RTL V_th sync", flush=True)
    s1_sc = snn_model.layer_params["h1_out"].dequant_out_scale
    s2_sc = snn_model.layer_params["h2_out"].dequant_out_scale

    # 5 showcase frames scored by SNN static detections (Frame 0 = multi-object)
    scored_multi: List[Tuple[float, int, np.ndarray]] = []
    scored_single: List[Tuple[float, int, np.ndarray]] = []
    with torch.no_grad():
        vh1_chunks, vh2_chunks = [], []
        for st in range(0, len(val_imgs_u8), 32):
            c1, c2, _ = run_snn_static_gpu(snn_model, val_imgs_u8[st : st + 32], device, steps=args.warmup_steps)
            vh1_chunks.append(c1.cpu())
            vh2_chunks.append(c2.cpu())
        vh1_np = torch.cat(vh1_chunks, dim=0).numpy().astype(np.float32) * s1_sc
        vh2_np = torch.cat(vh2_chunks, dim=0).numpy().astype(np.float32) * s2_sc
        for i in range(vh1_np.shape[0]):
            gt = val_labels[i]
            if gt.shape[0] < 1 or gt.shape[0] > 5:
                continue
            pr = decode_and_nms_single(vh1_np[i], vh2_np[i], anchors, conf_thres=0.35, iou_thres=0.45)
            if pr.shape[0] == gt.shape[0] and pr.shape[0] >= 1:
                gt_np = gt.numpy()
                gx1 = (gt_np[:, 1] - 0.5 * gt_np[:, 3]) * 256.0
                gy1 = (gt_np[:, 2] - 0.5 * gt_np[:, 4]) * 256.0
                gx2 = (gt_np[:, 1] + 0.5 * gt_np[:, 3]) * 256.0
                gy2 = (gt_np[:, 2] + 0.5 * gt_np[:, 4]) * 256.0
                used_g = set()
                all_tp = True
                mean_iou = 0.0
                for row in pr:
                    best_iou, best_k = 0.0, -1
                    for k in range(len(gt_np)):
                        if k in used_g or int(row[5]) != int(gt_np[k, 0]):
                            continue
                        ix1, iy1 = max(row[0], gx1[k]), max(row[1], gy1[k])
                        ix2, iy2 = min(row[2], gx2[k]), min(row[3], gy2[k])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        union = (row[2] - row[0]) * (row[3] - row[1]) + (gx2[k] - gx1[k]) * (gy2[k] - gy1[k]) - inter + 1e-6
                        iou_v = inter / union
                        if iou_v > best_iou:
                            best_iou, best_k = iou_v, k
                    if best_iou < 0.55 or best_k < 0:
                        all_tp = False
                        break
                    used_g.add(best_k)
                    mean_iou += best_iou
                if all_tp:
                    mean_iou /= float(pr.shape[0])
                    n_distinct_cls = len(set(pr[:, 5].astype(int).tolist()))
                    score_metric = float(pr[:, 4].mean()) + 0.5 * mean_iou + 0.25 * n_distinct_cls
                    if pr.shape[0] >= 2:
                        scored_multi.append((score_metric, i, pr))
                    else:
                        scored_single.append((score_metric, i, pr))

    scored_multi.sort(key=lambda x: -x[0])
    scored_single.sort(key=lambda x: -x[0])
    combined = scored_multi + scored_single
    chosen_indices = [idx for _, idx, _ in combined[:5]]
    while len(chosen_indices) < 5:
        chosen_indices.append(len(chosen_indices))
    print(f"  Selected 5 showcase val frames: {[splits['val']['ids'][k] for k in chosen_indices]}", flush=True)
    if combined:
        f0_pr = combined[0][2]
        for b_i, row in enumerate(f0_pr):
            cname = TARGET_CLASSES[int(row[5])]
            print(
                f"    Frame0 Box[{b_i+1}]: {cname:8s} score={row[4]:.3f} "
                f"xyxy=({row[0]:.1f}, {row[1]:.1f}, {row[2]:.1f}, {row[3]:.1f})",
                flush=True,
            )

    golden_5_frames = val_imgs_u8[chosen_indices]
    export_dir = str(ROOT / "fpga_exports")
    exp_summary = export_fpga_artifacts(snn_model, golden_5_frames, export_dir=export_dir, warmup_steps=args.warmup_steps)
    ver_summary = verify_fpga_exports(snn_model, export_dir=export_dir)
    assert ver_summary["channel_4_alignment_passed"] and ver_summary["mem_bit_exact_passed"] and ver_summary["golden_5_frames_bit_exact_passed"]

    # Annotate hardware_config.json with host-side decode info (anchors + T-average readout)
    hw_cfg_path = Path(export_dir) / "hardware_config.json"
    hw_cfg = json.loads(hw_cfg_path.read_text(encoding="utf-8"))
    hw_cfg["host_decode"] = {
        "anchors_px": {"head1_8x8": [list(a) for a in anchors[0]], "head2_16x16": [list(a) for a in anchors[1]]},
        "head_readout": (
            "static image: reset V_mem, feed same frame T steps, average integer outputs over T, "
            "then multiply by dequant_out_scale (= lambda_prev / S_head) before sigmoid/exp decode; "
            "continuous video: T=1 per frame without reset (CIN)"
        ),
        "frame0_warmup_average_steps": args.warmup_steps,
    }
    hw_cfg_path.write_text(json.dumps(hw_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    vth_map = sync_rtl_vth_parameters(ROOT / "rtl" / "yolov3_tiny_snn_top.v", snn_model)
    print(f"  Synced RTL V_th parameters: {vth_map}", flush=True)
    print(
        f"\nDONE in {time.time() - t_global:.1f}s | ANN mAP50={ann_ap['mAP50']*100:.2f}% | "
        f"SNN(T={args.warmup_steps}) mAP50={snn_ap['mAP50']*100:.2f}% | "
        f"ROM={exp_summary['total_rom_kb']} KB in {exp_summary['num_mem_files']} mem files",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

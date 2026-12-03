# -*- coding: utf-8 -*-
"""Manifest-driven CPU dual-head YOLOv3-tiny SNN decoder & NMS (`heads.json`).

Matches `models/yolov3_tiny_snn.py::decode_yolo_predictions` and the merged
128-bit `m_axis` packet layout of `rtl/yolov3_tiny_snn_axi_wrapper.v`:
  - Total S2MM packet per frame: 30,720 bytes (7,680 signed int32, 1,920 x 128b beats)
      * `head1` (`layer10` / `h1_out`): offset 0,      6,144 B -> [8, 8, 24] int32 HWC
      * `head2` (`layer13` / `h2_out`): offset 6,144, 24,576 B -> [16, 16, 24] int32 HWC
  - Dequantisation: `real_chw = hwc.transpose(2, 0, 1).astype(float32) * dequant_scale`
  - Anchor box decode + per-class greedy IoU NMS -> sorted `Detection` list.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

HEADS_SCHEMA = "snn-yolov3-tiny-heads-1"


class HeadsManifestError(RuntimeError):
    """Raised when `heads.json` is malformed or packet length mismatches."""


@dataclass(frozen=True)
class HeadSpec:
    name: str
    layer_id: str
    module_name: str
    h: int
    w: int
    channels: int
    stride: int
    offset_bytes: int
    num_bytes: int
    dequant_scale: float
    anchors_px: Tuple[Tuple[float, float], ...]


@dataclass(frozen=True)
class HeadsManifest:
    schema: str
    profile: str
    input_h: int
    input_w: int
    num_classes: int
    class_names: Tuple[str, ...]
    total_packet_bytes: int
    total_beats_128b: int
    heads: Tuple[HeadSpec, ...]


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    w: float
    h: float
    stride: int
    anchor_index: int


def load_heads_manifest(path: str | Path) -> HeadsManifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema") != HEADS_SCHEMA:
        raise HeadsManifestError(f"Unsupported heads schema: {raw.get('schema')!r}")
    model = raw["model"]
    heads: List[HeadSpec] = []
    for h in raw["heads"]:
        heads.append(
            HeadSpec(
                name=str(h["name"]),
                layer_id=str(h["layer_id"]),
                module_name=str(h["module_name"]),
                h=int(h["h"]),
                w=int(h["w"]),
                channels=int(h["channels"]),
                stride=int(h["stride"]),
                offset_bytes=int(h["offset_bytes"]),
                num_bytes=int(h["bytes"]),
                dequant_scale=float(h["dequant_scale"]),
                anchors_px=tuple((float(a[0]), float(a[1])) for a in h["anchors_px"]),
            )
        )
    return HeadsManifest(
        schema=str(raw["schema"]),
        profile=str(raw["profile"]),
        input_h=int(model["input_h"]),
        input_w=int(model["input_w"]),
        num_classes=int(model["num_classes"]),
        class_names=tuple(str(c) for c in model["class_names"]),
        total_packet_bytes=int(raw["total_packet_bytes"]),
        total_beats_128b=int(raw["total_beats_128b"]),
        heads=tuple(heads),
    )


def unpack_merged_packet_to_chw_int32(packet_bytes: bytes, manifest: HeadsManifest) -> Dict[str, np.ndarray]:
    """Slice 30,720-byte merged `m_axis` packet into `{head_name: int32[C, H, W]}`."""
    if len(packet_bytes) != manifest.total_packet_bytes:
        raise HeadsManifestError(
            f"Packet byte length {len(packet_bytes)} != expected {manifest.total_packet_bytes}"
        )
    out: Dict[str, np.ndarray] = {}
    for spec in manifest.heads:
        sub = packet_bytes[spec.offset_bytes : spec.offset_bytes + spec.num_bytes]
        hwc = np.frombuffer(sub, dtype="<i4").reshape(spec.h, spec.w, spec.channels)
        out[spec.name] = np.ascontiguousarray(np.transpose(hwc, (2, 0, 1)))
    return out


def average_packets_to_chw_float(
    packets: Sequence[bytes],
    manifest: HeadsManifest,
) -> Dict[str, np.ndarray]:
    """Average T per-step `m_axis` packets (AXI `frame_mode=0` readout) into
    `{head_name: float32[C, H, W]}` in RAW integer units.

    Integer accumulation in int64 keeps the T-step average exact until the final
    float division, matching the host-side readout the network was trained with:
        float_head = (1/T) * sum_t o_t  (then scaled by dequant_scale at decode).
    """
    if len(packets) == 0:
        raise HeadsManifestError("average_packets_to_chw_float: no packets given")
    acc: Dict[str, np.ndarray] = {}
    for pkt in packets:
        chw_map = unpack_merged_packet_to_chw_int32(pkt, manifest)
        for name, chw in chw_map.items():
            if name in acc:
                acc[name] += chw.astype(np.int64)
            else:
                acc[name] = chw.astype(np.int64)
    n = float(len(packets))
    return {name: (arr / n).astype(np.float32) for name, arr in acc.items()}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def greedy_nms_per_class(candidates: Sequence[Detection], iou_thres: float) -> List[Detection]:
    """Deterministic per-class greedy IoU Non-Maximum Suppression."""
    if not candidates:
        return []
    kept: List[Detection] = []
    by_cls: Dict[int, List[Detection]] = {}
    for d in candidates:
        by_cls.setdefault(d.class_id, []).append(d)

    for cls_id in sorted(by_cls.keys()):
        group = sorted(by_cls[cls_id], key=lambda item: (-item.score, item.x1, item.y1))
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in group], dtype=np.float64)
        active = np.ones(len(group), dtype=bool)
        for i in range(len(group)):
            if not active[i]:
                continue
            kept.append(group[i])
            if i + 1 < len(group):
                rem_idx = np.where(active[i + 1 :])[0] + (i + 1)
                if rem_idx.size > 0:
                    ious = _iou_one_to_many(boxes[i], boxes[rem_idx])
                    active[rem_idx[ious > iou_thres]] = False

    kept.sort(key=lambda item: (-item.score, item.class_id, item.x1, item.y1))
    return kept


def _decode_from_chw_raw(
    chw_raw_map: Dict[str, np.ndarray],
    manifest: HeadsManifest,
    conf_thres: float,
    iou_thres: float,
) -> Tuple[List[Detection], Dict[str, np.ndarray]]:
    """Shared decode core: raw integer-unit CHW maps -> dequant -> anchors -> NMS."""
    nc = manifest.num_classes
    raw_candidates: List[Detection] = []

    for spec in manifest.heads:
        num_anc = len(spec.anchors_px)
        pred_f32 = chw_raw_map[spec.name].astype(np.float32) * np.float32(spec.dequant_scale)
        # [A * (5 + nc), H, W] -> [A, 5 + nc, H, W] -> [A, H, W, 5 + nc]
        p = pred_f32.reshape(num_anc, 5 + nc, spec.h, spec.w).transpose(0, 2, 3, 1)

        gy, gx = np.meshgrid(
            np.arange(spec.h, dtype=np.float32),
            np.arange(spec.w, dtype=np.float32),
            indexing="ij",
        )
        anc_arr = np.asarray(spec.anchors_px, dtype=np.float32)  # [A, 2]

        cx = (_sigmoid(p[..., 0]) + gx[None, :, :]) * float(spec.stride)
        cy = (_sigmoid(p[..., 1]) + gy[None, :, :]) * float(spec.stride)
        pw = np.exp(np.clip(p[..., 2], -5.0, 5.0)) * anc_arr[:, 0, None, None]
        ph = np.exp(np.clip(p[..., 3], -5.0, 5.0)) * anc_arr[:, 1, None, None]

        obj_prob = _sigmoid(p[..., 4])
        cls_probs = _sigmoid(p[..., 5:])
        cls_id = np.argmax(cls_probs, axis=-1)
        cls_prob = np.max(cls_probs, axis=-1)
        scores = obj_prob * cls_prob

        anc_idx, yy, xx = np.where(scores >= conf_thres)
        for a_i, y_i, x_i in zip(anc_idx.tolist(), yy.tolist(), xx.tolist()):
            sc = float(scores[a_i, y_i, x_i])
            cid = int(cls_id[a_i, y_i, x_i])
            c_x = float(cx[a_i, y_i, x_i])
            c_y = float(cy[a_i, y_i, x_i])
            b_w = float(pw[a_i, y_i, x_i])
            b_h = float(ph[a_i, y_i, x_i])
            x1 = max(0.0, c_x - 0.5 * b_w)
            y1 = max(0.0, c_y - 0.5 * b_h)
            x2 = min(float(manifest.input_w), c_x + 0.5 * b_w)
            y2 = min(float(manifest.input_h), c_y + 0.5 * b_h)
            raw_candidates.append(
                Detection(
                    class_id=cid,
                    class_name=manifest.class_names[cid],
                    score=sc,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    cx=c_x,
                    cy=c_y,
                    w=b_w,
                    h=b_h,
                    stride=spec.stride,
                    anchor_index=a_i,
                )
            )

    final_dets = greedy_nms_per_class(raw_candidates, iou_thres=iou_thres)
    return final_dets, chw_raw_map


def decode_merged_packet(
    packet_bytes: bytes,
    manifest: HeadsManifest,
    conf_thres: float = 0.35,
    iou_thres: float = 0.45,
) -> Tuple[List[Detection], Dict[str, np.ndarray]]:
    """Unpack merged S2MM packet, dequantize both heads, decode anchors, and apply NMS."""
    chw_int_map = unpack_merged_packet_to_chw_int32(packet_bytes, manifest)
    return _decode_from_chw_raw(chw_int_map, manifest, conf_thres, iou_thres)


def decode_averaged_packets(
    packets: Sequence[bytes],
    manifest: HeadsManifest,
    conf_thres: float = 0.35,
    iou_thres: float = 0.45,
) -> Tuple[List[Detection], Dict[str, np.ndarray]]:
    """T-step averaged static-image readout (matches training protocol):

    With AXI `frame_mode=0` the hardware emits ONE 30,720-byte packet per
    timestep. Average the T packets (exact int64 accumulation) and decode the
    mean firing-rate head outputs. This is the readout the SNN was trained
    against (`SNN(T=8) mAP50 = 42.54%`); the last-step-only packet is a 1-bit
    snapshot of that and decodes noticeably worse on static images.
    """
    chw_avg_map = average_packets_to_chw_float(packets, manifest)
    return _decode_from_chw_raw(chw_avg_map, manifest, conf_thres, iou_thres)

# -*- coding: utf-8 -*-
"""Frozen deployment preprocessing for YOLOv3-tiny SNN+CIN (uint8-hwc-stream-v1).

Contract aligned with `rtl/yolov3_tiny_snn_axi_wrapper.v` (`s_axis` 32-bit MM2S):
1. decode  : PNG/JPEG -> RGB uint8 [H, W, 3] via Pillow (no OpenCV dependency).
2. resize  : deterministic half-pixel bilinear resize in float64 to 256 x 256
             (exact identity when input is already 256 x 256), rounded and
             clipped to uint8 [0, 255].
3. packing : contiguous row-major [H=256, W=256, C=3] unsigned uint8 bytes
             (196,608 bytes = 49,152 x 32-bit little-endian AXI-DMA words).
             Unlike signed-INT8 NPU graphs, Layer 1 of `snn_cin_conv.v`
             (`IS_FIRST_LAYER=1`) directly multiplies unsigned uint8 [0..255]
             pixels with signed int8 weights (`px_s9 = {1'b0, px_u8}`).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

import numpy as np

PROFILE = "snn-cin-uint8-hwc-v1"
INPUT_H = 256
INPUT_W = 256
INPUT_C = 3
FRAME_BYTES = INPUT_H * INPUT_W * INPUT_C  # 196,608 bytes (49,152 uint32 beats)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def decode_rgb(image_path: str | Path) -> np.ndarray:
    """Decode an image file to an RGB uint8 [H, W, 3] array without cv2."""
    from PIL import Image

    with Image.open(str(image_path)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def resize_bilinear_half_pixel(src: np.ndarray, out_h: int = INPUT_H, out_w: int = INPUT_W) -> np.ndarray:
    """Deterministic half-pixel centre bilinear resize in float64 (exact identity at 256x256)."""
    a = np.asarray(src, dtype=np.float64)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"resize expects [H, W, 3] RGB input, got {a.shape}")
    in_h, in_w = a.shape[0], a.shape[1]
    if in_h == out_h and in_w == out_w:
        return a.copy()

    sy = (np.arange(out_h, dtype=np.float64) + 0.5) * (float(in_h) / float(out_h)) - 0.5
    sx = (np.arange(out_w, dtype=np.float64) + 0.5) * (float(in_w) / float(out_w)) - 0.5
    y0 = np.floor(sy).astype(np.int64)
    x0 = np.floor(sx).astype(np.int64)
    wy = (sy - y0)[:, None]
    wx = (sx - x0)[None, :]
    y0c = np.clip(y0, 0, in_h - 1)
    y1c = np.clip(y0 + 1, 0, in_h - 1)
    x0c = np.clip(x0, 0, in_w - 1)
    x1c = np.clip(x0 + 1, 0, in_w - 1)

    top = a[y0c][:, x0c] * (1.0 - wx)[..., None] + a[y0c][:, x1c] * wx[..., None]
    bot = a[y1c][:, x0c] * (1.0 - wx)[..., None] + a[y1c][:, x1c] * wx[..., None]
    return top * (1.0 - wy)[..., None] + bot * wy[..., None]


def pack_hwc_dma_bytes(u8_hwc: np.ndarray) -> Dict[str, Any]:
    """Pack [256, 256, 3] uint8 RGB image into contiguous 196,608-byte DMA stream."""
    arr = np.ascontiguousarray(u8_hwc, dtype=np.uint8)
    if arr.shape != (INPUT_H, INPUT_W, INPUT_C):
        raise ValueError(f"Expected ({INPUT_H}, {INPUT_W}, {INPUT_C}), got {arr.shape}")
    raw = arr.tobytes()
    return {
        "bytes": raw,
        "shape": [INPUT_H, INPUT_W, INPUT_C],
        "num_bytes": len(raw),
        "dma_words_32b": len(raw) // 4,
        "sha256": sha256_bytes(raw),
    }


def preprocess_image(image_path: str | Path, out_h: int = INPUT_H, out_w: int = INPUT_W) -> Dict[str, Any]:
    """Decode, resize to 256x256 uint8 RGB, and return tensor + SHA-256 provenance."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing input image: {path}")
    img_raw_bytes = path.read_bytes()
    rgb_orig = decode_rgb(path)
    resized_f64 = resize_bilinear_half_pixel(rgb_orig, out_h, out_w)
    u8_hwc = np.clip(np.rint(resized_f64), 0, 255).astype(np.uint8)

    return {
        "u8_hwc": u8_hwc,
        "orig_hw": [int(rgb_orig.shape[0]), int(rgb_orig.shape[1])],
        "image_path": str(path),
        "image_bytes": len(img_raw_bytes),
        "image_sha256": sha256_bytes(img_raw_bytes),
        "u8_tensor_sha256": sha256_bytes(u8_hwc.tobytes()),
        "u8_shape": list(u8_hwc.shape),
        "profile": PROFILE,
    }

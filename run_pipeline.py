"""
End-to-End Co-Design Pipeline for Paper Reproduction:
"An FPGA Accelerator Design of Spiking Neural Network for Energy-Efficient Object Detection"

Workflow Stages:
1. Sparse ANN Training with BatchNorm2d gamma L1 regularization on YOLOv3-tiny (ReLU, 256x256, nc=3)
2. 4-Channel Hardware-Aligned Structured Pruning + Fine-Tuning + Lossless Conv+BN Fusion (Fold-BN)
3. Scale-Aware Pseudo-Quantization (QAT + Integer Weight/Bias/V_th Conversion) & CIN Construction
4. Continuous Video Stream Inference: CIN (T=8 warmup + T=1 continuous) vs Traditional SNN-DI (T=1)
5. FPGA `.mem` Hex Two's Complement + 5-Frame `.txt` Golden Reference Export & Bit-Exact Self-Check
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from core.pruning_and_fusion import (
    apply_bn_l1_regularization,
    fuse_yolov3_tiny_bn,
    prune_yolov3_tiny,
)
from core.quantization_and_cin import (
    IntegerYOLOv3TinySNN,
    apply_qat_step_forward,
    calibrate_and_quantize_snn,
)
from export.fpga_exporter import export_fpga_artifacts, verify_fpga_exports
from models.yolov3_tiny_snn import (
    YOLOv3TinyANN,
    YOLOv3TinyLoss,
    count_parameters,
    decode_yolo_predictions,
)


# ==============================================================================
# 1. Dataset Interfaces: Real YOLO / COCO Format + Built-in Moving-Object Video
# ==============================================================================


class YOLODetectionDataset(Dataset):
    """
    Standard YOLO-format Dataset interface for real-world datasets (e.g., KITTI, BDD100K,
    UAV-DT, or custom YOLO datasets).

    Expected directory structure:
        root_dir/
            images/  (*.jpg, *.png, *.bmp — sorted alphabetically for video continuity)
            labels/  (*.txt — each line: `class_id cx_norm cy_norm w_norm h_norm`)
    """

    def __init__(self, root_dir: str, img_size: int = 256) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.img_size = img_size
        img_dir = os.path.join(root_dir, "images")
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        files: List[str] = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(img_dir, ext)))
        self.img_paths = sorted(files)
        if not self.img_paths:
            raise FileNotFoundError(f"No images found under {img_dir}")

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.img_paths[idx]
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(im_rgb, dtype=np.uint8)  # [H, W, 3] in [0..255]
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W] uint8

        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(self.root_dir, "labels", f"{stem}.txt")
        boxes: List[List[float]] = []
        if os.path.isfile(lbl_path):
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id, cx, cy, w, h = map(float, parts[:5])
                        boxes.append([0.0, cls_id, cx, cy, w, h])

        targets = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 6), dtype=torch.float32)
        return img_tensor, targets

    def get_video_clip(self, start_idx: int = 0, num_frames: int = 5) -> torch.Tensor:
        """Load consecutive frames as [num_frames, 3, H, W] uint8 tensor for CIN inference."""
        frames = [self[min(len(self) - 1, start_idx + i)][0] for i in range(num_frames)]
        return torch.stack(frames, dim=0)


class COCODetectionDataset(Dataset):
    """
    Standard COCO-JSON Dataset interface mapping selected category IDs to 0..nc-1.
    """

    def __init__(
        self,
        images_dir: str,
        ann_json_path: str,
        img_size: int = 256,
        max_classes: int = 3,
    ) -> None:
        super().__init__()
        self.images_dir = images_dir
        self.img_size = img_size
        with open(ann_json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        cats = sorted(coco.get("categories", []), key=lambda c: c["id"])[:max_classes]
        self.cat_to_cls = {c["id"]: i for i, c in enumerate(cats)}
        self.images = sorted(coco.get("images", []), key=lambda x: x["file_name"])

        self.ann_by_img: Dict[int, List[Dict[str, Any]]] = {im["id"]: [] for im in self.images}
        for ann in coco.get("annotations", []):
            if ann.get("category_id") in self.cat_to_cls and ann.get("image_id") in self.ann_by_img:
                self.ann_by_img[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        im_info = self.images[idx]
        img_path = os.path.join(self.images_dir, im_info["file_name"])
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
            im_rgb = im.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(im_rgb, dtype=np.uint8)
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        boxes: List[List[float]] = []
        for ann in self.ann_by_img.get(im_info["id"], []):
            x, y, bw, bh = ann["bbox"]
            if bw > 1 and bh > 1:
                cx = (x + 0.5 * bw) / orig_w
                cy = (y + 0.5 * bh) / orig_h
                wn = bw / orig_w
                hn = bh / orig_h
                cls_id = float(self.cat_to_cls[ann["category_id"]])
                boxes.append([0.0, cls_id, cx, cy, wn, hn])

        targets = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 6), dtype=torch.float32)
        return img_tensor, targets


class SyntheticMovingObjectVideoDataset(Dataset):
    """
    Built-in Continuous Moving-Object Video Stream Dataset (256x256 RGB uint8, nc=3).

    Generates smooth multi-frame trajectories of 3 object classes across both detection
    scales (small/medium 22~42 px for 16x16 head; large 56~96 px for 8x8 head):
      - Class 0 (Vehicle): Bright red/orange chassis with twin high-contrast headlights
      - Class 1 (Pedestrian): Cyan/green vertical silhouette with bright head/torso
      - Class 2 (Drone/Cyclist): Yellow/magenta geometric cross-frame target
    """

    def __init__(
        self,
        num_clips: int = 36,
        frames_per_clip: int = 8,
        img_size: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_clips = num_clips
        self.frames_per_clip = frames_per_clip
        self.img_size = img_size

        rng = np.random.RandomState(seed)
        self.clips_frames: List[torch.Tensor] = []
        self.clips_targets: List[List[torch.Tensor]] = []

        # Pre-generate structured road/urban background grid templates
        yy, xx = np.meshgrid(
            np.arange(img_size, dtype=np.float32),
            np.arange(img_size, dtype=np.float32),
            indexing="ij",
        )

        for _ in range(num_clips):
            bg_base = np.zeros((3, img_size, img_size), dtype=np.float32)
            # Subtle structured gradient + road lane markings (intensity 12 ~ 38)
            bg_base[0] = 14.0 + 10.0 * (yy / img_size)
            bg_base[1] = 16.0 + 12.0 * (xx / img_size)
            bg_base[2] = 20.0 + 8.0 * ((xx + yy) / (2.0 * img_size))
            lane_mask = ((yy.astype(np.int32) % 64) == 32) & ((xx.astype(np.int32) % 24) < 12)
            bg_base[:, lane_mask] = 48.0

            # Spawn 2 ~ 3 moving objects covering both 8x8 (large) and 16x16 (small) scales
            num_objs = int(rng.randint(2, 4))
            objs = []
            for obj_i in range(num_objs):
                cls_id = int((obj_i + rng.randint(0, 3)) % 3)
                is_large = (obj_i == 0)
                if is_large:
                    w_px = float(rng.randint(58, 92))
                    h_px = float(rng.randint(54, 88))
                else:
                    w_px = float(rng.randint(22, 40))
                    h_px = float(rng.randint(24, 42))

                margin_x = w_px * 0.6 + 24.0
                margin_y = h_px * 0.6 + 24.0
                cx0 = float(rng.uniform(margin_x, img_size - margin_x))
                cy0 = float(rng.uniform(margin_y, img_size - margin_y))
                vx = float(rng.choice([-3.0, -2.0, 2.0, 3.0]))
                vy = float(rng.choice([-2.5, -1.5, 1.5, 2.5]))
                objs.append((cls_id, cx0, cy0, w_px, h_px, vx, vy))

            clip_imgs: List[torch.Tensor] = []
            clip_tgts: List[torch.Tensor] = []

            for t in range(frames_per_clip):
                canvas = bg_base.copy()
                frame_boxes: List[List[float]] = []

                for cls_id, cx0, cy0, w_px, h_px, vx, vy in objs:
                    cx = np.clip(cx0 + vx * t, w_px * 0.5 + 2, img_size - w_px * 0.5 - 2)
                    cy = np.clip(cy0 + vy * t, h_px * 0.5 + 2, img_size - h_px * 0.5 - 2)
                    x1 = max(0, int(round(cx - w_px * 0.5)))
                    x2 = min(img_size, int(round(cx + w_px * 0.5)))
                    y1 = max(0, int(round(cy - h_px * 0.5)))
                    y2 = min(img_size, int(round(cy + h_px * 0.5)))

                    if cls_id == 0:
                        # Class 0 (Vehicle): Red/orange body + bright white/yellow headlights
                        canvas[0, y1:y2, x1:x2] = 225.0
                        canvas[1, y1:y2, x1:x2] = 85.0
                        canvas[2, y1:y2, x1:x2] = 35.0
                        hl_h = max(2, (y2 - y1) // 4)
                        hl_w = max(2, (x2 - x1) // 5)
                        canvas[:, y1 + 2 : y1 + 2 + hl_h, x2 - hl_w - 1 : x2 - 1] = 250.0
                        canvas[:, y2 - 2 - hl_h : y2 - 2, x2 - hl_w - 1 : x2 - 1] = 250.0
                    elif cls_id == 1:
                        # Class 1 (Pedestrian): Green/cyan silhouette + bright head region
                        canvas[0, y1:y2, x1:x2] = 35.0
                        canvas[1, y1:y2, x1:x2] = 220.0
                        canvas[2, y1:y2, x1:x2] = 185.0
                        head_y2 = y1 + max(3, (y2 - y1) // 3)
                        pad_x = max(1, (x2 - x1) // 4)
                        canvas[:, y1:head_y2, x1 + pad_x : x2 - pad_x] = 245.0
                    else:
                        # Class 2 (Drone/Cyclist): High-contrast blue/magenta frame + bright core
                        canvas[0, y1:y2, x1:x2] = 195.0
                        canvas[1, y1:y2, x1:x2] = 50.0
                        canvas[2, y1:y2, x1:x2] = 235.0
                        cy_i, cx_i = (y1 + y2) // 2, (x1 + x2) // 2
                        bar = max(2, min(x2 - x1, y2 - y1) // 5)
                        canvas[:, max(y1, cy_i - bar) : min(y2, cy_i + bar), x1:x2] = 250.0
                        canvas[:, y1:y2, max(x1, cx_i - bar) : min(x2, cx_i + bar)] = 250.0

                    frame_boxes.append(
                        [
                            0.0,
                            float(cls_id),
                            float(cx / img_size),
                            float(cy / img_size),
                            float((x2 - x1) / img_size),
                            float((y2 - y1) / img_size),
                        ]
                    )

                img_u8 = torch.from_numpy(np.clip(canvas, 0, 255).astype(np.uint8))
                clip_imgs.append(img_u8)
                clip_tgts.append(torch.tensor(frame_boxes, dtype=torch.float32))

            self.clips_frames.append(torch.stack(clip_imgs, dim=0))  # [T, 3, H, W]
            self.clips_targets.append(clip_tgts)

    def __len__(self) -> int:
        return self.num_clips * self.frames_per_clip

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        c_idx = idx // self.frames_per_clip
        f_idx = idx % self.frames_per_clip
        return self.clips_frames[c_idx][f_idx], self.clips_targets[c_idx][f_idx].clone()

    def get_video_clip(self, clip_idx: int = 0) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return a continuous video clip ([T, 3, 256, 256] uint8, per-frame targets)."""
        return self.clips_frames[clip_idx], self.clips_targets[clip_idx]


def yolo_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate images into [B, 3, H, W] and assign batch index to target column 0."""
    imgs: List[torch.Tensor] = []
    tgts: List[torch.Tensor] = []
    for b_idx, (img, tgt) in enumerate(batch):
        imgs.append(img)
        if tgt.numel() > 0:
            t_copy = tgt.clone()
            t_copy[:, 0] = float(b_idx)
            tgts.append(t_copy)
    stacked_imgs = torch.stack(imgs, dim=0)
    cat_tgts = torch.cat(tgts, dim=0) if tgts else torch.zeros((0, 6), dtype=torch.float32)
    return stacked_imgs, cat_tgts


# ==============================================================================
# 2. Training, Pruning, Fine-Tuning & QAT Orchestration Helpers
# ==============================================================================


def set_deterministic_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_ann_epochs(
    model: YOLOv3TinyANN,
    loader: DataLoader,
    criterion: YOLOv3TinyLoss,
    device: torch.device,
    epochs: int,
    lr: float = 1.5e-3,
    lambda_l1: float = 0.0,
    use_qat: bool = False,
    num_bits: int = 8,
    stage_tag: str = "Train",
) -> List[float]:
    """Train YOLOv3TinyANN with optional BN gamma L1 sparsity penalty or QAT STE."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    epoch_losses: List[float] = []

    for ep in range(1, epochs + 1):
        running_loss = 0.0
        n_batches = 0
        for imgs_u8, targets in loader:
            imgs = imgs_u8.to(device=device, dtype=torch.float32)  # [0.0, 255.0]
            targets = targets.to(device=device)

            optimizer.zero_grad()
            if use_qat:
                preds = apply_qat_step_forward(model, imgs, num_bits=num_bits)
            else:
                preds = model(imgs)

            loss = criterion(preds, targets)
            loss.backward()

            # Apply exact L1 sparsity constraint on all BatchNorm2d gamma weights
            if lambda_l1 > 0.0 and not model.is_fused:
                apply_bn_l1_regularization(model, lambda_l1=lambda_l1)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, n_batches)
        epoch_losses.append(avg_loss)
        if ep == 1 or ep == epochs or ep % max(1, epochs // 3) == 0:
            print(f"  [{stage_tag}] Epoch {ep:02d}/{epochs:02d} | Loss: {avg_loss:.4f}")

    return epoch_losses


def cosine_sim_tensors(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(1, -1)
    bf = b.detach().float().reshape(1, -1)
    return float(F.cosine_similarity(af, bf, dim=1).item())


# ==============================================================================
# 3. Main Pipeline Execution
# ==============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-End YOLOv3-tiny SNN Compression, CIN Conversion & FPGA Export Pipeline"
    )
    parser.add_argument("--yolo-data-dir", type=str, default=None, help="Optional real YOLO dataset root")
    parser.add_argument("--coco-images", type=str, default=None, help="Optional real COCO images dir")
    parser.add_argument("--coco-json", type=str, default=None, help="Optional real COCO annotations json")
    parser.add_argument("--sparse-epochs", type=int, default=12, help="Sparse ANN training epochs")
    parser.add_argument("--finetune-epochs", type=int, default=6, help="Post-pruning fine-tuning epochs")
    parser.add_argument("--qat-epochs", type=int, default=4, help="Scale-Aware Pseudo-Quantization epochs")
    parser.add_argument("--lambda-l1", type=float, default=2e-4, help="BN gamma L1 sparsity penalty")
    parser.add_argument("--prune-ratio", type=float, default=0.70, help="Target channel pruning ratio")
    parser.add_argument("--num-bits", type=int, default=8, choices=[4, 8], help="Quantization bit-width (8 or 4)")
    parser.add_argument("--warmup-steps", type=int, default=8, help="CIN Frame-0 warmup steps (T=8)")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--export-dir", type=str, default="fpga_exports", help="FPGA export output folder")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    set_deterministic_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 86)
    print(" YOLOv3-tiny SNN + CIN + FPGA Hardware Co-Design Full Pipeline")
    print("=" * 86)
    print(
        f"[Env] PyTorch {torch.__version__} | Training Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )
    print("[Env] SNN Hardware Simulation Mode: Pure 32-bit Signed Integer (CPU Bit-Exact)")

    # ------------------------------------------------------------------
    # Prepare Dataset (Real YOLO / COCO if provided, else Synthetic Video)
    # ------------------------------------------------------------------
    eval_video_frames: Optional[torch.Tensor] = None
    if args.yolo_data_dir is not None:
        print(f"\n[Data] Loading YOLO-format dataset from: {args.yolo_data_dir}")
        train_ds: Dataset = YOLODetectionDataset(args.yolo_data_dir, img_size=256)
        eval_video_frames = train_ds.get_video_clip(0, num_frames=8)  # type: ignore[attr-defined]
    elif args.coco_images is not None and args.coco_json is not None:
        print(f"\n[Data] Loading COCO-format dataset from: {args.coco_json}")
        train_ds = COCODetectionDataset(args.coco_images, args.coco_json, img_size=256, max_classes=3)
        eval_video_frames = torch.stack([train_ds[i][0] for i in range(min(8, len(train_ds)))], dim=0)
    else:
        print("\n[Data] Building Synthetic Continuous Moving-Object Video Stream Dataset (256x256, nc=3)...")
        train_ds = SyntheticMovingObjectVideoDataset(num_clips=32, frames_per_clip=8, img_size=256, seed=args.seed)
        val_ds = SyntheticMovingObjectVideoDataset(num_clips=4, frames_per_clip=8, img_size=256, seed=args.seed + 99)
        eval_video_frames, eval_video_targets = val_ds.get_video_clip(0)
        print(f"  - Train frames: {len(train_ds)} (32 continuous clips x 8 frames) | Val clip: {eval_video_frames.shape}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=yolo_collate_fn,
    )
    criterion = YOLOv3TinyLoss(nc=3, img_size=256).to(device)

    # ------------------------------------------------------------------
    # Stage 1A: Sparse ANN Training (with BN gamma L1 Regularization)
    # ------------------------------------------------------------------
    print("\n" + "-" * 86)
    print(f"[Stage 1A] Sparse ANN Training (epochs={args.sparse_epochs}, lambda_l1={args.lambda_l1})")
    print("-" * 86)
    base_model = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256).to(device)
    orig_param_count = count_parameters(base_model)
    print(f"  - Baseline YOLOv3-tiny Parameters: {orig_param_count:,} ({orig_param_count * 4 / 1024 / 1024:.2f} MB FP32)")

    train_ann_epochs(
        base_model,
        train_loader,
        criterion,
        device=device,
        epochs=args.sparse_epochs,
        lr=2e-3,
        lambda_l1=args.lambda_l1,
        stage_tag="Sparse-ANN",
    )

    # ------------------------------------------------------------------
    # Stage 1B: 4-Aligned Structured Channel Pruning + Fine-Tuning + Fold-BN
    # ------------------------------------------------------------------
    print("\n" + "-" * 86)
    print(f"[Stage 1B] Structured Channel Pruning (ratio={args.prune_ratio}, 4-Channel Aligned) & Fold-BN")
    print("-" * 86)
    pruned_model, prune_report = prune_yolov3_tiny(
        base_model, prune_ratio=args.prune_ratio, mode="global"
    )

    print(f"  {'Layer':<12} | {'Orig Ch':>8} -> {'Pruned Ch':>9} | {'Kept %':>7} | {'%4==0':>6}")
    print("  " + "-" * 54)
    for lname, st in prune_report["layer_stats"].items():
        oc, pc = st["orig_channels"], st["pruned_channels"]
        print(
            f"  {lname:<12} | {oc:>8} -> {pc:>9} | {st['kept_ratio']*100:>6.1f}% | {'PASS' if pc % 4 == 0 else 'FAIL':>6}"
        )
    cat_info = prune_report["concat_route_channels"]
    print(
        f"  [Concat Route] route_conv_2x ({cat_info['route_conv_up']}) + conv5 ({cat_info['conv5_skip']}) "
        f"-> h2_conv.in_channels = {cat_info['concat_total']} (4-aligned: {cat_info['concat_total'] % 4 == 0})"
    )

    # Post-pruning recovery fine-tuning
    train_ann_epochs(
        pruned_model,
        train_loader,
        criterion,
        device=device,
        epochs=args.finetune_epochs,
        lr=1e-3,
        lambda_l1=0.0,
        stage_tag="Pruned-FT",
    )

    # Mathematical Lossless Conv + BN Folding
    fused_model, fold_max_err = fuse_yolov3_tiny_bn(pruned_model)
    fused_param_count = count_parameters(fused_model)
    param_comp_ratio = orig_param_count / max(1, fused_param_count)
    orig_bits = orig_param_count * 32
    quant_bits = sum(
        m.weight.numel() * args.num_bits + (m.bias.numel() * 32 if m.bias is not None else 0)
        for m in fused_model.modules()
        if isinstance(m, torch.nn.Conv2d)
    )
    bit_comp_ratio = orig_bits / max(1, quant_bits)

    print(f"\n  [Compression Summary]")
    print(f"  - Unpruned ANN Parameters    : {orig_param_count:>11,}")
    print(f"  - Pruned + Fused Parameters  : {fused_param_count:>11,}")
    print(f"  - Parameter Compression Ratio: {param_comp_ratio:>10.2f}x ({prune_report['param_reduction_pct']:.2f}% pruned)")
    print(f"  - Model Footprint Compression: {bit_comp_ratio:>10.2f}x (FP32 {orig_bits/8/1024:.1f} KB -> INT{args.num_bits} {quant_bits/8/1024:.1f} KB)")
    print(f"  - Fold-BN Max Relative Error : {fold_max_err:.2e} (IEEE-754 FP32 Lossless Verified)")
    assert fold_max_err < 1e-5, f"Fold-BN relative error too large: {fold_max_err}"

    # ------------------------------------------------------------------
    # Stage 2: Scale-Aware Pseudo-Quantization (QAT + Threshold Calibration)
    # ------------------------------------------------------------------
    print("\n" + "-" * 86)
    print(f"[Stage 2] Scale-Aware Pseudo-Quantization ({args.num_bits}-bit) & Threshold Calibration")
    print("-" * 86)
    if args.qat_epochs > 0:
        train_ann_epochs(
            fused_model,
            train_loader,
            criterion,
            device=device,
            epochs=args.qat_epochs,
            lr=5e-4,
            use_qat=True,
            num_bits=args.num_bits,
            stage_tag=f"QAT-INT{args.num_bits}",
        )

    # Gather calibration images (64 frames) in [0..255] uint8
    calib_imgs = torch.stack([train_ds[i][0] for i in range(min(64, len(train_ds)))], dim=0)
    snn_model: IntegerYOLOv3TinySNN = calibrate_and_quantize_snn(
        fused_model,
        calib_images_uint8=calib_imgs,
        num_bits=args.num_bits,
        activation_percentile=99.5,
    )

    print(f"  {'HW ID':<8} | {'Module':<11} | {'Ch (In->Out)':<13} | {'Scale S_l':>10} | {'V_th (fp)':>10} | {'V_th_int':>10} | {'W_int Range':>12}")
    print("  " + "-" * 86)
    for hw_id, mod_name in IntegerYOLOv3TinySNN.LAYER_ORDER:
        lp = snn_model.layer_params[mod_name]
        w_min, w_max = int(lp.weight_int.min().item()), int(lp.weight_int.max().item())
        vth_str = f"{lp.v_th_int}" if lp.has_cin else "N/A(Head)"
        vth_fp_str = f"{lp.v_th_float:.4f}" if lp.has_cin else "N/A(Head)"
        print(
            f"  {hw_id:<8} | {mod_name:<11} | {f'{lp.in_channels}->{lp.out_channels}':<13} | "
            f"{lp.scale_s:>10.3f} | {vth_fp_str:>10} | {vth_str:>10} | {f'[{w_min}, {w_max}]':>12}"
        )

    # ------------------------------------------------------------------
    # Stage 3: Pure-Integer Video Inference: CIN (T=1) vs SNN-DI (T=1)
    # ------------------------------------------------------------------
    print("\n" + "-" * 86)
    print(f"[Stage 3] Video Stream Pure-Integer Inference: CIN (T={args.warmup_steps} warmup -> T=1) vs SNN-DI (T=1)")
    print("-" * 86)
    assert eval_video_frames is not None
    cin_stream = snn_model.infer_video_stream_cin(
        eval_video_frames, warmup_steps=args.warmup_steps, record_golden=False
    )
    di_stream = snn_model.infer_video_stream_snn_di(eval_video_frames, steps_per_frame=1)

    # Also compute ANN float reference on final frame to evaluate feature alignment
    fused_model.eval()
    with torch.no_grad():
        last_frame_f = eval_video_frames[-1:].to(device=device, dtype=torch.float32)
        ann_h1, ann_h2 = fused_model(last_frame_f)

    cin_h1_int, cin_h2_int = cin_stream["frame_outputs"][-1]
    di_h1_int, di_h2_int = di_stream["frame_outputs"][-1]
    cin_h1_fp, cin_h2_fp = snn_model.dequantize_head_outputs(cin_h1_int, cin_h2_int)
    di_h1_fp, di_h2_fp = snn_model.dequantize_head_outputs(di_h1_int, di_h2_int)

    cin_rates = cin_stream["avg_single_step_rates"]
    di_rates = di_stream["avg_single_step_rates"]

    print(f"  {'Spiking Layer':<14} | {'CIN (T=1) Firing Rate':>22} | {'SNN-DI (T=1) Firing Rate':>25} | {'Delta (CIN - DI)':>17}")
    print("  " + "-" * 84)
    for _, mod_name in IntegerYOLOv3TinySNN.LAYER_ORDER:
        if mod_name in cin_rates:
            rc = cin_rates[mod_name] * 100.0
            rd = di_rates[mod_name] * 100.0
            print(f"  {mod_name:<14} | {rc:>21.2f}% | {rd:>24.2f}% | {rc - rd:>+16.2f}%")

    mean_cin_rate = sum(cin_rates.values()) / len(cin_rates) * 100.0
    mean_di_rate = sum(di_rates.values()) / len(di_rates) * 100.0
    cos_cin_h1 = cosine_sim_tensors(cin_h1_fp, ann_h1.cpu())
    cos_cin_h2 = cosine_sim_tensors(cin_h2_fp, ann_h2.cpu())
    cos_di_h1 = cosine_sim_tensors(di_h1_fp, ann_h1.cpu())
    cos_di_h2 = cosine_sim_tensors(di_h2_fp, ann_h2.cpu())

    dets_cin = decode_yolo_predictions((cin_h1_fp, cin_h2_fp), nc=3, img_size=256, conf_thresh=0.25)[0]
    print("  " + "-" * 84)
    print(f"  - Mean Layer Firing Rate     : CIN (T=1) = {mean_cin_rate:.2f}%  vs  SNN-DI (T=1) = {mean_di_rate:.2f}%")
    print(f"  - Head-1 (8x8)  CosSim w/ ANN: CIN (T=1) = {cos_cin_h1:.4f}   vs  SNN-DI (T=1) = {cos_di_h1:.4f}")
    print(f"  - Head-2 (16x16) CosSim w/ ANN: CIN (T=1) = {cos_cin_h2:.4f}   vs  SNN-DI (T=1) = {cos_di_h2:.4f}")
    print(f"  - Decoded Detections (Frame-End CIN T=1): {len(dets_cin)} active bounding boxes")

    # ------------------------------------------------------------------
    # Stage 4: Export FPGA `.mem` & 5-Frame `.txt` Golden Vectors + Self-Check
    # ------------------------------------------------------------------
    print("\n" + "-" * 86)
    print(f"[Stage 4] Exporting FPGA `.mem` Weights/Biases & 5-Frame Golden Vectors -> `{args.export_dir}/`")
    print("-" * 86)
    export_summary = export_fpga_artifacts(
        snn_model,
        video_frames_5_uint8=eval_video_frames[:5],
        export_dir=args.export_dir,
        warmup_steps=args.warmup_steps,
    )
    verify_summary = verify_fpga_exports(snn_model, export_dir=args.export_dir)

    print(f"  - Export Directory           : {export_summary['export_dir']}")
    print(f"  - Generated `.mem` ROM Files : {export_summary['num_mem_files']} files (Total On-Chip ROM: {export_summary['total_rom_kb']} KB)")
    print(f"  - Hardware Config JSON       : {export_summary['hardware_config_path']}")
    print(f"  - Golden Vectors Manifest    : {export_summary['golden_manifest_path']}")
    print(
        f"  - Round-Trip Self-Check      : "
        f"4-Channel Alignment={'PASS' if verify_summary['channel_4_alignment_passed'] else 'FAIL'} | "
        f".mem Bit-Exact={'PASS' if verify_summary['mem_bit_exact_passed'] else 'FAIL'} | "
        f"5-Frame RTL Golden Replay={'PASS' if verify_summary['golden_5_frames_bit_exact_passed'] else 'FAIL'}"
    )
    print("=" * 86)
    print(f" ALL PIPELINE STAGES SUCCEEDED IN {time.time() - t_start:.2f}s!")
    print("=" * 86)


if __name__ == "__main__":
    main()

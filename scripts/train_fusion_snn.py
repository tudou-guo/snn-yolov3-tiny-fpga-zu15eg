#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fusion pipeline: pretrained weights + QCFS rate-aware pre-adaptation + DirectCIN QAT.

Combines the strengths validated across all our experiments:
  Phase 0 (done upstream): wide Darknet-pretrained model (59.25%) pruned to the
         FPGA-fixed channels with bit-exact weight inheritance, ReLU fine-tuned
         to 47.27% (checkpoints/stage1c_fixed_voc3.pt).
  Phase 1: QCFS(steps=T) bounded-rate fine-tune of the pruned model. The old
         pipeline's hidden weapon: 85 epochs of QCFS made activations natively
         match the T-level rate code (its 30.85% came from HERE). We keep the
         mechanism but start from inherited weights instead of random init.
  Phase 2: DirectCIN QAT with analytic V_th init (P50 lambda), STE spiking
         dynamics, and T-step AVERAGED head readout (replacing the old
         last-step-only readout), ending in a bit-exact integer export.

Hardware locks respected: FIXED_HW_CHANNELS / MDBL order / 8-bit / int32 / T=8.
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.pruning_and_fusion import fuse_yolov3_tiny_bn
from core.quantization_and_cin import (
    IntegerYOLOv3TinySNN,
    calibrate_and_quantize_snn,
    pseudo_quantize_weight_bias,
)
from models.yolov3_tiny_snn import PRUNABLE_LAYER_NAMES, YOLOv3TinyANN
from scripts.train_voc3_and_export import (
    BalancedCIoUYOLOLoss,
    FIXED_HW_CHANNELS,
    check_cpu_gpu_bit_exact,
    evaluate_snn_static_map50,
    sample_augmented_batch,
)
from scripts.train_direct_cin_snn import DirectCINNet, eval_direct_cin

CIN_LAYER_NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7",
                   "conv8", "h1_conv", "route_conv", "h2_conv")


class QCFSAct(nn.Module):
    """Quantization-Clip-Floor-Shift bounded [0,1] activation with STE (steps=T)."""

    def __init__(self, steps: int = 8) -> None:
        super().__init__()
        self.steps = int(steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clip = x.clamp(0.0, 1.0)
        x_q = (torch.floor(x * self.steps + 0.5) / float(self.steps)).clamp(0.0, 1.0)
        return x_q.detach() + (x_clip - x_clip.detach())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-ckpt", default=str(ROOT / "checkpoints" / "stage1c_fixed_voc3.pt"))
    ap.add_argument("--qcfs-ckpt", default="",
                    help="skip Phase 1 and load an already QCFS-trained (unfused) state_dict from this path")
    ap.add_argument("--qcfs-epochs", type=int, default=75)
    ap.add_argument("--cin-epochs", type=int, default=18)
    ap.add_argument("--qcfs-batch", type=int, default=64)
    ap.add_argument("--cin-batch", type=int, default=32)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "fusion_snn_v3.pt"))
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Fusion] device={device} | T={args.T} | qcfs={args.qcfs_epochs}ep -> cin={args.cin_epochs}ep", flush=True)

    data = torch.load(str(ROOT / "data_voc3_cache" / "voc3_car_person_bicycle_256_v2.pt"),
                      map_location="cpu", weights_only=False)
    train_imgs, train_labels = data["train"]["images_u8"], data["train"]["labels"]
    val_imgs, val_labels = data["val"]["images_u8"], data["val"]["labels"]
    anchors = data["anchors"]

    # ------------------------------------------------ Phase 0: load pruned ANN
    ck = torch.load(args.ann_ckpt, map_location="cpu", weights_only=False)
    model = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256, channel_cfg=FIXED_HW_CHANNELS, fused=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    print(f"[Phase 0] pruned ANN loaded (was mAP50={ck['val_map50']*100:.2f}%)", flush=True)

    criterion = BalancedCIoUYOLOLoss(nc=3, img_size=256, anchors=anchors).to(device)

    # -------------------------------------------- Phase 1: QCFS pre-adaptation
    if args.qcfs_ckpt:
        # Resume path: load an already QCFS-adapted unfused model and skip Phase 1.
        ck_q = torch.load(args.qcfs_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_q["state_dict"])
        model.to(device)
        print(f"[Phase 1] SKIPPED -> loaded QCFS checkpoint {args.qcfs_ckpt} "
              f"(QCFS-ANN mAP50 was {(ck_q.get('qcfs_map50') or 0.0)*100:.2f}%)", flush=True)
    else:
        for name in PRUNABLE_LAYER_NAMES:
            getattr(model, name).act = QCFSAct(steps=args.T).to(device)
        # head bias prior so objectness/class logits start in a sane sigmoid region
        with torch.no_grad():
            for head_conv in (model.h1_out, model.h2_out):
                b_view = head_conv.bias.view(3, 8)
                b_view[:, 4] = -4.2
                b_view[:, 5:] = -1.5

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.qcfs_epochs, eta_min=5e-5)
    n_train = len(train_imgs)

    best_qcfs_state: Optional[Dict[str, Any]] = None
    best_qcfs_map: Optional[float] = None
    if not args.qcfs_ckpt:
        for ep in range(1, args.qcfs_epochs + 1):
            model.train()
            perm = list(range(n_train)); random.shuffle(perm)
            ep_loss, n_steps = 0.0, 0
            # Match the ORIGINAL validated pipeline's augmentation schedule exactly:
            # augmentation ON until the last 10 epochs; mosaic 0.45 until the last 20.
            use_aug = ep <= max(1, args.qcfs_epochs - 10)
            mos_p = 0.45 if ep <= max(1, args.qcfs_epochs - 20) else 0.0
            for st in range(0, n_train, args.qcfs_batch):
                bi = perm[st : st + args.qcfs_batch]
                xb, yb = sample_augmented_batch(train_imgs, train_labels, bi, device,
                                                augment=use_aug, mosaic_prob=mos_p)
                opt.zero_grad(set_to_none=True)
                preds = model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                opt.step()
                ep_loss += float(loss.item()); n_steps += 1
            sched.step()

            # QCFS ANN eval (bounded activations) as the trend gate
            model.eval()
            from scripts.train_voc3_and_export import evaluate_ann_map50
            ap = evaluate_ann_map50(model, val_imgs, val_labels, device, anchors, max_samples=512)
            print(f"[Phase1-QCFS ep {ep:02d}/{args.qcfs_epochs}] loss={ep_loss/max(1,n_steps):.4f} | "
                  f"QCFS-ANN mAP50={ap['mAP50']*100:.2f}%", flush=True)
            if ap["mAP50"] > (best_qcfs_map if best_qcfs_map is not None else -1.0):
                best_qcfs_map = ap["mAP50"]
                best_qcfs_state = copy.deepcopy(model.state_dict())

            # PROGRESSIVE TREND GATES on the RUNNING PEAK (val mAP oscillates +-3pt;
            # a single-epoch dip must not kill a healthy run). Gates stay below the
            # original random-init trajectory since we start from inherited weights.
            gate = {20: 0.30, 40: 0.36, 60: 0.38}.get(ep)
            if gate is not None and (best_qcfs_map or 0.0) < gate:
                print(f"[ABORT] Phase1 QCFS-ANN peak {best_qcfs_map*100:.2f}% < {gate*100:.0f}% gate at ep{ep} "
                      f"-> below the validated trajectory; stopping to avoid wasted time.", flush=True)
                if best_qcfs_state is not None:
                    model.load_state_dict(best_qcfs_state)
                torch.save({"state_dict": model.cpu().state_dict(), "anchors": anchors,
                            "abort": f"qcfs_peak_below_{int(gate*100)}_at_ep{ep}",
                            "qcfs_map50": best_qcfs_map}, args.out)
                return 1

        if best_qcfs_state is not None:
            model.load_state_dict(best_qcfs_state)

    # ------------------------------------------ Phase 2: DirectCIN QAT
    fused, fold_err = fuse_yolov3_tiny_bn(model)
    print(f"[Phase 2] BN folded (rel-err {fold_err:.1e}); initializing V_th from P50 calibration", flush=True)
    snn_init = calibrate_and_quantize_snn(fused, train_imgs[:128], num_bits=8, activation_percentile=50.0)
    init_vth = {n: snn_init.layer_params[n].v_th_float for n in CIN_LAYER_NAMES}
    print("[init V_th] " + ", ".join(f"{k}={v:.3f}" for k, v in init_vth.items()), flush=True)

    net = DirectCINNet(fused, init_vth, T=args.T).to(device)
    del fused

    ap0 = eval_direct_cin(net, val_imgs, val_labels, device, anchors, max_samples=256)
    print(f"[Phase2-CIN ep 0] zero-shot SNN(T={args.T}) mAP50 = {ap0['mAP50']*100:.2f}%", flush=True)

    conv_params = [p for n, p in net.named_parameters() if not n.startswith("log_vth")]
    vth_params = [p for n, p in net.named_parameters() if n.startswith("log_vth")]
    opt2 = torch.optim.AdamW(
        [{"params": conv_params, "lr": 3e-4, "weight_decay": 1e-4},
         {"params": vth_params, "lr": 2e-3, "weight_decay": 0.0}]
    )
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.cin_epochs, eta_min=1.5e-5)

    best_map = -1.0
    best_state: Optional[Dict[str, Any]] = None
    for ep in range(1, args.cin_epochs + 1):
        net.train()
        perm = list(range(n_train)); random.shuffle(perm)
        ep_loss, n_steps = 0.0, 0
        use_aug = ep <= max(1, args.cin_epochs - 3)
        for st in range(0, n_train, args.cin_batch):
            bi = perm[st : st + args.cin_batch]
            xb, yb = sample_augmented_batch(train_imgs, train_labels, bi, device,
                                            augment=use_aug, mosaic_prob=(0.2 if use_aug else 0.0))
            opt2.zero_grad(set_to_none=True)
            o1, o2 = net(xb)
            loss = criterion((o1, o2), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=8.0)
            opt2.step()
            ep_loss += float(loss.item()); n_steps += 1
        sched2.step()

        ap = eval_direct_cin(net, val_imgs, val_labels, device, anchors, max_samples=len(val_imgs))
        print(f"[Phase2-CIN ep {ep:02d}/{args.cin_epochs}] loss={ep_loss/max(1,n_steps):.4f} | "
              f"SNN(T={args.T}) mAP50={ap['mAP50']*100:.2f}% "
              f"(car={ap['car']*100:.1f}%, person={ap['person']*100:.1f}%, bicycle={ap['bicycle']*100:.1f}%)",
              flush=True)
        if ap["mAP50"] > best_map:
            best_map = ap["mAP50"]
            best_state = copy.deepcopy(net.state_dict())

        # TREND GATE: by ep6 must exceed 20% (old QCFS baseline trajectory)
        if ep == 6 and ap["mAP50"] < 0.20:
            print("[ABORT] Phase2 SNN < 20% at ep6 -> below the old pipeline's trajectory; stopping.", flush=True)
            if best_state is not None:
                net.load_state_dict(best_state)
            snn_final = net.export_integer_snn()
            torch.save({"state_dict": net.cpu().state_dict(), "channel_cfg": FIXED_HW_CHANNELS,
                        "anchors": anchors, "T": args.T, "val_map50": best_map,
                        "abort": "cin_below_20_at_ep6"}, args.out)
            print(f"[ABORT-SAVE] best so far = {best_map*100:.2f}% -> {args.out}", flush=True)
            return 1

    if best_state is not None:
        net.load_state_dict(best_state)
    snn_final = net.export_integer_snn()
    ap_final, rates = evaluate_snn_static_map50(
        snn_final, val_imgs, val_labels, device, anchors, steps=args.T, max_samples=len(val_imgs)
    )
    r = ", ".join(f"{k}={v*100:.0f}%" for k, v in rates.items())
    print(f"\n[FINAL] SNN(T={args.T}) mAP50 = {ap_final['mAP50']*100:.2f}% | rates: {r}", flush=True)
    mfr = check_cpu_gpu_bit_exact(snn_final, val_imgs[:4], device, steps=args.T)
    print(f"[bit-exact] CPU int32 vs GPU: OK | mean firing rate = {mfr*100:.2f}%", flush=True)

    torch.save({"state_dict": net.cpu().state_dict(), "channel_cfg": FIXED_HW_CHANNELS,
                "anchors": anchors, "T": args.T, "val_map50": ap_final["mAP50"]},
               args.out)
    print(f"[save] {args.out} | total {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

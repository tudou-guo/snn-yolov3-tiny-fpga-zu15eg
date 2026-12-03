#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct-CIN QAT v2: train the pure-integer T=8 CIN SNN with surrogate gradients.

Starts from the ReLU fine-tuned Fixed-Channel ANN (Stage 1c, mAP50 ~47%), folds
BN, initializes V_th from the analytic conversion (lambda_l / lambda_{l-1}) and
then trains DIRECTLY on the T-step spiking dynamics:

  forward (per timestep t = 1..T):
      cur_acc = Conv2d(spike_in, fake_quant(W)) + fake_quant(b)     [STE 8-bit]
      V_mem   = V_mem + cur_acc
      spike   = TriangleSTE(V_mem >= V_th)                           [0/1]
      V_mem  -= spike * V_th                                          (subtractive)
  head readout:
      out = (1/T) * sum_t Conv2d(spike_head_in, Wq, bq)
  loss: same BalancedCIoU on the T-averaged head outputs.

Why this design (evidence from our conversion-failure analysis):
  - Paper Eq.4: r = a - (V_T - V_0)/(T*V_th): at T=8 the conversion bias is
    ~25x the paper's T=200 case and compounds layer-by-layer (conv1 8.6% ->
    conv4 >130% rel err). Post-hoc calibration cannot fix this; the network
    must LEARN to detect under T=8 spiking noise.
  - The old QCFS pipeline already proved direct training reaches 20-30% but was
    handicapped by (i) no pretrained/finetuned weights, (ii) no lambda-based V_th
    init, (iii) QCFS clamp killing gradients, (iv) single-step head readout.
    This script fixes all four while keeping its direct-training core.

HARDWARE LOCKS respected: FIXED_HW_CHANNELS, MDBL order, 8-bit weights, int32
bias/V_th, subtractive CIN, warmup=8.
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
    QuantizedLayerParams,
    calibrate_and_quantize_snn,
    pseudo_quantize_weight_bias,
)
from models.yolov3_tiny_snn import PRUNABLE_LAYER_NAMES, YOLOv3TinyANN
from scripts.train_voc3_and_export import (
    BalancedCIoUYOLOLoss,
    FIXED_HW_CHANNELS,
    check_cpu_gpu_bit_exact,
    compute_voc_ap50,
    decode_and_nms_single,
    evaluate_snn_static_map50,
    sample_augmented_batch,
)

CIN_LAYER_NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7",
                   "conv8", "h1_conv", "route_conv", "h2_conv")
LAYER_ORDER = ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7",
               "conv8", "h1_conv", "h1_out", "route_conv", "h2_conv", "h2_out")


class _SpikeSTE(torch.autograd.Function):
    """Heaviside forward + triangle surrogate backward wrt (v, vth)."""

    @staticmethod
    def forward(ctx: Any, v: torch.Tensor, vth: torch.Tensor) -> torch.Tensor:
        u = v / vth.clamp(min=1e-8)
        ctx.save_for_backward(u, vth)
        return (v >= vth).to(v.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u, vth = ctx.saved_tensors
        surr = (1.0 - (u - 1.0).abs()).clamp(min=0.0)  # triangle, support u in [0, 2]
        g = grad_out * surr
        return g / vth.clamp(min=1e-8), (-(g * u) / (vth * vth).clamp(min=1e-16)).sum().view_as(vth)


class DirectCINNet(nn.Module):
    """Differentiable T-step integer CIN SNN matching IntegerYOLOv3TinySNN exactly
    at eval time (weights baked) while remaining trainable via STE surrogates."""

    def __init__(self, fused_model: YOLOv3TinyANN, init_vth: Dict[str, float], T: int = 8) -> None:
        super().__init__()
        assert fused_model.is_fused
        self.nc = fused_model.nc
        self.img_size = fused_model.img_size
        self.T = int(T)
        self.channel_cfg = copy.deepcopy(fused_model.channel_cfg)

        self.convs = nn.ModuleDict()
        self.log_vth = nn.ParameterDict()
        for name in LAYER_ORDER:
            conv = getattr(fused_model, name) if name in ("h1_out", "h2_out") else getattr(fused_model, name).conv
            self.convs[name] = copy.deepcopy(conv)
            if name in CIN_LAYER_NAMES:
                # learn in log-space, init from analytic conversion lambda_l / lambda_{l-1}
                self.log_vth[name] = nn.Parameter(torch.tensor(float(np.log(max(init_vth[name], 1e-3)))))

    def vth(self, name: str) -> torch.Tensor:
        return torch.exp(self.log_vth[name]).clamp(0.05, 64.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: float images [B,3,256,256] in [0,255]. Returns T-averaged head outputs."""
        T = self.T
        q_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        vth_cache: Dict[str, torch.Tensor] = {}
        for name in LAYER_ORDER:
            wq, bq, _ = pseudo_quantize_weight_bias(self.convs[name].weight, self.convs[name].bias, num_bits=8)
            q_cache[name] = (wq, bq)
            if name in CIN_LAYER_NAMES:
                vth_cache[name] = self.vth(name)

        vmem: Dict[str, torch.Tensor] = {}

        def cin(name: str, inp: torch.Tensor) -> torch.Tensor:
            conv = self.convs[name]
            wq, bq = q_cache[name]
            acc = F.conv2d(inp, wq, bq, stride=conv.stride, padding=conv.padding)
            vm = vmem.get(name)
            v = acc if vm is None else (vm + acc)
            spk = _SpikeSTE.apply(v, vth_cache[name])
            # exact forward V_mem update (subtractive soft reset); detach the reset
            # path so gradients flow through acc only (standard BPTT simplification)
            vmem[name] = v - spk.detach() * vth_cache[name]
            return spk

        h1_sum: Optional[torch.Tensor] = None
        h2_sum: Optional[torch.Tensor] = None

        for _ in range(T):
            s1 = cin("conv1", x)
            p1 = F.max_pool2d(s1, 2, 2)
            s2 = cin("conv2", p1)
            p2 = F.max_pool2d(s2, 2, 2)
            s3 = cin("conv3", p2)
            p3 = F.max_pool2d(s3, 2, 2)
            s4 = cin("conv4", p3)
            p4 = F.max_pool2d(s4, 2, 2)
            s5 = cin("conv5", p4)
            p5 = F.max_pool2d(s5, 2, 2)
            s6 = cin("conv6", p5)
            p6 = F.max_pool2d(F.pad(s6, (0, 1, 0, 1)), 2, 1)
            s7 = cin("conv7", p6)
            s8 = cin("conv8", s7)

            s9 = cin("h1_conv", s8)
            wq, bq = q_cache["h1_out"]
            o1 = F.conv2d(s9, wq, bq)
            h1_sum = o1 if h1_sum is None else h1_sum + o1

            sr = cin("route_conv", s8)
            up = sr.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            cat = torch.cat([up, s5], dim=1)
            s12 = cin("h2_conv", cat)
            wq2, bq2 = q_cache["h2_out"]
            o2 = F.conv2d(s12, wq2, bq2)
            h2_sum = o2 if h2_sum is None else h2_sum + o2

        # T-average; the (1/T) matches the host-side readout in hardware mode-0
        return h1_sum / T, h2_sum / T

    @torch.no_grad()
    def export_integer_snn(self) -> IntegerYOLOv3TinySNN:
        """Export an exact IntegerYOLOv3TinySNN (deployed weights == trained)."""
        quant_params: Dict[str, QuantizedLayerParams] = {}
        hw_ids = dict(zip(LAYER_ORDER, [f"layer{i+1}" for i in range(13)]))
        for name in LAYER_ORDER:
            conv = self.convs[name]
            has_cin = name in CIN_LAYER_NAMES
            w_fp = conv.weight.detach().cpu().float()
            b_fp = conv.bias.detach().cpu().float()
            max_w = float(w_fp.abs().max().clamp(min=1e-6).item())
            scale_s = float(127.0 / max_w)
            w_int = torch.clamp(torch.round(w_fp * scale_s), -127, 127).to(torch.int32)
            if has_cin:
                vth_fp = float(torch.exp(self.log_vth[name].detach().cpu()).clamp(0.05, 64.0).item())
                vth_int = max(1, int(round(vth_fp * scale_s)))
                # integer head dequant scale: lambda_prev / S_head, where the head
                # input firing rate r maps back to float activation a = r * V_th(head)
                lam_prev = vth_fp
                deq = float(lam_prev / scale_s)
                act_lambda = vth_fp
            else:
                # heads: previous layer's lambda
                prev = "h1_conv" if name == "h1_out" else "h2_conv"
                lam_prev = float(torch.exp(self.log_vth[prev].detach().cpu()).clamp(0.05, 64.0).item())
                vth_fp = 0.0
                vth_int = 0
                deq = float(lam_prev / scale_s)
                act_lambda = 1.0
            b_int = torch.clamp(torch.round(b_fp * scale_s).to(torch.int64), -(1 << 31), (1 << 31) - 1).to(torch.int32)

            quant_params[name] = QuantizedLayerParams(
                hw_layer_id=hw_ids[name],
                module_name=name,
                in_channels=conv.in_channels,
                out_channels=conv.out_channels,
                kernel_size=conv.kernel_size[0],
                stride=conv.stride[0],
                padding=conv.padding[0],
                has_cin=has_cin,
                num_bits=8,
                scale_s=scale_s,
                v_th_float=vth_fp,
                v_th_int=vth_int,
                act_lambda=act_lambda,
                dequant_out_scale=deq,
                weight_int=w_int,
                bias_int=b_int,
            )
        return IntegerYOLOv3TinySNN(
            layer_params=quant_params,
            nc=self.nc,
            num_anchors=3,
            img_size=self.img_size,
            channel_cfg=self.channel_cfg,
        )


@torch.no_grad()
def eval_direct_cin(
    net: DirectCINNet,
    val_imgs_u8: torch.Tensor,
    val_labels: List[torch.Tensor],
    device: torch.device,
    anchors,
    max_samples: int,
) -> Dict[str, Any]:
    """Exact-hardware evaluation: export integer SNN then run static protocol."""
    snn = net.export_integer_snn()
    net.train()  # preserve training-mode BN-free state (fused model has no BN)
    ap, rates = evaluate_snn_static_map50(
        snn, val_imgs_u8, val_labels, device, anchors, steps=net.T, max_samples=max_samples
    )
    return ap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-ckpt", default=str(ROOT / "checkpoints" / "stage1c_fixed_voc3.pt"))
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--vth-lr", type=float, default=1e-3)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "direct_cin_v2.pt"))
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(str(ROOT / "data_voc3_cache" / "voc3_car_person_bicycle_256_v2.pt"),
                      map_location="cpu", weights_only=False)
    train_imgs, train_labels = data["train"]["images_u8"], data["train"]["labels"]
    val_imgs, val_labels = data["val"]["images_u8"], data["val"]["labels"]
    anchors = data["anchors"]

    # 1) load ReLU finetuned ANN, fold BN
    ck = torch.load(args.ann_ckpt, map_location="cpu", weights_only=False)
    ann = YOLOv3TinyANN(nc=3, num_anchors=3, img_size=256, channel_cfg=FIXED_HW_CHANNELS, fused=False)
    ann.load_state_dict(ck["state_dict"])
    ann.to(device).eval()
    fused, fold_err = fuse_yolov3_tiny_bn(ann)
    print(f"[load] ANN ckpt mAP50={ck['val_map50']*100:.2f}% | fold rel-err {fold_err:.1e}", flush=True)

    # 2) analytic V_th init from percentile calibration (P50 keeps rates healthy at low T)
    snn_init = calibrate_and_quantize_snn(fused, train_imgs[:128], num_bits=8, activation_percentile=50.0)
    init_vth = {n: snn_init.layer_params[n].v_th_float for n in CIN_LAYER_NAMES}
    print("[init V_th] " + ", ".join(f"{k}={v:.3f}" for k, v in init_vth.items()), flush=True)

    # 3) build trainable CIN net
    net = DirectCINNet(fused, init_vth, T=args.T).to(device)
    del fused, ann

    criterion = BalancedCIoUYOLOLoss(nc=3, img_size=256, anchors=anchors).to(device)
    conv_params = [p for n, p in net.named_parameters() if not n.startswith("log_vth")]
    vth_params = [p for n, p in net.named_parameters() if n.startswith("log_vth")]
    opt = torch.optim.AdamW(
        [{"params": conv_params, "lr": args.lr, "weight_decay": 1e-4},
         {"params": vth_params, "lr": args.vth_lr, "weight_decay": 0.0}]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    n_train = len(train_imgs)
    best_map = -1.0
    best_state: Optional[Dict[str, Any]] = None

    # quick zero-shot check
    ap0 = eval_direct_cin(net, val_imgs, val_labels, device, anchors, max_samples=256)
    print(f"[CIN-QAT ep 0] zero-shot SNN(T={args.T}) mAP50 = {ap0['mAP50']*100:.2f}%", flush=True)

    for ep in range(1, args.epochs + 1):
        net.train()
        perm = list(range(n_train)); random.shuffle(perm)
        ep_loss, n_steps = 0.0, 0
        use_aug = ep <= max(1, args.epochs - 2)
        for st in range(0, n_train, args.batch_size):
            bi = perm[st : st + args.batch_size]
            xb, yb = sample_augmented_batch(train_imgs, train_labels, bi, device,
                                            augment=use_aug, mosaic_prob=(0.25 if use_aug else 0.0))
            opt.zero_grad(set_to_none=True)
            o1, o2 = net(xb)
            loss = criterion((o1, o2), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=8.0)
            opt.step()
            ep_loss += float(loss.item()); n_steps += 1
        sched.step()

        ap = eval_direct_cin(net, val_imgs, val_labels, device, anchors, max_samples=len(val_imgs))
        print(
            f"[CIN-QAT ep {ep}/{args.epochs}] loss={ep_loss/max(1,n_steps):.4f} | "
            f"SNN(T={args.T}) mAP50={ap['mAP50']*100:.2f}% "
            f"(car={ap['car']*100:.1f}%, person={ap['person']*100:.1f}%, bicycle={ap['bicycle']*100:.1f}%)",
            flush=True,
        )
        if ap["mAP50"] > best_map:
            best_map = ap["mAP50"]
            best_state = copy.deepcopy(net.state_dict())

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

    torch.save(
        {
            "state_dict": net.cpu().state_dict(),
            "channel_cfg": FIXED_HW_CHANNELS,
            "anchors": anchors,
            "T": args.T,
            "val_map50": ap_final["mAP50"],
            "init_vth": init_vth,
        },
        args.out,
    )
    print(f"[save] {args.out} | total {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

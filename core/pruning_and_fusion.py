"""
Channel Pruning (with 4-Channel Hardware Alignment) & Lossless Conv+BN Fusion (Fold-BN).

Implements Stage 1 of the algorithm-hardware co-design pipeline:
1. L1 sparsity gradient penalty on BatchNorm2d scaling factors (gamma).
2. Structured physical channel pruning aligned to multiples of 4 (>= 4 channels)
   for systolic/parallel PE array divisibility on FPGA, including exact Concat
   channel index remapping between route_conv (2x upsampled) and conv5.
3. Mathematically lossless Conv2d + BatchNorm2d folding into a single biased Conv2d.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple
import torch
import torch.nn as nn

from models.yolov3_tiny_snn import (
    ConvBNReLU,
    PRUNABLE_LAYER_NAMES,
    YOLOv3TinyANN,
    count_parameters,
)


def apply_bn_l1_regularization(model: nn.Module, lambda_l1: float = 1e-4) -> None:
    """
    Apply sub-gradient L1 sparsity penalty to all BatchNorm2d gamma weights
    immediately after loss.backward() and prior to optimizer.step().

    Exact update rule required:
        m.weight.grad.data.add_(lambda_l1 * torch.sign(m.weight.data))
    """
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and m.weight is not None and m.weight.grad is not None:
            m.weight.grad.data.add_(lambda_l1 * torch.sign(m.weight.data))


def align_channel_count_to_4(raw_keep: int, max_channels: int, min_channels: int = 4) -> int:
    """
    Force kept channel count to be an exact integer multiple of 4 (minimum 4),
    guaranteeing full utilization and divisibility on 4-way parallel FPGA arrays.
    """
    if max_channels < min_channels or max_channels % 4 != 0:
        raise ValueError(
            f"Original max_channels ({max_channels}) must be >= {min_channels} and divisible by 4."
        )
    # Round to nearest multiple of 4, then clamp to [4, max_channels]
    aligned = int(round(raw_keep / 4.0)) * 4
    aligned = max(min_channels, min(max_channels, aligned))
    assert aligned >= 4 and aligned % 4 == 0, f"Hardware alignment violated: {aligned}"
    return aligned


def _slice_conv_bn_block(
    src_block: ConvBNReLU,
    dst_block: ConvBNReLU,
    in_keep_idx: torch.Tensor,
    out_keep_idx: torch.Tensor,
) -> None:
    """Physically slice Conv2d + BatchNorm2d parameters along kept channel indices."""
    if src_block.bn is None or dst_block.bn is None:
        raise RuntimeError("Structured pruning expects unfused ConvBNReLU blocks with BatchNorm2d.")

    with torch.no_grad():
        # Conv2d weight shape: [out_channels, in_channels, kH, kW]
        w_sliced = src_block.conv.weight.data.index_select(0, out_keep_idx).index_select(1, in_keep_idx)
        dst_block.conv.weight.data.copy_(w_sliced)
        if src_block.conv.bias is not None and dst_block.conv.bias is not None:
            dst_block.conv.bias.data.copy_(src_block.conv.bias.data.index_select(0, out_keep_idx))

        # BatchNorm2d parameters & running statistics
        dst_block.bn.weight.data.copy_(src_block.bn.weight.data.index_select(0, out_keep_idx))
        dst_block.bn.bias.data.copy_(src_block.bn.bias.data.index_select(0, out_keep_idx))
        dst_block.bn.running_mean.copy_(src_block.bn.running_mean.index_select(0, out_keep_idx))
        dst_block.bn.running_var.copy_(src_block.bn.running_var.index_select(0, out_keep_idx))
        dst_block.bn.num_batches_tracked.copy_(src_block.bn.num_batches_tracked)


def prune_yolov3_tiny(
    model: YOLOv3TinyANN,
    prune_ratio: float = 0.65,
    mode: str = "global",
) -> Tuple[YOLOv3TinyANN, Dict[str, Any]]:
    """
    Perform structured physical channel pruning on YOLOv3TinyANN based on |gamma|
    magnitudes of BatchNorm2d layers, strictly enforcing 4-channel alignment and
    exact Concat route index correspondence.

    Args:
        model: Trained unfused YOLOv3TinyANN model.
        prune_ratio: Target fraction of channels to prune in [0.0, 0.95).
        mode: 'global' (Network Slimming global |gamma| ranking) or 'uniform' (per-layer).

    Returns:
        (pruned_model, pruning_report)
    """
    if model.is_fused:
        raise ValueError("Cannot prune BN gamma on an already BN-fused model.")
    if not (0.0 <= prune_ratio < 0.95):
        raise ValueError(f"prune_ratio must be in [0.0, 0.95), got {prune_ratio}.")

    device = next(model.parameters()).device
    prunable_blocks = model.get_prunable_blocks()

    # 1. Gather |gamma| across all prunable BatchNorm2d layers
    all_gammas = torch.cat(
        [blk.bn.weight.data.abs().detach().cpu() for blk in prunable_blocks.values()],
        dim=0,
    )
    global_thresh = float(torch.quantile(all_gammas, prune_ratio).item()) if prune_ratio > 0.0 else 0.0

    # 2. Determine 4-aligned kept channel indices per layer
    keep_indices: Dict[str, torch.Tensor] = {}
    new_channel_cfg: Dict[str, int] = {}
    layer_stats: Dict[str, Dict[str, Any]] = {}

    for name in PRUNABLE_LAYER_NAMES:
        blk = prunable_blocks[name]
        gamma_abs = blk.bn.weight.data.abs().detach()
        orig_c = gamma_abs.numel()

        if prune_ratio == 0.0:
            raw_keep = orig_c
        elif mode == "global":
            raw_keep = int((gamma_abs.cpu() >= global_thresh).sum().item())
        elif mode == "uniform":
            raw_keep = int(round(orig_c * (1.0 - prune_ratio)))
        else:
            raise ValueError(f"Unsupported pruning mode: {mode}")

        aligned_c = align_channel_count_to_4(raw_keep, max_channels=orig_c, min_channels=4)

        # Keep top-aligned_c channels by |gamma|, sorted in ascending channel order
        top_idx = torch.topk(gamma_abs, k=aligned_c, largest=True).indices
        sorted_idx = torch.sort(top_idx).values.to(device)

        keep_indices[name] = sorted_idx
        new_channel_cfg[name] = aligned_c
        layer_stats[name] = {
            "orig_channels": orig_c,
            "pruned_channels": aligned_c,
            "kept_ratio": round(aligned_c / orig_c, 4),
            "gamma_mean_kept": round(float(gamma_abs[sorted_idx].mean().item()), 5),
        }

    # 3. Instantiate physically compact YOLOv3TinyANN with 4-aligned channel config
    pruned_model = YOLOv3TinyANN(
        nc=model.nc,
        num_anchors=model.num_anchors,
        img_size=model.img_size,
        channel_cfg=new_channel_cfg,
        fused=False,
    ).to(device)

    # 4. Physically copy sliced weights & BN statistics across backbone, split, and Concat routes
    rgb_in_idx = torch.arange(3, device=device, dtype=torch.long)

    _slice_conv_bn_block(model.conv1, pruned_model.conv1, rgb_in_idx, keep_indices["conv1"])
    _slice_conv_bn_block(model.conv2, pruned_model.conv2, keep_indices["conv1"], keep_indices["conv2"])
    _slice_conv_bn_block(model.conv3, pruned_model.conv3, keep_indices["conv2"], keep_indices["conv3"])
    _slice_conv_bn_block(model.conv4, pruned_model.conv4, keep_indices["conv3"], keep_indices["conv4"])
    _slice_conv_bn_block(model.conv5, pruned_model.conv5, keep_indices["conv4"], keep_indices["conv5"])
    _slice_conv_bn_block(model.conv6, pruned_model.conv6, keep_indices["conv5"], keep_indices["conv6"])
    _slice_conv_bn_block(model.conv7, pruned_model.conv7, keep_indices["conv6"], keep_indices["conv7"])
    _slice_conv_bn_block(model.conv8, pruned_model.conv8, keep_indices["conv7"], keep_indices["conv8"])

    # Branch 1: 8x8 Head (feat8 -> h1_conv -> h1_out)
    _slice_conv_bn_block(model.h1_conv, pruned_model.h1_conv, keep_indices["conv8"], keep_indices["h1_conv"])
    with torch.no_grad():
        pruned_model.h1_out.weight.data.copy_(
            model.h1_out.weight.data.index_select(1, keep_indices["h1_conv"])
        )
        pruned_model.h1_out.bias.data.copy_(model.h1_out.bias.data)

    # Branch 2: Upsample + Concat Route
    # In YOLOv3TinyANN.forward(): cat_feat = torch.cat([up_feat, feat5], dim=1)
    #   - [0 .. orig_C_route - 1]                  -> route_conv (2x upsampled)
    #   - [orig_C_route .. orig_C_route + orig_C5) -> conv5 (16x16 feature map)
    _slice_conv_bn_block(model.route_conv, pruned_model.route_conv, keep_indices["conv8"], keep_indices["route_conv"])

    orig_c_route = model.channel_cfg["route_conv"]
    concat_in_keep_idx = torch.cat(
        [
            keep_indices["route_conv"],
            keep_indices["conv5"] + orig_c_route,
        ],
        dim=0,
    )
    assert concat_in_keep_idx.numel() == new_channel_cfg["route_conv"] + new_channel_cfg["conv5"]
    assert concat_in_keep_idx.numel() % 4 == 0, "Concat input channel count must be divisible by 4!"

    _slice_conv_bn_block(model.h2_conv, pruned_model.h2_conv, concat_in_keep_idx, keep_indices["h2_conv"])
    with torch.no_grad():
        pruned_model.h2_out.weight.data.copy_(
            model.h2_out.weight.data.index_select(1, keep_indices["h2_conv"])
        )
        pruned_model.h2_out.bias.data.copy_(model.h2_out.bias.data)

    orig_params = count_parameters(model)
    pruned_params = count_parameters(pruned_model)
    compression_ratio = orig_params / max(1, pruned_params)

    report = {
        "mode": mode,
        "target_prune_ratio": prune_ratio,
        "global_gamma_threshold": global_thresh,
        "orig_params": orig_params,
        "pruned_params": pruned_params,
        "compression_ratio": compression_ratio,
        "param_reduction_pct": (1.0 - pruned_params / orig_params) * 100.0,
        "concat_route_channels": {
            "route_conv_up": new_channel_cfg["route_conv"],
            "conv5_skip": new_channel_cfg["conv5"],
            "concat_total": int(concat_in_keep_idx.numel()),
        },
        "layer_stats": layer_stats,
    }
    return pruned_model, report


def prune_to_fixed_channels(
    model: YOLOv3TinyANN,
    fixed_channel_cfg: Dict[str, int],
) -> Tuple[YOLOv3TinyANN, Dict[str, Any]]:
    """
    Slice a gamma-L1-trained WIDE YOLOv3TinyANN down to the EXACT per-layer channel
    counts already frozen in the FPGA RTL (Fixed-Channel hardware lock).

    Selection rule (network slimming): keep the top-C_fixed channels by |gamma| of
    each BatchNorm2d, sorted ascending so channel order is preserved. The Concat
    input of h2_conv is remapped exactly as
        [route_conv_kept | conv5_kept + C_route_wide]
    matching torch.cat([up_feat, feat5], dim=1) ordering.

    Args:
        model: Trained unfused WIDE YOLOv3TinyANN.
        fixed_channel_cfg: Hardware-locked per-layer channel counts, e.g.
            {"conv1": 8, ..., "h2_conv": 64}. Every count must be 4-aligned and
            <= the wide channel count of the same layer.

    Returns:
        (fixed_model, report) where fixed_model is an unfused YOLOv3TinyANN whose
        channel_cfg == fixed_channel_cfg and whose weights/BN stats are inherited
        from the wide model.
    """
    if model.is_fused:
        raise ValueError("prune_to_fixed_channels expects an unfused (BN intact) model.")

    device = next(model.parameters()).device
    blocks = model.get_prunable_blocks()

    keep_indices: Dict[str, torch.Tensor] = {}
    new_channel_cfg: Dict[str, int] = {}
    layer_stats: Dict[str, Dict[str, Any]] = {}

    for name in PRUNABLE_LAYER_NAMES:
        if name not in fixed_channel_cfg:
            raise KeyError(f"fixed_channel_cfg is missing hardware channel count for '{name}'.")
        blk = blocks[name]
        if blk.bn is None:
            raise RuntimeError(f"Layer '{name}' has no BatchNorm2d; cannot rank channels by |gamma|.")
        gamma_abs = blk.bn.weight.data.abs().detach()
        orig_c = int(gamma_abs.numel())
        target_c = int(fixed_channel_cfg[name])

        if not (4 <= target_c <= orig_c):
            raise ValueError(
                f"Fixed channel count for '{name}' must be in [4, {orig_c}], got {target_c}."
            )
        if target_c % 4 != 0:
            raise ValueError(f"Fixed channel count for '{name}' must be 4-aligned, got {target_c}.")

        top_idx = torch.topk(gamma_abs, k=target_c, largest=True).indices
        sorted_idx = torch.sort(top_idx).values.to(device)

        keep_indices[name] = sorted_idx
        new_channel_cfg[name] = target_c
        layer_stats[name] = {
            "orig_channels": orig_c,
            "fixed_channels": target_c,
            "kept_ratio": round(target_c / orig_c, 4),
            "gamma_mean_kept": round(float(gamma_abs[sorted_idx].mean().item()), 5),
            "gamma_mean_pruned": (
                round(float(gamma_abs[~torch.isin(torch.arange(orig_c, device=device), sorted_idx)].mean().item()), 5)
                if target_c < orig_c
                else None
            ),
        }

    fixed_model = YOLOv3TinyANN(
        nc=model.nc,
        num_anchors=model.num_anchors,
        img_size=model.img_size,
        channel_cfg=new_channel_cfg,
        fused=False,
    ).to(device)

    rgb_in_idx = torch.arange(3, device=device, dtype=torch.long)

    _slice_conv_bn_block(model.conv1, fixed_model.conv1, rgb_in_idx, keep_indices["conv1"])
    _slice_conv_bn_block(model.conv2, fixed_model.conv2, keep_indices["conv1"], keep_indices["conv2"])
    _slice_conv_bn_block(model.conv3, fixed_model.conv3, keep_indices["conv2"], keep_indices["conv3"])
    _slice_conv_bn_block(model.conv4, fixed_model.conv4, keep_indices["conv3"], keep_indices["conv4"])
    _slice_conv_bn_block(model.conv5, fixed_model.conv5, keep_indices["conv4"], keep_indices["conv5"])
    _slice_conv_bn_block(model.conv6, fixed_model.conv6, keep_indices["conv5"], keep_indices["conv6"])
    _slice_conv_bn_block(model.conv7, fixed_model.conv7, keep_indices["conv6"], keep_indices["conv7"])
    _slice_conv_bn_block(model.conv8, fixed_model.conv8, keep_indices["conv7"], keep_indices["conv8"])

    # Branch 1: 8x8 head
    _slice_conv_bn_block(model.h1_conv, fixed_model.h1_conv, keep_indices["conv8"], keep_indices["h1_conv"])
    with torch.no_grad():
        fixed_model.h1_out.weight.data.copy_(
            model.h1_out.weight.data.index_select(1, keep_indices["h1_conv"])
        )
        fixed_model.h1_out.bias.data.copy_(model.h1_out.bias.data)

    # Branch 2: route -> upsample -> concat([up_feat, feat5]) -> h2_conv
    _slice_conv_bn_block(model.route_conv, fixed_model.route_conv, keep_indices["conv8"], keep_indices["route_conv"])

    orig_c_route = model.channel_cfg["route_conv"]
    concat_in_keep_idx = torch.cat(
        [
            keep_indices["route_conv"],
            keep_indices["conv5"] + orig_c_route,
        ],
        dim=0,
    )
    assert concat_in_keep_idx.numel() == new_channel_cfg["route_conv"] + new_channel_cfg["conv5"]
    assert concat_in_keep_idx.numel() % 4 == 0, "Concat input channel count must stay 4-aligned!"

    _slice_conv_bn_block(model.h2_conv, fixed_model.h2_conv, concat_in_keep_idx, keep_indices["h2_conv"])
    with torch.no_grad():
        fixed_model.h2_out.weight.data.copy_(
            model.h2_out.weight.data.index_select(1, keep_indices["h2_conv"])
        )
        fixed_model.h2_out.bias.data.copy_(model.h2_out.bias.data)

    orig_params = count_parameters(model)
    fixed_params = count_parameters(fixed_model)

    report = {
        "mode": "fixed-channel (hardware-locked top-|gamma| slicing)",
        "orig_params": orig_params,
        "fixed_params": fixed_params,
        "compression_ratio": orig_params / max(1, fixed_params),
        "param_reduction_pct": (1.0 - fixed_params / orig_params) * 100.0,
        "concat_route_channels": {
            "route_conv_up": new_channel_cfg["route_conv"],
            "conv5_skip": new_channel_cfg["conv5"],
            "concat_total": int(concat_in_keep_idx.numel()),
        },
        "layer_stats": layer_stats,
    }
    return fixed_model, report


def fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """
    Mathematically fold Conv2d + BatchNorm2d into a single Conv2d with bias:
        W_fused = W * (gamma / sqrt(var + eps))
        b_fused = (b_conv - mean) * (gamma / sqrt(var + eps)) + beta
    """
    fused_conv = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(conv.weight.device, dtype=conv.weight.dtype)

    with torch.no_grad():
        w = conv.weight.clone()
        b_conv = conv.bias.clone() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)

        gamma = bn.weight
        beta = bn.bias
        mean = bn.running_mean
        var = bn.running_var
        eps = bn.eps

        inv_std = torch.rsqrt(var + eps)
        scale = gamma * inv_std  # [C_out]

        fused_conv.weight.copy_(w * scale.view(-1, 1, 1, 1))
        fused_conv.bias.copy_((b_conv - mean) * scale + beta)

    return fused_conv


def fuse_yolov3_tiny_bn(model: YOLOv3TinyANN) -> Tuple[YOLOv3TinyANN, float]:
    """
    Fold all BatchNorm2d layers in YOLOv3TinyANN into their preceding Conv2d layers,
    returning a pure Conv+ReLU fused model and the verified maximum output discrepancy.
    """
    if model.is_fused:
        return copy.deepcopy(model), 0.0

    device = next(model.parameters()).device
    model_eval = copy.deepcopy(model).to(device).eval()

    fused_model = YOLOv3TinyANN(
        nc=model_eval.nc,
        num_anchors=model_eval.num_anchors,
        img_size=model_eval.img_size,
        channel_cfg=copy.deepcopy(model_eval.channel_cfg),
        fused=True,
    ).to(device).eval()

    for name in PRUNABLE_LAYER_NAMES:
        src_blk: ConvBNReLU = getattr(model_eval, name)
        dst_blk: ConvBNReLU = getattr(fused_model, name)
        assert src_blk.bn is not None
        dst_blk.conv = fuse_conv_and_bn(src_blk.conv, src_blk.bn)
        dst_blk.bn = None
        dst_blk.is_fused = True

    with torch.no_grad():
        fused_model.h1_out.weight.copy_(model_eval.h1_out.weight)
        fused_model.h1_out.bias.copy_(model_eval.h1_out.bias)
        fused_model.h2_out.weight.copy_(model_eval.h2_out.weight)
        fused_model.h2_out.bias.copy_(model_eval.h2_out.bias)

        # Mathematical lossless verification on CPU IEEE-754 FP32 (avoiding cuDNN TF32 10-bit mantissa)
        cpu_unfused = copy.deepcopy(model_eval).cpu().eval()
        cpu_fused = copy.deepcopy(fused_model).cpu().eval()
        test_in = torch.randint(0, 256, (2, 3, model_eval.img_size, model_eval.img_size), dtype=torch.float32)
        u_8, u_16 = cpu_unfused(test_in)
        f_8, f_16 = cpu_fused(test_in)
        rel_err_8 = (u_8 - f_8).abs().max() / (u_8.abs().max().clamp(min=1.0))
        rel_err_16 = (u_16 - f_16).abs().max() / (u_16.abs().max().clamp(min=1.0))
        max_err = float(max(rel_err_8.item(), rel_err_16.item()))

    return fused_model, max_err

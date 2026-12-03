"""
Scale-Aware Pseudo-Quantization & Continuous Inference Neurons (CIN) for Pure-Integer SNN.

Implements Stage 2 & Stage 3 of the paper:
- Stage 2:
    * Differentiable Scale-Aware Pseudo-Quantization (STE Fake-Quant) for QAT fine-tuning.
    * Data-based SNN activation threshold calibration across backbone & Concat branches.
    * Symmetric signed integer quantization (8-bit [-127, 127] or 4-bit [-7, 7]):
          S_l      = (2^(n-1) - 1) / max(|W_l|)
          W_int    = clamp(round(W_l * S_l), -(2^(n-1)-1), 2^(n-1)-1)
          b_int    = round(b_l * S_l)
          V_th_int = round(V_th * S_l)
- Stage 3:
    * Continuous Inference Neuron (CIN) with pure 32-bit signed integer arithmetic:
          cur_acc   = Conv2d(spike_in, W_int) + b_int
          V_mem     = V_mem + cur_acc
          spike_out = (V_mem >= V_th_int) ? 1 : 0
          V_mem     = V_mem - spike_out * V_th_int
    * Video stream continuous inference: T=8 warmup on Frame 0, followed by T=1 per frame
      without resetting V_mem on subsequent frames.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.yolov3_tiny_snn import ConvBNReLU, PRUNABLE_LAYER_NAMES, YOLOv3TinyANN


class _RoundSTE(torch.autograd.Function):
    """Straight-Through Estimator (STE) for round() during Scale-Aware Pseudo-Quantization."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def pseudo_quantize_weight_bias(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    num_bits: int = 8,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
    """
    Scale-Aware Pseudo-Quantization (Fake-Quant with STE) for QAT fine-tuning:
        S_l = (2^(n-1) - 1) / max(|W_l|)
    """
    if num_bits not in (4, 8):
        raise ValueError(f"Supported num_bits are 4 or 8, got {num_bits}.")
    qmax = (1 << (num_bits - 1)) - 1
    max_w = weight.detach().abs().max().clamp(min=1e-8)
    scale = float(qmax / max_w.item())

    w_q = torch.clamp(_RoundSTE.apply(weight * scale), -qmax, qmax) / scale
    b_q = (_RoundSTE.apply(bias * scale) / scale) if bias is not None else None
    return w_q, b_q, scale


def apply_qat_step_forward(
    fused_model: YOLOv3TinyANN,
    x: torch.Tensor,
    num_bits: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Execute a Scale-Aware Pseudo-Quantized forward pass on a BN-fused YOLOv3TinyANN
    using STE so gradients update the underlying FP32 weights cleanly.
    """
    if not fused_model.is_fused:
        raise ValueError("Scale-Aware Pseudo-Quantization requires a BN-fused YOLOv3TinyANN.")

    def _qconv(conv: nn.Conv2d, inp: torch.Tensor) -> torch.Tensor:
        wq, bq, _ = pseudo_quantize_weight_bias(conv.weight, conv.bias, num_bits=num_bits)
        return F.conv2d(inp, wq, bq, stride=conv.stride, padding=conv.padding)

    f1 = F.relu(_qconv(fused_model.conv1.conv, x))
    p1 = fused_model.pool1(f1)

    f2 = F.relu(_qconv(fused_model.conv2.conv, p1))
    p2 = fused_model.pool2(f2)

    f3 = F.relu(_qconv(fused_model.conv3.conv, p2))
    p3 = fused_model.pool3(f3)

    f4 = F.relu(_qconv(fused_model.conv4.conv, p3))
    p4 = fused_model.pool4(f4)

    feat5 = F.relu(_qconv(fused_model.conv5.conv, p4))
    p5 = fused_model.pool5(feat5)

    f6 = F.relu(_qconv(fused_model.conv6.conv, p5))
    p6 = fused_model.pool6_s1(f6)

    f7 = F.relu(_qconv(fused_model.conv7.conv, p6))
    feat8 = F.relu(_qconv(fused_model.conv8.conv, f7))

    h1_feat = F.relu(_qconv(fused_model.h1_conv.conv, feat8))
    out_8x8 = _qconv(fused_model.h1_out, h1_feat)

    route_feat = F.relu(_qconv(fused_model.route_conv.conv, feat8))
    up_feat = fused_model.upsample(route_feat)
    cat_feat = torch.cat([up_feat, feat5], dim=1)

    h2_feat = F.relu(_qconv(fused_model.h2_conv.conv, cat_feat))
    out_16x16 = _qconv(fused_model.h2_out, h2_feat)
    return out_8x8, out_16x16


@dataclass
class QuantizedLayerParams:
    """Hardware-ready integer parameters & metadata for a single Conv/(CIN) layer."""

    hw_layer_id: str          # 'layer1' .. 'layer13'
    module_name: str          # 'conv1', ..., 'h1_out', 'route_conv', 'h2_conv', 'h2_out'
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    has_cin: bool
    num_bits: int
    scale_s: float            # S_l = (2^(n-1) - 1) / max(|W_l|)
    v_th_float: float         # Pre-quantization floating-point threshold V_th
    v_th_int: int             # Integer threshold V_th_int = round(V_th * S_l)
    act_lambda: float         # Calibrated activation scale lambda_l
    dequant_out_scale: float  # Host output scale (lambda_prev / S_l) for detection heads
    weight_int: torch.Tensor  # [C_out, C_in, kH, kW] torch.int32 in [-qmax, qmax]
    bias_int: torch.Tensor    # [C_out] torch.int32 (32-bit two's complement range)


class ContinuousInferenceNeuron(nn.Module):
    """
    Pure-Integer Continuous Inference Neuron (CIN) simulating exact FPGA hardware behavior:
        V_mem     = V_mem + cur_acc
        spike_out = (V_mem >= V_th_int) ? 1 : 0
        V_mem     = V_mem - spike_out * V_th_int
    """

    def __init__(self, v_th_int: int, layer_name: str = "") -> None:
        super().__init__()
        if not isinstance(v_th_int, int) or v_th_int < 1:
            raise ValueError(f"v_th_int for {layer_name} must be a positive integer, got {v_th_int}.")
        self.v_th_int: int = int(v_th_int)
        self.layer_name = layer_name
        self.v_mem: Optional[torch.Tensor] = None

    def reset_potential(self) -> None:
        """Reset membrane potential register (called ONLY prior to Frame 0 warmup in CIN)."""
        self.v_mem = None

    def forward(self, cur_acc: torch.Tensor) -> torch.Tensor:
        if cur_acc.is_floating_point() or cur_acc.dtype != torch.int32:
            raise TypeError(
                f"CIN [{self.layer_name}] strictly requires torch.int32 input, got {cur_acc.dtype}."
            )

        if self.v_mem is None or self.v_mem.shape != cur_acc.shape or self.v_mem.device != cur_acc.device:
            self.v_mem = torch.zeros_like(cur_acc, dtype=torch.int32)

        # 1. Cross-step / cross-frame membrane potential accumulation (64-bit guard -> 32-bit signed reg)
        v_acc_64 = self.v_mem.to(torch.int64) + cur_acc.to(torch.int64)
        v_acc = torch.clamp(v_acc_64, -(1 << 31), (1 << 31) - 1).to(torch.int32)

        # 2. 1-bit spike generation: spike_out in {0, 1}
        spike_out = (v_acc >= self.v_th_int).to(torch.int32)

        # 3. Subtractive soft reset: V_mem = V_mem - spike_out * V_th_int
        self.v_mem = v_acc - spike_out * self.v_th_int

        return spike_out


class IntegerConvLayer(nn.Module):
    """
    Bit-exact integer Conv2d (+ optional CIN) hardware simulation block:
        cur_acc = Conv2d(spike_in, W_int) + b_int
    Strictly forbids any floating-point operations.
    """

    def __init__(self, params: QuantizedLayerParams) -> None:
        super().__init__()
        self.params = params
        self.register_buffer("weight_int", params.weight_int.to(torch.int32), persistent=True)
        self.register_buffer("bias_int", params.bias_int.to(torch.int32), persistent=True)
        self.cin: Optional[ContinuousInferenceNeuron] = (
            ContinuousInferenceNeuron(params.v_th_int, layer_name=params.hw_layer_id)
            if params.has_cin
            else None
        )

    def reset_potential(self) -> None:
        if self.cin is not None:
            self.cin.reset_potential()

    def forward(
        self,
        x_int: torch.Tensor,
        return_details: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if x_int.is_floating_point() or x_int.dtype != torch.int32:
            raise TypeError(
                f"IntegerConvLayer [{self.params.hw_layer_id}] expects torch.int32, got {x_int.dtype}."
            )

        # Pure integer Conv2d + Bias
        cur_acc = F.conv2d(
            x_int,
            self.weight_int,
            self.bias_int,
            stride=self.params.stride,
            padding=self.params.padding,
        )
        assert cur_acc.dtype == torch.int32

        if self.cin is not None:
            out = self.cin(cur_acc)
            details = (
                {
                    "in": x_int.detach().clone(),
                    "cur_acc": cur_acc.detach().clone(),
                    "spike_out": out.detach().clone(),
                    "v_mem": self.cin.v_mem.detach().clone(),
                }
                if return_details
                else None
            )
            return out, details

        details = (
            {
                "in": x_int.detach().clone(),
                "conv_out": cur_acc.detach().clone(),
            }
            if return_details
            else None
        )
        return cur_acc, details


class IntegerYOLOv3TinySNN(nn.Module):
    """
    Full Pure-Integer SNN YOLOv3-tiny Hardware Simulator with Continuous Inference Neurons.

    Hardware Data-Path Guarantees:
    - Layer 1 input: 8-bit integer tensor in [0, 255] (stored in torch.int32)
    - Intermediate layers: 1-bit binary spikes in {0, 1} (stored in torch.int32)
    - Pooling & 2x Upsampling & Concat: Pure integer operations preserving {0, 1} spikes
    - Final heads (h1_out, h2_out): Direct 32-bit integer convolution outputs (no CIN)
    """

    LAYER_ORDER: Tuple[Tuple[str, str], ...] = (
        ("layer1", "conv1"),
        ("layer2", "conv2"),
        ("layer3", "conv3"),
        ("layer4", "conv4"),
        ("layer5", "conv5"),
        ("layer6", "conv6"),
        ("layer7", "conv7"),
        ("layer8", "conv8"),
        ("layer9", "h1_conv"),
        ("layer10", "h1_out"),
        ("layer11", "route_conv"),
        ("layer12", "h2_conv"),
        ("layer13", "h2_out"),
    )

    def __init__(
        self,
        layer_params: Dict[str, QuantizedLayerParams],
        nc: int = 3,
        num_anchors: int = 3,
        img_size: int = 256,
        channel_cfg: Optional[Dict[str, int]] = None,
    ) -> None:
        super().__init__()
        self.nc = nc
        self.num_anchors = num_anchors
        self.img_size = img_size
        self.channel_cfg = dict(channel_cfg) if channel_cfg is not None else {}
        self.layer_params = layer_params

        self.layers = nn.ModuleDict(
            {mod_name: IntegerConvLayer(layer_params[mod_name]) for _, mod_name in self.LAYER_ORDER}
        )

    def reset_potentials(self) -> None:
        """Reset membrane potentials across all 11 CIN layers."""
        for layer in self.layers.values():
            layer.reset_potential()

    @staticmethod
    def _int_maxpool2x2_s2(s: torch.Tensor) -> torch.Tensor:
        out = F.max_pool2d(s, kernel_size=2, stride=2)
        assert out.dtype == torch.int32
        return out

    @staticmethod
    def _int_maxpool2x2_s1(s: torch.Tensor) -> torch.Tensor:
        padded = F.pad(s, (0, 1, 0, 1), mode="constant", value=0)
        out = F.max_pool2d(padded, kernel_size=2, stride=1)
        assert out.dtype == torch.int32
        return out

    @staticmethod
    def _int_upsample_2x(s: torch.Tensor) -> torch.Tensor:
        out = s.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        assert out.dtype == torch.int32
        return out

    @staticmethod
    def _assert_binary_spikes(s: torch.Tensor, name: str) -> None:
        if s.dtype != torch.int32:
            raise TypeError(f"Expected int32 spikes at {name}, got {s.dtype}.")
        if not torch.all((s == 0) | (s == 1)):
            raise AssertionError(f"Non-binary spike values detected at {name}!")

    def forward_single_step(
        self,
        img_uint8: torch.Tensor,
        record_details: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], Optional[Dict[str, Dict[str, torch.Tensor]]]]:
        """
        Execute exactly T=1 pure-integer SNN step on CPU (matching 32-bit FPGA data path).

        Args:
            img_uint8: Integer image tensor [B, 3, 256, 256] with pixel values in [0, 255].
            record_details: Record full layer-by-layer input/spike/v_mem snapshots.
        """
        if img_uint8.is_floating_point():
            raise TypeError(
                f"IntegerYOLOv3TinySNN input must be integer [0..255], got float {img_uint8.dtype}."
            )
        x = img_uint8.to(device="cpu", dtype=torch.int32)
        if int(x.min().item()) < 0 or int(x.max().item()) > 255:
            raise ValueError(f"Layer 1 input pixels must be in [0, 255], got [{x.min().item()}, {x.max().item()}].")

        snapshots: Optional[Dict[str, Dict[str, torch.Tensor]]] = {} if record_details else None
        firing_rates: Dict[str, float] = {}

        def _run(mod_name: str, hw_id: str, inp: torch.Tensor, expect_binary_in: bool = True) -> torch.Tensor:
            if expect_binary_in:
                self._assert_binary_spikes(inp, f"{hw_id}_in")
            out, det = self.layers[mod_name](inp, return_details=record_details)
            if self.layers[mod_name].cin is not None:
                self._assert_binary_spikes(out, f"{hw_id}_spike_out")
                firing_rates[mod_name] = float(out.to(torch.float64).mean().item())
            if record_details and snapshots is not None and det is not None:
                snapshots[hw_id] = det
            return out

        s1 = _run("conv1", "layer1", x, expect_binary_in=False)
        p1 = self._int_maxpool2x2_s2(s1)

        s2 = _run("conv2", "layer2", p1)
        p2 = self._int_maxpool2x2_s2(s2)

        s3 = _run("conv3", "layer3", p2)
        p3 = self._int_maxpool2x2_s2(s3)

        s4 = _run("conv4", "layer4", p3)
        p4 = self._int_maxpool2x2_s2(s4)

        feat5_s = _run("conv5", "layer5", p4)  # [B, C5, 16, 16] 1-bit spikes
        p5 = self._int_maxpool2x2_s2(feat5_s)  # [B, C5, 8, 8]

        s6 = _run("conv6", "layer6", p5)
        p6 = self._int_maxpool2x2_s1(s6)       # stride=1 MaxPool -> [B, C6, 8, 8]

        s7 = _run("conv7", "layer7", p6)
        feat8_s = _run("conv8", "layer8", s7)  # [B, C8, 8, 8]

        # Head 1 (8x8): h1_conv (CIN) -> h1_out (integer Conv, NO CIN)
        h1_s = _run("h1_conv", "layer9", feat8_s)
        h1_out_int = _run("h1_out", "layer10", h1_s)

        # Route -> 2x Upsample -> Concat -> Head 2 (16x16): h2_conv (CIN) -> h2_out (NO CIN)
        route_s = _run("route_conv", "layer11", feat8_s)
        up_s = self._int_upsample_2x(route_s)
        cat_s = torch.cat([up_s, feat5_s], dim=1)
        self._assert_binary_spikes(cat_s, "concat_route_out")

        h2_s = _run("h2_conv", "layer12", cat_s)
        h2_out_int = _run("h2_out", "layer13", h2_s)

        return h1_out_int, h2_out_int, firing_rates, snapshots

    @torch.no_grad()
    def infer_video_stream_cin(
        self,
        video_frames_uint8: torch.Tensor,
        warmup_steps: int = 8,
        record_golden: bool = False,
    ) -> Dict[str, Any]:
        """
        Continuous Inference Neuron (CIN) video stream inference protocol:
        - Call reset_potentials() ONCE before Frame 0.
        - Frame 0: execute T = warmup_steps (default 8) iterations to pre-charge V_mem.
        - Frames 1..N-1: DO NOT call reset_potentials(); inherit residual V_mem from
          previous frame and execute ONLY T = 1 step per frame.

        Args:
            video_frames_uint8: Integer tensor [num_frames, 3, 256, 256] in [0, 255].
            warmup_steps: Pre-heating steps on the first frame (default 8).
            record_golden: Record end-of-frame layer snapshots for all frames.
        """
        if video_frames_uint8.ndim != 4:
            raise ValueError(f"Expected [num_frames, 3, H, W], got {video_frames_uint8.shape}.")

        self.reset_potentials()
        num_frames = video_frames_uint8.shape[0]

        frame_outputs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        per_frame_rates: List[Dict[str, float]] = []
        golden_traces: List[Dict[str, Dict[str, torch.Tensor]]] = []

        for f_idx in range(num_frames):
            frame = video_frames_uint8[f_idx : f_idx + 1]
            steps = warmup_steps if f_idx == 0 else 1

            out_8, out_16 = None, None
            rates: Dict[str, float] = {}
            snap: Optional[Dict[str, Dict[str, torch.Tensor]]] = None

            for t in range(steps):
                capture_now = record_golden and (t == steps - 1)
                out_8, out_16, rates, snap = self.forward_single_step(
                    frame, record_details=capture_now
                )

            assert out_8 is not None and out_16 is not None
            frame_outputs.append((out_8, out_16))
            per_frame_rates.append(rates)
            if record_golden and snap is not None:
                golden_traces.append(snap)

        # Average single-step CIN firing rates across continuous frames (Frames 1..N-1)
        steady_frames = per_frame_rates[1:] if num_frames > 1 else per_frame_rates
        avg_cin_single_step_rates = {
            k: sum(fr[k] for fr in steady_frames) / len(steady_frames)
            for k in steady_frames[0].keys()
        }

        return {
            "frame_outputs": frame_outputs,
            "per_frame_rates": per_frame_rates,
            "avg_single_step_rates": avg_cin_single_step_rates,
            "golden_traces": golden_traces,
        }

    @torch.no_grad()
    def infer_video_stream_snn_di(
        self,
        video_frames_uint8: torch.Tensor,
        steps_per_frame: int = 1,
    ) -> Dict[str, Any]:
        """
        Traditional Direct-Input SNN (SNN-DI) baseline:
        Resets all membrane potentials BEFORE EVERY FRAME and runs `steps_per_frame`
        (T=1 for single-step comparison). Demonstrates deep-layer spike starvation
        when residual potentials are discarded across video frames.
        """
        num_frames = video_frames_uint8.shape[0]
        frame_outputs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        per_frame_rates: List[Dict[str, float]] = []

        for f_idx in range(num_frames):
            self.reset_potentials()  # SNN-DI resets V_mem = 0 on every frame!
            frame = video_frames_uint8[f_idx : f_idx + 1]
            out_8, out_16 = None, None
            rates: Dict[str, float] = {}
            for _ in range(steps_per_frame):
                out_8, out_16, rates, _ = self.forward_single_step(frame, record_details=False)
            assert out_8 is not None and out_16 is not None
            frame_outputs.append((out_8, out_16))
            per_frame_rates.append(rates)

        steady_frames = per_frame_rates[1:] if num_frames > 1 else per_frame_rates
        avg_di_rates = {
            k: sum(fr[k] for fr in steady_frames) / len(steady_frames)
            for k in steady_frames[0].keys()
        }
        return {
            "frame_outputs": frame_outputs,
            "per_frame_rates": per_frame_rates,
            "avg_single_step_rates": avg_di_rates,
        }

    def dequantize_head_outputs(
        self,
        h1_out_int: torch.Tensor,
        h2_out_int: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Host-side float scaling of final YOLO head integer outputs for bbox decoding."""
        s1 = self.layer_params["h1_out"].dequant_out_scale
        s2 = self.layer_params["h2_out"].dequant_out_scale
        return h1_out_int.float() * s1, h2_out_int.float() * s2


@torch.no_grad()
def calibrate_and_quantize_snn(
    fused_model: YOLOv3TinyANN,
    calib_images_uint8: torch.Tensor,
    num_bits: int = 8,
    activation_percentile: float = 99.5,
    lambdas_override: Optional[Dict[str, float]] = None,
) -> IntegerYOLOv3TinySNN:
    """
    Convert a BN-fused YOLOv3TinyANN into a pure-integer CIN SNN via:
    1. Data-based activation threshold calibration on [0, 255] calibration images.
    2. Multi-branch threshold & bias alignment (handling Concat of route_conv and conv5).
    3. Scale-Aware Quantization:
           S_l      = (2^(n-1) - 1) / max(|W_l|)
           W_int    = clamp(round(W_l * S_l), -qmax, qmax)
           b_int    = round(b_l * S_l)
           V_th_int = round(V_th * S_l)

    `lambdas_override`: use these per-layer activation scales instead of the
    percentile-calibrated ones. Required after clipped-ReLU QAT so that the
    conversion uses EXACTLY the clipping levels the network was fine-tuned with
    (paper Eq.7/10 M_l consistency).
    """
    if not fused_model.is_fused:
        raise ValueError("Model must be BN-fused before SNN quantization and CIN conversion.")
    if num_bits not in (4, 8):
        raise ValueError(f"num_bits must be 8 or 4, got {num_bits}.")

    qmax = (1 << (num_bits - 1)) - 1
    device = next(fused_model.parameters()).device
    model_eval = copy.deepcopy(fused_model).to(device).eval()

    if lambdas_override is not None:
        missing = [n for n in PRUNABLE_LAYER_NAMES if n not in lambdas_override]
        if missing:
            raise ValueError(f"lambdas_override is missing layers: {missing}")
        lambdas: Dict[str, float] = {n: float(lambdas_override[n]) for n in PRUNABLE_LAYER_NAMES}
    else:
        # 1. Collect post-ReLU activation statistics across calibration images
        act_max_records: Dict[str, List[float]] = {name: [] for name in PRUNABLE_LAYER_NAMES}
        batch_size = 16
        n_samples = calib_images_uint8.shape[0]

        # torch.quantile() has a hard input-size limit (~16M elements); conv1 activations
        # on 256x256 inputs exceed it. Deterministic stride-subsample large tensors first.
        QUANTILE_MAX_ELEMS = 2_000_000

        for start in range(0, n_samples, batch_size):
            batch = calib_images_uint8[start : start + batch_size].to(device=device, dtype=torch.float32)
            _, _, feats = model_eval(batch, return_intermediates=True)
            for name in PRUNABLE_LAYER_NAMES:
                flat = feats[name].detach().reshape(-1)
                pos = flat[flat > 0]
                if pos.numel() > QUANTILE_MAX_ELEMS:
                    stride = math.ceil(pos.numel() / QUANTILE_MAX_ELEMS)
                    pos = pos[::stride]
                if pos.numel() > 0:
                    q_val = float(torch.quantile(pos, activation_percentile / 100.0).item())
                else:
                    q_val = 1.0
                act_max_records[name].append(max(q_val, 1e-3))

        lambdas = {
            name: float(sum(vals) / len(vals)) for name, vals in act_max_records.items()
        }

    # 2. Quantize all 13 layers in topological order with exact scale alignment
    # Predecessor activation scale mapping (Layer 1 takes raw [0..255] integer pixels -> lambda_0 = 1.0)
    prev_lambda_map: Dict[str, float] = {
        "conv1": 1.0,
        "conv2": lambdas["conv1"],
        "conv3": lambdas["conv2"],
        "conv4": lambdas["conv3"],
        "conv5": lambdas["conv4"],
        "conv6": lambdas["conv5"],
        "conv7": lambdas["conv6"],
        "conv8": lambdas["conv7"],
        "h1_conv": lambdas["conv8"],
        "h1_out": lambdas["h1_conv"],
        "route_conv": lambdas["conv8"],
        # h2_conv receives Concat([upsample(route_conv), conv5]) -> handled with per-branch scaling below!
        "h2_out": lambdas["h2_conv"],
    }

    quant_params: Dict[str, QuantizedLayerParams] = {}

    for hw_id, mod_name in IntegerYOLOv3TinySNN.LAYER_ORDER:
        has_cin = mod_name not in ("h1_out", "h2_out")
        if has_cin:
            blk: ConvBNReLU = getattr(model_eval, mod_name)
            conv = blk.conv
        else:
            conv = getattr(model_eval, mod_name)

        w_fp = conv.weight.detach().cpu().clone().float()
        b_fp = (
            conv.bias.detach().cpu().clone().float()
            if conv.bias is not None
            else torch.zeros(conv.out_channels, dtype=torch.float32)
        )

        if mod_name == "h2_conv":
            # Multi-branch Concat alignment:
            # Input channels [0 : C_route] have firing rate a_route / lambda_route
            # Input channels [C_route : C_route + C5] have firing rate a_5 / lambda_5
            c_route = model_eval.channel_cfg["route_conv"]
            lam_route = lambdas["route_conv"]
            lam_5 = lambdas["conv5"]
            lam_cat_ref = max(lam_route, lam_5)

            w_eff = w_fp.clone()
            w_eff[:, :c_route, :, :] *= lam_route / lam_cat_ref
            w_eff[:, c_route:, :, :] *= lam_5 / lam_cat_ref
            b_eff = b_fp / lam_cat_ref
            prev_lam = lam_cat_ref
        else:
            prev_lam = prev_lambda_map[mod_name]
            w_eff = w_fp
            b_eff = b_fp / prev_lam

        # Scale-Aware Quantization exact formulas:
        #   S_l      = (2^(n-1) - 1) / max(|W_l|)
        #   W_int    = clamp(round(W_l * S_l), -qmax, qmax)
        #   b_int    = round(b_l * S_l)
        #   V_th_int = round(V_th * S_l)
        max_abs_w = float(w_eff.abs().max().clamp(min=1e-8).item())
        scale_s = float(qmax / max_abs_w)

        w_int = torch.clamp(torch.round(w_eff * scale_s), -qmax, qmax).to(torch.int32)
        b_int_64 = torch.round(b_eff * scale_s).to(torch.int64)
        b_int = torch.clamp(b_int_64, -(1 << 31), (1 << 31) - 1).to(torch.int32)

        if has_cin:
            cur_lam = lambdas[mod_name]
            v_th_float = cur_lam / prev_lam
            v_th_int = max(1, int(round(v_th_float * scale_s)))
            dequant_scale = 1.0
        else:
            cur_lam = 1.0
            v_th_float = 0.0
            v_th_int = 0
            dequant_scale = float(prev_lam / scale_s)

        quant_params[mod_name] = QuantizedLayerParams(
            hw_layer_id=hw_id,
            module_name=mod_name,
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size[0],
            stride=conv.stride[0],
            padding=conv.padding[0],
            has_cin=has_cin,
            num_bits=num_bits,
            scale_s=scale_s,
            v_th_float=v_th_float,
            v_th_int=v_th_int,
            act_lambda=cur_lam,
            dequant_out_scale=dequant_scale,
            weight_int=w_int,
            bias_int=b_int,
        )

    return IntegerYOLOv3TinySNN(
        layer_params=quant_params,
        nc=model_eval.nc,
        num_anchors=model_eval.num_anchors,
        img_size=model_eval.img_size,
        channel_cfg=model_eval.channel_cfg,
    )

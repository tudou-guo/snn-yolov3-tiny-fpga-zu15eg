"""
FPGA Parameter & Golden Test Vector Exporter for Verilog / Vivado Hardware Verification.

Supports:
1. Raw 8-bit ROM (`layerX_w.mem`) & 32-bit Bias ROM (`layerX_b.mem`)
2. 1D Window-Packed ROMs (`layerX_w_packed72.mem` for 3x3, `layerX_w_packed32.mem` for 1x1)
3. 2D (P_IN x P_OUT) Parallel PE Array Wide-Word ROMs:
   - `layerX_w_2d_pe.mem`: packs `P_OUT * P_IN` kernels per row so the 2D PE array fetches
     all `P_IN * P_OUT` weights in a single BRAM clock cycle.
   - `layerX_b_2d_pe.mem`: packs `P_OUT` 32-bit biases (`P_OUT * 32` bits) per row.
   - Automatic Pipeline Cycle Balancing Solver ensuring `Cycles_l <= 200,000` for all 13 layers.
4. 5-Frame Continuous Video Stream Golden Reference `.txt` vectors & bit-exact verification.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from core.quantization_and_cin import IntegerYOLOv3TinySNN, QuantizedLayerParams


_HEX8_LUT = [f"{i:02X}" for i in range(256)]


def encode_twos_complement_hex(val: int, bit_width: int) -> str:
    mask = (1 << bit_width) - 1
    hex_digits = bit_width // 4
    return f"{int(val) & mask:0{hex_digits}X}"


def decode_twos_complement_hex(hex_str: str, bit_width: int) -> int:
    raw = int(hex_str.strip(), 16)
    sign_bit = 1 << (bit_width - 1)
    if raw & sign_bit:
        return raw - (1 << bit_width)
    return raw


def solve_layer_2d_parallelism(
    hw_id: str,
    spatial_hw: List[int],
    in_c: int,
    out_c: int,
    target_max_cycles: int = 200_000,
) -> Tuple[int, int, int]:
    """
    Determine (P_IN, P_OUT, mac_cycles) for a layer to guarantee:
        Cycles_l = (H * W * in_c * out_c) / (P_IN * P_OUT) <= target_max_cycles
    with exact divisibility (`in_c % P_IN == 0` and `out_c % P_OUT == 0`).
    """
    h, w = spatial_hw
    total_macs = h * w * in_c * out_c

    if hw_id == "layer1":
        # Unroll all output channels on Layer 1 -> 65536 * 3 = 196,608 cycles <= 200,000
        p_in, p_out = 1, out_c
        return p_in, p_out, total_macs // (p_in * p_out)

    in_divs = [d for d in range(4, in_c + 1, 4) if in_c % d == 0]
    out_divs = [d for d in range(4, out_c + 1, 4) if out_c % d == 0]

    best_pair = (in_divs[-1], out_divs[-1])
    best_pe_cost = best_pair[0] * best_pair[1]

    for pi in in_divs:
        for po in out_divs:
            cyc = total_macs // (pi * po)
            if cyc <= target_max_cycles and (pi * po) < best_pe_cost:
                best_pair = (pi, po)
                best_pe_cost = pi * po

    p_in, p_out = best_pair
    return p_in, p_out, total_macs // (p_in * p_out)


def pack_3x3_weights_72bit_hex(weight_int: torch.Tensor) -> List[str]:
    oc, ic, kh, kw = weight_int.shape
    assert (kh, kw) == (3, 3)
    w_u8 = (weight_int.detach().cpu().numpy().astype(np.int64) & 0xFF).reshape(oc * ic, 9)
    return ["".join(_HEX8_LUT[int(row[8 - j])] for j in range(9)) for row in w_u8]


def unpack_3x3_weights_72bit_hex(lines: List[str], out_c: int, in_c: int) -> torch.Tensor:
    assert len(lines) == out_c * in_c
    vals: List[int] = []
    for line in lines:
        word = int(line.strip(), 16)
        for i in range(9):
            b = (word >> (8 * i)) & 0xFF
            vals.append(b - 256 if (b & 0x80) else b)
    return torch.tensor(vals, dtype=torch.int32).view(out_c, in_c, 3, 3)


def pack_1x1_weights_32bit_hex(weight_int: torch.Tensor) -> List[str]:
    oc, ic, kh, kw = weight_int.shape
    assert (kh, kw) == (1, 1) and ic % 4 == 0
    w_u8 = (weight_int.detach().cpu().numpy().astype(np.int64) & 0xFF).reshape(oc * (ic // 4), 4)
    return ["".join(_HEX8_LUT[int(grp[3 - g])] for g in range(4)) for grp in w_u8]


def unpack_1x1_weights_32bit_hex(lines: List[str], out_c: int, in_c: int) -> torch.Tensor:
    assert len(lines) == out_c * (in_c // 4)
    vals: List[int] = []
    for line in lines:
        word = int(line.strip(), 16)
        for g in range(4):
            b = (word >> (8 * g)) & 0xFF
            vals.append(b - 256 if (b & 0x80) else b)
    return torch.tensor(vals, dtype=torch.int32).view(out_c, in_c, 1, 1)


def pack_2d_pe_weights_hex(weight_int: torch.Tensor, p_in: int, p_out: int) -> List[str]:
    """
    Pack [out_c, in_c, kH, kW] weights for a 2D (P_IN x P_OUT) PE array:
      - Depth = (out_c / p_out) * (in_c / p_in), address = oc_grp * (in_c/p_in) + ic_step
      - Within each word, PE index `pe_idx = po * p_in + pi` (po=0..p_out-1, pi=0..p_in-1):
          * 3x3 kernel: slice [(pe_idx * 72 + k * 8) +: 8] = weight[oc_grp*p_out + po, ic_step*p_in + pi, kH, kW]
          * 1x1 kernel: slice [(pe_idx * 8) +: 8]          = weight[oc_grp*p_out + po, ic_step*p_in + pi, 0, 0]
    """
    oc, ic, kh, kw = weight_int.shape
    assert oc % p_out == 0 and ic % p_in == 0, f"({oc}, {ic}) not divisible by ({p_out}, {p_in})"
    k_elems = kh * kw
    out_groups = oc // p_out
    in_steps = ic // p_in

    w_u8 = (weight_int.detach().cpu().numpy().astype(np.int64) & 0xFF).reshape(
        out_groups, p_out, in_steps, p_in, k_elems
    )
    # Reorder to [out_groups, in_steps, p_out, p_in, k_elems] -> flatten last 3 dims per row
    w_grouped = np.transpose(w_u8, (0, 2, 1, 3, 4)).reshape(out_groups * in_steps, p_out * p_in * k_elems)

    lines: List[str] = []
    n_bytes = p_out * p_in * k_elems
    for row in w_grouped:
        # MSB (n_bytes - 1) -> LSB (0) so Verilog word[idx*8 +: 8] == row[idx]
        lines.append("".join(_HEX8_LUT[int(row[n_bytes - 1 - b])] for b in range(n_bytes)))
    return lines


def pack_2d_pe_biases_hex(bias_int: torch.Tensor, p_out: int) -> List[str]:
    """
    Pack [out_c] int32 biases into `out_c / p_out` wide lines (`p_out * 32` bits per line):
      slice [po*32 +: 32] = bias[oc_grp*p_out + po] for po = 0 .. p_out - 1
    """
    oc = bias_int.numel()
    assert oc % p_out == 0
    b_arr = bias_int.detach().cpu().numpy().astype(np.int64).reshape(oc // p_out, p_out)
    lines: List[str] = []
    for grp in b_arr:
        lines.append("".join(encode_twos_complement_hex(int(grp[p_out - 1 - po]), 32) for po in range(p_out)))
    return lines


def _save_tensor_txt(filepath: str, tensor: torch.Tensor) -> List[int]:
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 4:
        assert arr.shape[0] == 1
        arr = arr[0]
    c, h, w = arr.shape
    np.savetxt(filepath, arr.reshape(c * h, w), fmt="%d", delimiter=" ", newline="\n")
    return [int(c), int(h), int(w)]


def _load_tensor_txt(filepath: str, shape_chw: List[int]) -> torch.Tensor:
    raw = np.loadtxt(filepath, dtype=np.int64)
    c, h, w = shape_chw
    return torch.from_numpy(raw.reshape(1, c, h, w)).to(torch.int32)


def export_fpga_artifacts(
    snn_model: IntegerYOLOv3TinySNN,
    video_frames_5_uint8: torch.Tensor,
    export_dir: str = "fpga_exports",
    warmup_steps: int = 8,
) -> Dict[str, Any]:
    if video_frames_5_uint8.shape[0] < 5:
        raise ValueError(f"Expected at least 5 consecutive frames, got {video_frames_5_uint8.shape[0]}.")
    frames_5 = video_frames_5_uint8[:5].to(device="cpu", dtype=torch.int32)

    os.makedirs(export_dir, exist_ok=True)
    golden_root = os.path.join(export_dir, "golden_vectors")
    os.makedirs(golden_root, exist_ok=True)

    topology_meta: Dict[str, Dict[str, Any]] = {
        "conv1": {"pool": "maxpool_k2_s2", "upsample": None, "input_source": "image_uint8", "spatial_hw": [256, 256]},
        "conv2": {"pool": "maxpool_k2_s2", "upsample": None, "input_source": "layer1_pool", "spatial_hw": [128, 128]},
        "conv3": {"pool": "maxpool_k2_s2", "upsample": None, "input_source": "layer2_pool", "spatial_hw": [64, 64]},
        "conv4": {"pool": "maxpool_k2_s2", "upsample": None, "input_source": "layer3_pool", "spatial_hw": [32, 32]},
        "conv5": {"pool": "maxpool_k2_s2_after_tap", "upsample": None, "input_source": "layer4_pool", "spatial_hw": [16, 16]},
        "conv6": {"pool": "maxpool_k2_s1_replicate_br", "upsample": None, "input_source": "layer5_pool", "spatial_hw": [8, 8]},
        "conv7": {"pool": None, "upsample": None, "input_source": "layer6_pool", "spatial_hw": [8, 8]},
        "conv8": {"pool": None, "upsample": None, "input_source": "layer7_spike", "spatial_hw": [8, 8]},
        "h1_conv": {"pool": None, "upsample": None, "input_source": "layer8_spike", "spatial_hw": [8, 8]},
        "h1_out": {"pool": None, "upsample": None, "input_source": "layer9_spike", "spatial_hw": [8, 8]},
        "route_conv": {"pool": None, "upsample": "nearest_2x", "input_source": "layer8_spike", "spatial_hw": [8, 8]},
        "h2_conv": {
            "pool": None,
            "upsample": None,
            "input_source": "concat(layer11_upsample2x, layer5_spike)",
            "spatial_hw": [16, 16],
        },
        "h2_out": {"pool": None, "upsample": None, "input_source": "layer12_spike", "spatial_hw": [16, 16]},
    }

    layers_cfg_list: List[Dict[str, Any]] = []
    vth_hex_lines: List[str] = []
    total_weight_bytes = 0
    total_bias_bytes = 0
    num_mem_files = 1

    for hw_id, mod_name in IntegerYOLOv3TinySNN.LAYER_ORDER:
        p: QuantizedLayerParams = snn_model.layer_params[mod_name]
        meta = topology_meta[mod_name]

        w_mem_name = f"{hw_id}_w.mem"
        b_mem_name = f"{hw_id}_b.mem"
        w_flat_u8 = (p.weight_int.detach().cpu().numpy().astype(np.int64).reshape(-1)) & 0xFF
        with open(os.path.join(export_dir, w_mem_name), "w", encoding="ascii", newline="\n") as fw:
            fw.write("\n".join(_HEX8_LUT[int(v)] for v in w_flat_u8) + "\n")

        if p.kernel_size == 3:
            packed_mem_name = f"{hw_id}_w_packed72.mem"
            packed_lines = pack_3x3_weights_72bit_hex(p.weight_int)
            packed_bit_width = 72
        else:
            packed_mem_name = f"{hw_id}_w_packed32.mem"
            packed_lines = pack_1x1_weights_32bit_hex(p.weight_int)
            packed_bit_width = 32

        with open(os.path.join(export_dir, packed_mem_name), "w", encoding="ascii", newline="\n") as fwp:
            fwp.write("\n".join(packed_lines) + "\n")

        b_flat = p.bias_int.detach().cpu().numpy().astype(np.int64).reshape(-1)
        with open(os.path.join(export_dir, b_mem_name), "w", encoding="ascii", newline="\n") as fb:
            fb.write("\n".join(encode_twos_complement_hex(int(v), 32) for v in b_flat) + "\n")

        # 2D PE Array Wide-Word Packing (Pipeline Cycle Balanced <= 200,000 cycles)
        p_in, p_out, mac_cycles = solve_layer_2d_parallelism(
            hw_id, meta["spatial_hw"], p.in_channels, p.out_channels, target_max_cycles=200_000
        )
        w_2d_name = f"{hw_id}_w_2d_pe.mem"
        b_2d_name = f"{hw_id}_b_2d_pe.mem"
        w_2d_lines = pack_2d_pe_weights_hex(p.weight_int, p_in=p_in, p_out=p_out)
        b_2d_lines = pack_2d_pe_biases_hex(p.bias_int, p_out=p_out)

        with open(os.path.join(export_dir, w_2d_name), "w", encoding="ascii", newline="\n") as fw2:
            fw2.write("\n".join(w_2d_lines) + "\n")
        with open(os.path.join(export_dir, b_2d_name), "w", encoding="ascii", newline="\n") as fb2:
            fb2.write("\n".join(b_2d_lines) + "\n")

        num_mem_files += 5
        vth_hex_lines.append(encode_twos_complement_hex(p.v_th_int, 32))
        total_weight_bytes += int(w_flat_u8.size)
        total_bias_bytes += int(b_flat.size * 4)

        layers_cfg_list.append(
            {
                "layer_id": hw_id,
                "module_name": mod_name,
                "spatial_hw": meta["spatial_hw"],
                "in_channels": p.in_channels,
                "out_channels": p.out_channels,
                "aligned_multiple_of_4": (p.out_channels % 4 == 0),
                "kernel_size": p.kernel_size,
                "stride": p.stride,
                "padding": p.padding,
                "has_cin": p.has_cin,
                "v_th_int": p.v_th_int,
                "v_th_hex_32b": encode_twos_complement_hex(p.v_th_int, 32),
                "v_th_float": round(p.v_th_float, 6),
                "scale_factor_S": round(p.scale_s, 6),
                "dequant_out_scale": round(p.dequant_out_scale, 8),
                "weight_bit_width": p.num_bits,
                "weight_mem_file": w_mem_name,
                "packed_weight_mem_file": packed_mem_name,
                "packed_word_bits": packed_bit_width,
                "pe_2d_p_in": p_in,
                "pe_2d_p_out": p_out,
                "pe_2d_mac_cycles": mac_cycles,
                "pe_2d_weight_mem_file": w_2d_name,
                "pe_2d_weight_word_bits": p_in * p_out * (72 if p.kernel_size == 3 else 8),
                "pe_2d_bias_mem_file": b_2d_name,
                "pe_2d_bias_word_bits": p_out * 32,
                "bias_mem_file": b_mem_name,
                "input_source": meta["input_source"],
                "post_pool": meta["pool"],
                "post_upsample": meta["upsample"],
            }
        )

    with open(os.path.join(export_dir, "thresholds_vth.mem"), "w", encoding="ascii", newline="\n") as fv:
        fv.write("\n".join(vth_hex_lines) + "\n")

    cin_res = snn_model.infer_video_stream_cin(frames_5, warmup_steps=warmup_steps, record_golden=True)
    golden_traces = cin_res["golden_traces"]

    golden_manifest_frames: List[Dict[str, Any]] = []
    for f_idx in range(5):
        frame_dir = os.path.join(golden_root, f"frame_{f_idx}")
        os.makedirs(frame_dir, exist_ok=True)
        img_shape = _save_tensor_txt(os.path.join(frame_dir, "raw_input_uint8.txt"), frames_5[f_idx : f_idx + 1])

        trace = golden_traces[f_idx]
        layer_files_info: Dict[str, Any] = {}
        for hw_id, mod_name in IntegerYOLOv3TinySNN.LAYER_ORDER:
            det = trace[hw_id]
            in_file = f"{hw_id}_in.txt"
            in_shape = _save_tensor_txt(os.path.join(frame_dir, in_file), det["in"])
            if snn_model.layer_params[mod_name].has_cin:
                spk_file = f"{hw_id}_spike_out.txt"
                vmem_file = f"{hw_id}_v_mem.txt"
                spk_shape = _save_tensor_txt(os.path.join(frame_dir, spk_file), det["spike_out"])
                vmem_shape = _save_tensor_txt(os.path.join(frame_dir, vmem_file), det["v_mem"])
                layer_files_info[hw_id] = {
                    "module_name": mod_name,
                    "has_cin": True,
                    "in_file": in_file,
                    "in_shape_chw": in_shape,
                    "spike_out_file": spk_file,
                    "spike_out_shape_chw": spk_shape,
                    "v_mem_file": vmem_file,
                    "v_mem_shape_chw": vmem_shape,
                }
            else:
                out_file = f"{hw_id}_conv_out.txt"
                out_shape = _save_tensor_txt(os.path.join(frame_dir, out_file), det["conv_out"])
                layer_files_info[hw_id] = {
                    "module_name": mod_name,
                    "has_cin": False,
                    "in_file": in_file,
                    "in_shape_chw": in_shape,
                    "conv_out_file": out_file,
                    "conv_out_shape_chw": out_shape,
                }

        golden_manifest_frames.append(
            {
                "frame_index": f_idx,
                "executed_timesteps": warmup_steps if f_idx == 0 else 1,
                "reset_before_frame": (f_idx == 0),
                "raw_input_file": f"frame_{f_idx}/raw_input_uint8.txt",
                "raw_input_shape_chw": img_shape,
                "layers": layer_files_info,
            }
        )

    hw_config = {
        "project": "FPGA Accelerator of YOLOv3-tiny SNN with 2D (P_IN x P_OUT) PE Array & CIN",
        "input_resolution": [3, snn_model.img_size, snn_model.img_size],
        "num_classes": snn_model.nc,
        "pe_channel_alignment": 4,
        "pipeline_cycle_budget": 200000,
        "max_layer_mac_cycles": max(l["pe_2d_mac_cycles"] for l in layers_cfg_list),
        "cin_protocol": {
            "frame_0_warmup_steps": warmup_steps,
            "subsequent_frame_steps": 1,
            "reset_between_continuous_frames": False,
            "soft_reset_type": "subtractive (V_mem = V_mem - spike_out * V_th_int)",
        },
        "memory_footprint_bytes": {
            "weight_rom_bytes_int8": total_weight_bytes,
            "bias_rom_bytes_int32": total_bias_bytes,
            "total_rom_kb": round((total_weight_bytes + total_bias_bytes) / 1024.0, 2),
        },
        "thresholds_mem_file": "thresholds_vth.mem",
        "layers": layers_cfg_list,
    }

    hw_cfg_path = os.path.join(export_dir, "hardware_config.json")
    with open(hw_cfg_path, "w", encoding="utf-8") as f_cfg:
        json.dump(hw_config, f_cfg, indent=2, ensure_ascii=False)

    manifest_path = os.path.join(golden_root, "golden_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f_man:
        json.dump(
            {
                "tensor_scan_order": "[C, H, W] row-major, W space-separated signed decimal integers per line",
                "frames": golden_manifest_frames,
            },
            f_man,
            indent=2,
            ensure_ascii=False,
        )

    return {
        "export_dir": os.path.abspath(export_dir),
        "hardware_config_path": os.path.abspath(hw_cfg_path),
        "golden_manifest_path": os.path.abspath(manifest_path),
        "num_mem_files": num_mem_files,
        "total_rom_kb": hw_config["memory_footprint_bytes"]["total_rom_kb"],
    }


def repack_existing_exports_for_2d_pe(export_dir: str = "fpga_exports") -> Dict[str, Any]:
    """
    Generate `layerX_w_2d_pe.mem` and `layerX_b_2d_pe.mem` in-place from an existing
    `fpga_exports/` directory without altering trained weights or `golden_vectors/`.
    """
    hw_cfg_path = os.path.join(export_dir, "hardware_config.json")
    with open(hw_cfg_path, "r", encoding="utf-8") as f:
        hw_cfg = json.load(f)

    for l_cfg in hw_cfg["layers"]:
        hw_id = l_cfg["layer_id"]
        out_c = l_cfg["out_channels"]
        in_c = l_cfg["in_channels"]
        k = l_cfg["kernel_size"]
        spatial_hw = l_cfg["spatial_hw"]

        with open(os.path.join(export_dir, l_cfg["weight_mem_file"]), "r", encoding="ascii") as fw:
            w_vals = [decode_twos_complement_hex(line, 8) for line in fw if line.strip()]
        with open(os.path.join(export_dir, l_cfg["bias_mem_file"]), "r", encoding="ascii") as fb:
            b_vals = [decode_twos_complement_hex(line, 32) for line in fb if line.strip()]

        w_tensor = torch.tensor(w_vals, dtype=torch.int32).view(out_c, in_c, k, k)
        b_tensor = torch.tensor(b_vals, dtype=torch.int32).view(out_c)

        p_in, p_out, mac_cycles = solve_layer_2d_parallelism(
            hw_id, spatial_hw, in_c, out_c, target_max_cycles=200_000
        )
        w_2d_name = f"{hw_id}_w_2d_pe.mem"
        b_2d_name = f"{hw_id}_b_2d_pe.mem"
        w_2d_lines = pack_2d_pe_weights_hex(w_tensor, p_in=p_in, p_out=p_out)
        b_2d_lines = pack_2d_pe_biases_hex(b_tensor, p_out=p_out)

        with open(os.path.join(export_dir, w_2d_name), "w", encoding="ascii", newline="\n") as fw2:
            fw2.write("\n".join(w_2d_lines) + "\n")
        with open(os.path.join(export_dir, b_2d_name), "w", encoding="ascii", newline="\n") as fb2:
            fb2.write("\n".join(b_2d_lines) + "\n")

        l_cfg["pe_2d_p_in"] = p_in
        l_cfg["pe_2d_p_out"] = p_out
        l_cfg["pe_2d_mac_cycles"] = mac_cycles
        l_cfg["pe_2d_weight_mem_file"] = w_2d_name
        l_cfg["pe_2d_weight_word_bits"] = p_in * p_out * (72 if k == 3 else 8)
        l_cfg["pe_2d_bias_mem_file"] = b_2d_name
        l_cfg["pe_2d_bias_word_bits"] = p_out * 32

    hw_cfg["pipeline_cycle_budget"] = 200_000
    hw_cfg["max_layer_mac_cycles"] = max(l["pe_2d_mac_cycles"] for l in hw_cfg["layers"])

    with open(hw_cfg_path, "w", encoding="utf-8") as f:
        json.dump(hw_cfg, f, indent=2, ensure_ascii=False)

    return hw_cfg


def verify_fpga_exports(
    snn_model: IntegerYOLOv3TinySNN,
    export_dir: str = "fpga_exports",
) -> Dict[str, Any]:
    hw_cfg_path = os.path.join(export_dir, "hardware_config.json")
    manifest_path = os.path.join(export_dir, "golden_vectors", "golden_manifest.json")

    with open(hw_cfg_path, "r", encoding="utf-8") as f:
        hw_cfg = json.load(f)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    decoded_weights: Dict[str, torch.Tensor] = {}
    decoded_biases: Dict[str, torch.Tensor] = {}
    decoded_vths: Dict[str, int] = {}

    for l_cfg in hw_cfg["layers"]:
        hw_id = l_cfg["layer_id"]
        mod_name = l_cfg["module_name"]
        out_c = l_cfg["out_channels"]
        in_c = l_cfg["in_channels"]
        k = l_cfg["kernel_size"]

        if out_c < 4 or out_c % 4 != 0:
            raise AssertionError(f"Hardware 4-channel alignment failed at {hw_id}: out_c={out_c}")
        if hw_id != "layer1" and (in_c < 4 or in_c % 4 != 0):
            raise AssertionError(f"Hardware 4-channel alignment failed at {hw_id}: in_c={in_c}")
        if l_cfg["pe_2d_mac_cycles"] > 200_000:
            raise AssertionError(f"Cycle budget > 200,000 violated at {hw_id}: {l_cfg['pe_2d_mac_cycles']}")

        w_path = os.path.join(export_dir, l_cfg["weight_mem_file"])
        wp_path = os.path.join(export_dir, l_cfg["packed_weight_mem_file"])
        b_path = os.path.join(export_dir, l_cfg["bias_mem_file"])

        with open(w_path, "r", encoding="ascii") as fw:
            w_vals = [decode_twos_complement_hex(line, 8) for line in fw if line.strip()]
        with open(wp_path, "r", encoding="ascii") as fwp:
            wp_lines = [line.strip() for line in fwp if line.strip()]
        with open(b_path, "r", encoding="ascii") as fb:
            b_vals = [decode_twos_complement_hex(line, 32) for line in fb if line.strip()]

        w_tensor = torch.tensor(w_vals, dtype=torch.int32).view(out_c, in_c, k, k)
        wp_tensor = (
            unpack_3x3_weights_72bit_hex(wp_lines, out_c, in_c)
            if k == 3
            else unpack_1x1_weights_32bit_hex(wp_lines, out_c, in_c)
        )
        b_tensor = torch.tensor(b_vals, dtype=torch.int32).view(out_c)

        ref_p = snn_model.layer_params[mod_name]
        assert torch.equal(w_tensor, ref_p.weight_int.cpu())
        assert torch.equal(wp_tensor, ref_p.weight_int.cpu())
        assert torch.equal(b_tensor, ref_p.bias_int.cpu())

        decoded_weights[hw_id] = wp_tensor
        decoded_biases[hw_id] = b_tensor
        decoded_vths[hw_id] = int(l_cfg["v_th_int"])

    golden_root = os.path.join(export_dir, "golden_vectors")
    v_mem_regs: Dict[str, torch.Tensor] = {}
    cfg_by_id = {l["layer_id"]: l for l in hw_cfg["layers"]}

    for frame_info in manifest["frames"]:
        f_idx = frame_info["frame_index"]
        steps = frame_info["executed_timesteps"]
        if frame_info["reset_before_frame"]:
            v_mem_regs.clear()

        raw_img = _load_tensor_txt(
            os.path.join(golden_root, frame_info["raw_input_file"]),
            frame_info["raw_input_shape_chw"],
        )

        for t in range(steps):
            def _hw_exec(hw_id: str, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                lc = cfg_by_id[hw_id]
                acc = F.conv2d(
                    x_in,
                    decoded_weights[hw_id],
                    decoded_biases[hw_id],
                    stride=lc["stride"],
                    padding=lc["padding"],
                )
                if not lc["has_cin"]:
                    return acc, acc
                if hw_id not in v_mem_regs:
                    v_mem_regs[hw_id] = torch.zeros_like(acc, dtype=torch.int32)
                v_acc = (v_mem_regs[hw_id].to(torch.int64) + acc.to(torch.int64)).clamp(
                    -(1 << 31), (1 << 31) - 1
                ).to(torch.int32)
                vth = decoded_vths[hw_id]
                spk = (v_acc >= vth).to(torch.int32)
                v_mem_regs[hw_id] = v_acc - spk * vth
                return spk, v_mem_regs[hw_id]

            l1_s, _ = _hw_exec("layer1", raw_img)
            l2_s, _ = _hw_exec("layer2", F.max_pool2d(l1_s, 2, 2))
            l3_s, _ = _hw_exec("layer3", F.max_pool2d(l2_s, 2, 2))
            l4_s, _ = _hw_exec("layer4", F.max_pool2d(l3_s, 2, 2))
            l5_s, _ = _hw_exec("layer5", F.max_pool2d(l4_s, 2, 2))
            l6_s, _ = _hw_exec("layer6", F.max_pool2d(l5_s, 2, 2))
            l6_p = F.max_pool2d(F.pad(l6_s, (0, 1, 0, 1), value=0), 2, 1)
            l7_s, _ = _hw_exec("layer7", l6_p)
            l8_s, _ = _hw_exec("layer8", l7_s)
            l9_s, _ = _hw_exec("layer9", l8_s)
            l10_out, _ = _hw_exec("layer10", l9_s)

            l11_s, _ = _hw_exec("layer11", l8_s)
            l11_up = l11_s.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            l12_in = torch.cat([l11_up, l5_s], dim=1)
            l12_s, _ = _hw_exec("layer12", l12_in)
            l13_out, _ = _hw_exec("layer13", l12_s)

            if t == steps - 1:
                frame_dir = os.path.join(golden_root, f"frame_{f_idx}")
                replay_spikes = {
                    "layer1": l1_s, "layer2": l2_s, "layer3": l3_s, "layer4": l4_s,
                    "layer5": l5_s, "layer6": l6_s, "layer7": l7_s, "layer8": l8_s,
                    "layer9": l9_s, "layer11": l11_s, "layer12": l12_s,
                }
                for hid, spk_ref in replay_spikes.items():
                    li = frame_info["layers"][hid]
                    assert torch.equal(spk_ref, _load_tensor_txt(os.path.join(frame_dir, li["spike_out_file"]), li["spike_out_shape_chw"]))
                    assert torch.equal(v_mem_regs[hid], _load_tensor_txt(os.path.join(frame_dir, li["v_mem_file"]), li["v_mem_shape_chw"]))
                for hid, conv_ref in (("layer10", l10_out), ("layer13", l13_out)):
                    li = frame_info["layers"][hid]
                    assert torch.equal(conv_ref, _load_tensor_txt(os.path.join(frame_dir, li["conv_out_file"]), li["conv_out_shape_chw"]))

    return {
        "mem_bit_exact_passed": True,
        "packed_72b_32b_exact_passed": True,
        "channel_4_alignment_passed": True,
        "golden_5_frames_bit_exact_passed": True,
        "verified_layers": len(hw_cfg["layers"]),
        "verified_frames": len(manifest["frames"]),
    }

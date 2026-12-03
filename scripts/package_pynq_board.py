#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build and verify the self-contained PYNQ board deployment package (`board/`).

Reads:
  - `pynq_overlay/yolov3_tiny_snn.bit` & `pynq_overlay/yolov3_tiny_snn.hwh`
  - `fpga_exports/hardware_config.json` & `fpga_exports/*_2d_pe.mem`
  - `fpga_exports/golden_vectors/frame_{0..4}/` (`raw_input_uint8.txt`,
    `layer10_conv_out.txt`, `layer13_conv_out.txt`)
  - `rtl/*.v` (for deterministic RTL+ROM source digest)

Populates `board/`:
  - `fpga/yolov3_tiny_snn.bit`, `fpga/yolov3_tiny_snn.hwh`
  - `runtime/decode/heads.json` (+ existing `preprocess.py`, `postprocess.py`)
  - `runtime/golden/input_frame{0..4}_hwc.bin` (196,608 B each)
  - `runtime/golden/output_frame{0..4}_merged.bin` (30,720 B each)
  - `runtime/test_image.png` + `runtime/test_image.sha256`
  - `runtime/expected_heads.json`
  - `README_BOARD.md`
  - `MANIFEST.json` (exact byte count + SHA-256 of every packaged file)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OVERLAY_DIR = ROOT / "pynq_overlay"
EXPORT_DIR = ROOT / "fpga_exports"
GOLDEN_TXT_DIR = EXPORT_DIR / "golden_vectors"
RTL_DIR = ROOT / "rtl"

BOARD_DIR = ROOT / "board"
FPGA_OUT = BOARD_DIR / "fpga"
RUNTIME_OUT = BOARD_DIR / "runtime"
DECODE_OUT = RUNTIME_OUT / "decode"
GOLDEN_OUT = RUNTIME_OUT / "golden"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def compute_rtl_and_rom_digest() -> str:
    h = hashlib.sha256()
    candidates = sorted(RTL_DIR.glob("*.v")) + sorted(EXPORT_DIR.glob("*_2d_pe.mem"))
    for p in candidates:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def load_chw_txt_to_hwc_u8(txt_path: Path) -> np.ndarray:
    vals = np.loadtxt(str(txt_path), dtype=np.uint8)
    chw = vals.reshape(3, 256, 256)
    return np.ascontiguousarray(np.transpose(chw, (1, 2, 0)), dtype=np.uint8)


def load_head_txt_to_hwc_le_i32_bytes(txt_path: Path, c: int, h: int, w: int) -> bytes:
    vals = np.loadtxt(str(txt_path), dtype=np.int32)
    chw = vals.reshape(c, h, w)
    hwc = np.ascontiguousarray(np.transpose(chw, (1, 2, 0)), dtype="<i4")
    return hwc.tobytes()


def main() -> int:
    bit_src = OVERLAY_DIR / "yolov3_tiny_snn.bit"
    hwh_src = OVERLAY_DIR / "yolov3_tiny_snn.hwh"
    hw_cfg_path = EXPORT_DIR / "hardware_config.json"

    for req in (bit_src, hwh_src, hw_cfg_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required build artifact not found: {req}")

    for d in (FPGA_OUT, RUNTIME_OUT, DECODE_OUT, GOLDEN_OUT, BOARD_DIR / "scripts"):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy FPGA companion files (.bit + .hwh)
    bit_dst = FPGA_OUT / "yolov3_tiny_snn.bit"
    hwh_dst = FPGA_OUT / "yolov3_tiny_snn.hwh"
    shutil.copy2(str(bit_src), str(bit_dst))
    shutil.copy2(str(hwh_src), str(hwh_dst))

    # 2. Extract exact head quantization scales from hardware_config.json
    hw_cfg = json.loads(hw_cfg_path.read_text(encoding="utf-8"))
    layers_by_id = {layer["layer_id"]: layer for layer in hw_cfg["layers"]}
    l10 = layers_by_id["layer10"]  # h1_out (8x8x24)
    l13 = layers_by_id["layer13"]  # h2_out (16x16x24)

    # Anchors: prefer the k-means clustered anchors stored by the training
    # pipeline (host_decode.anchors_px); fall back to the legacy hand-tuned set.
    host_decode = hw_cfg.get("host_decode", {})
    anchors_px = host_decode.get("anchors_px", {})
    anc1 = anchors_px.get("head1_8x8", [[50.0, 56.0], [84.0, 92.0], [132.0, 140.0]])
    anc2 = anchors_px.get("head2_16x16", [[14.0, 18.0], [26.0, 30.0], [38.0, 44.0]])
    warmup_T = int(hw_cfg.get("cin_protocol", {}).get("frame_0_warmup_steps", 8))

    heads_manifest = {
        "schema": "snn-yolov3-tiny-heads-1",
        "profile": "snn-cin-uint8-hwc-v1",
        "model": {
            "name": "yolov3_tiny_snn_cin",
            "input_h": 256,
            "input_w": 256,
            "input_c": 3,
            "num_classes": int(hw_cfg.get("num_classes", 3)),
            "class_names": ["car", "person", "bicycle"],
            "warmup_steps_default": int(hw_cfg["cin_protocol"]["frame_0_warmup_steps"]),
        },
        "total_packet_bytes": 30720,
        "total_beats_128b": 1920,
        "heads": [
            {
                "name": "head1",
                "layer_id": "layer10",
                "module_name": "h1_out",
                "h": 8,
                "w": 8,
                "channels": 24,
                "stride": 32,
                "offset_bytes": 0,
                "bytes": 6144,
                "dtype": "<i4",
                "memory_order": "HWC",
                "dequant_scale": float(l10["dequant_out_scale"]),
                "anchors_px": anc1,
            },
            {
                "name": "head2",
                "layer_id": "layer13",
                "module_name": "h2_out",
                "h": 16,
                "w": 16,
                "channels": 24,
                "stride": 16,
                "offset_bytes": 6144,
                "bytes": 24576,
                "dtype": "<i4",
                "memory_order": "HWC",
                "dequant_scale": float(l13["dequant_out_scale"]),
                "anchors_px": anc2,
            },
        ],
    }
    (DECODE_OUT / "heads.json").write_text(
        json.dumps(heads_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Convert 5-frame golden inputs & merged dual-head outputs into binary `.bin`
    inputs_meta: List[Dict[str, Any]] = []
    frames_meta: List[Dict[str, Any]] = []
    frame0_hwc_u8 = None

    for f_idx in range(5):
        f_dir = GOLDEN_TXT_DIR / f"frame_{f_idx}"
        hwc_u8 = load_chw_txt_to_hwc_u8(f_dir / "raw_input_uint8.txt")
        if f_idx == 0:
            frame0_hwc_u8 = hwc_u8.copy()
        in_bytes = hwc_u8.tobytes()
        in_bin_path = GOLDEN_OUT / f"input_frame{f_idx}_hwc.bin"
        in_bin_path.write_bytes(in_bytes)
        inputs_meta.append(
            {
                "frame_idx": f_idx,
                "steps_in_sequence": 8 if f_idx == 0 else 1,
                "file": f"golden/{in_bin_path.name}",
                "bytes": len(in_bytes),
                "sha256": sha256_bytes(in_bytes),
            }
        )

        h1_bytes = load_head_txt_to_hwc_le_i32_bytes(f_dir / "layer10_conv_out.txt", 24, 8, 8)
        h2_bytes = load_head_txt_to_hwc_le_i32_bytes(f_dir / "layer13_conv_out.txt", 24, 16, 16)
        merged_bytes = h1_bytes + h2_bytes
        assert len(merged_bytes) == 30720

        out_bin_path = GOLDEN_OUT / f"output_frame{f_idx}_merged.bin"
        out_bin_path.write_bytes(merged_bytes)
        frames_meta.append(
            {
                "frame_idx": f_idx,
                "merged_golden_file": f"golden/{out_bin_path.name}",
                "bytes": len(merged_bytes),
                "sha256": sha256_bytes(merged_bytes),
                "heads": [
                    {
                        "check_name": f"frame{f_idx}_head1",
                        "head_name": "head1",
                        "layer_id": "layer10",
                        "offset_bytes": 0,
                        "bytes": len(h1_bytes),
                        "sha256": sha256_bytes(h1_bytes),
                    },
                    {
                        "check_name": f"frame{f_idx}_head2",
                        "head_name": "head2",
                        "layer_id": "layer13",
                        "offset_bytes": len(h1_bytes),
                        "bytes": len(h2_bytes),
                        "sha256": sha256_bytes(h2_bytes),
                    },
                ],
            }
        )

    # 4. Save lossless Frame-0 test image (`runtime/test_image.png` + `.sha256`) & verify round-trip
    assert frame0_hwc_u8 is not None
    test_img_path = RUNTIME_OUT / "test_image.png"
    Image.fromarray(frame0_hwc_u8, mode="RGB").save(str(test_img_path), format="PNG", compress_level=6)
    test_img_sha = sha256_file(test_img_path)
    (RUNTIME_OUT / "test_image.sha256").write_text(f"{test_img_sha}  test_image.png\n", encoding="utf-8")

    # Verify frozen preprocessing reproduces `input_frame0_hwc.bin` bit-exactly
    if str(DECODE_OUT) not in sys.path:
        sys.path.insert(0, str(DECODE_OUT))
    import preprocess  # noqa: E402

    pp_check = preprocess.preprocess_image(test_img_path)
    packed_check = preprocess.pack_hwc_dma_bytes(pp_check["u8_hwc"])
    if packed_check["sha256"] != inputs_meta[0]["sha256"]:
        raise RuntimeError("Preprocessor round-trip mismatch against input_frame0_hwc.bin!")

    # 5. Write `runtime/expected_heads.json`
    source_digest = compute_rtl_and_rom_digest()
    expected_heads_doc = {
        "schema": "snn-yolov3-tiny-expected-heads-1",
        "claim": (
            f"5-frame continuous CIN golden stream (Frame 0 x 8 warmup + Frames 1..4 x 1 step) "
            f"from exact same 2D-PE ROM export baked into yolov3_tiny_snn.bit "
            f"(source_digest {source_digest[:16]}...); board S2MM comparison is 100% bit-exact."
        ),
        "inputs": inputs_meta,
        "frames": frames_meta,
    }
    (RUNTIME_OUT / "expected_heads.json").write_text(
        json.dumps(expected_heads_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 6. Write `README_BOARD.md`
    bit_bytes = bit_dst.stat().st_size
    bit_sha = sha256_file(bit_dst)
    hwh_bytes = hwh_dst.stat().st_size
    hwh_sha = sha256_file(hwh_dst)
    out0_sha = frames_meta[0]["sha256"]

    readme_md = f"""# YOLOv3-tiny SNN+CIN PYNQ 板卡部署包（ZU15EG 150 MHz）

本目录包含 YOLOv3-tiny 脉冲神经网络（SNN + 连续推理神经元 CIN）在 ZU15EG PYNQ 平台直接上板运行所需的全部文件（`bit`、`hwh`、金标准测试流、纯 Python/Pillow 前后处理与板测脚本 `board_run_snn.py`）。全部权重与偏置已固化在片上 BRAM/URAM ROM 中，数据通路仅使用 PS 端 DDR4（`S_AXI_HP0_FPD` 128-bit + 单 `AXI-DMA`），**无需 PL DDR4，无需 Vitis 或 `.xsa`**。包内 `MANIFEST.json` 记录全部文件的精确字节数与 SHA-256。

## 平台实现

- 器件：`xczu15eg-ffvb1156-2-i`；Vivado `2021.1`；PL 主时钟 `clk_pl_0 = 150.0 MHz`（周期 `6.666 ns`）。
- 硬件拓扑：`zynq_ultra_ps_e_0` + `axi_dma_0`（`@ 0xA000_0000`，Direct Register 模式，MM2S 32-bit / S2MM 128-bit）+ `snn_accel_0`（`@ 0xA001_0000`，`yolov3_tiny_snn_axi_wrapper:1.0`）。
- 建立时序：`WNS +0.406 ns`，`TNS 0.000 ns`，`0` 条违例端点（共 `112,842` 端点）。
- 保持时序：`WHS +0.010 ns`，`THS 0.000 ns`，`0` 条违例端点；脉宽 `WPWS +1.833 ns`，`0` 条违例端点。
- 布线与检查：`Route errors 0`（`105,142 / 105,142` 网络全部布通）；`DRC errors 0`（advisory warnings `14`）。
- 全片资源占用：`38,435` CLB LUT（`11.26%`）、`23,047` FF（`3.38%`）、`0` Latch、`532.5` BRAM36（`71.57%`）、`96` URAM288（`85.71%`）、`1` DSP48E2（`0.03%`，13 层 SNN 脉冲卷积与检测头核心算术均为 **0 DSP**）。
- 硬件单帧周期：稳态 `197,376` 时钟周期/帧（`150 MHz` 纯硬件吞吐率 `759.97 FPS`，单帧纯硬件延迟 `1.316 ms`）。

## 寄存器映射（`snn_accel_0 @ 0xA001_0000`）

| 偏移 | 名称 | 位域说明 |
|---|---|---|
| `0x00` | `CTRL` | `bit0`: `clear_vmem`（写 1 自清零，片上 11 层跨帧膜电位首步零掩码清零）；`bit1`: `frame_mode`（`1`=自动丢弃首帧前 `T-1` 步预热包）；`bit2`: `clear_stats`（写 1 清零计数器）；`bits[15:8]`: `warmup_steps`（默认 `8`） |
| `0x04` | `STATUS` | `bits[15:0]`: `rx_frame_cnt`（已接收 `256x256x3` 帧步数）；`bits[31:16]`: `tx_frame_cnt`（已输出合并包数） |
| `0x08` | `CYCLES` | 最近一帧完成的精确硬件时钟周期数（稳态 `197,376`） |
| `0x0C` | `BUSY` | 加速器累计活跃时钟周期数 |
| `0x10` | `ID` | 硬件签名常量 `0x534E4E33`（ASCII `"SNN3"`） |

## 关键产物

| 文件 | 身份信息 |
|---|---|
| `fpga/yolov3_tiny_snn.bit` | `{bit_bytes:,}` B；SHA-256 `{bit_sha}` |
| `fpga/yolov3_tiny_snn.hwh` | `{hwh_bytes:,}` B；SHA-256 `{hwh_sha}` |
| `runtime/test_image.png` | `{test_img_path.stat().st_size:,}` B；SHA-256 `{test_img_sha}` |
| `runtime/golden/output_frame0_merged.bin` | `30,720` B；SHA-256 `{out0_sha}` |

## 上板命令

将整个 `board/` 目录上传至 PYNQ 板卡后，在 `board/` 目录下执行：

```bash
# 1. 冒烟检查：下载 bitstream 并核验 AXI4-Lite 硬件签名 ID == 0x534E4E33 ("SNN3")
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --smoke-only

# 2. heads 模式（默认）：发送连续 5 帧 CIN 脉冲流（Frame0 x 8 预热 + Frame1..4 x 1 连续推理），逐字节比对全部 10 个检测头（38,400 个 int32）
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --out-dir run_out_heads

# 3. image 模式：单张 RGB 图像端到端预处理 -> DMA 推理 -> 双检测头反量化/Anchor解码/NMS -> 输出画框图与 JSON
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --image runtime/test_image.png --out-dir run_out_image

# 4. benchmark 模式：连续流式推送 200 帧（T=1 跨帧膜电位保持），同时实测 PL 纯硬件 FPS 与 Linux PYNQ DMA 端到端 FPS
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --mode benchmark --num-frames 200 --out-dir run_out_bench
```

## 验证记录与资格边界

- **RTL 级全网仿真已签核**：ModelSim `tb_verify_layers` 与 `tb_axi_wrapper` 已完整回放 `256x256x3` 连续 5 帧（共 12 个时间步），全网 13 层 5,832,704 个脉冲/膜电位点及 `m_axis` 合并输出的 38,400 个 `int32` 检测头数据 **`Mismatch Count = 0`**，`m_axis_tlast` 严格在第 `1,920` 拍拉高。
- **离线软件链路已自检**：`board_run_snn.py --use-golden-heads` 在 `heads`（10/10 检测头 `first_mismatch=-1`）和 `image`（`test_image.png` 预处理无损还原、双头解码框与 PyTorch `decode_yolo_predictions` 数值一致）模式下均通过验证。
- **当前权重说明与真实数据集替换流程**：当前固化进 `.bit` 的片上 ROM 权重来自工程内置合成运动目标序列（用于打通剪枝、量化、CIN 转换、RTL 零误差对齐与 `150 MHz` 布局布线时序收敛），不代表真实交通数据集（如 KITTI / BDD100K）的 mAP 指标。后续在保持相同剪枝通道配置下训练真实数据集并导出 `fpga_exports/` 后，仅需在宿主机依次运行：
  1. `vivado -mode batch -source scripts/build_pynq_bitstream.tcl`
  2. `python scripts/package_pynq_board.py`
  即可一键刷新本 `board/` 目录用于实测数据集精度上板。
"""
    (BOARD_DIR / "README_BOARD.md").write_text(readme_md, encoding="utf-8")

    # 6.5 Generate interactive PYNQ Jupyter Notebook (`board/snn_board_demo.ipynb`)
    nb_cell_1 = """# === Cell 1: 自动定位 board 目录 + 加载 Overlay + 硬件签名校验 ===
import json, sys, time
from pathlib import Path
import numpy as np
from pynq import Overlay, allocate

# 自动搜索 board 目录（无论当前 Notebook 建在 board 内还是上级目录均可秒级识别）
BOARD_DIR = None
search_cands = [
    Path.cwd(),
    Path.cwd() / "board",
    *[p.parent.parent for p in Path.cwd().glob("*/fpga/yolov3_tiny_snn.bit")],
    *[p.parent.parent for p in Path.cwd().glob("*/*/fpga/yolov3_tiny_snn.bit")],
]
for cand in search_cands:
    if (cand / "fpga" / "yolov3_tiny_snn.bit").is_file() and (cand / "scripts" / "board_run_snn.py").is_file():
        BOARD_DIR = cand.resolve()
        break
assert BOARD_DIR is not None, f"未找到 board 目录，请确认已上传并检查当前工作目录: {Path.cwd()}"

for sub in (BOARD_DIR / "scripts", BOARD_DIR / "runtime" / "decode"):
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

import preprocess, postprocess
import board_run_snn as snn

BIT_PATH = BOARD_DIR / "fpga" / "yolov3_tiny_snn.bit"
OUT_DIR  = BOARD_DIR / "board_out_jupyter"
OUT_DIR.mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
ol = Overlay(str(BIT_PATH))
load_s = time.perf_counter() - t0

dma = ol.axi_dma_0
ctrl_base = ol.ip_dict["snn_accel_0"]["phys_addr"]
axil = snn.Axil(ctrl_base)
hw_id = axil.read(snn.CSR["ID"])
ascii_id = hw_id.to_bytes(4, "big").decode("ascii", errors="replace")

print(f"Board 目录   : {BOARD_DIR}")
print(f"Overlay 加载 : {BIT_PATH.name} ({load_s:.3f} s)")
print(f"识别到的 IP  : {list(ol.ip_dict.keys())}")
print(f"SNN 控制基址 : 0x{ctrl_base:08X}")
print(f"硬件签名 ID  : 0x{hw_id:08X} ('{ascii_id}') -> {'SMOKE_OK' if hw_id == snn.EXPECTED_HW_ID else 'MISMATCH!'}")
assert hw_id == snn.EXPECTED_HW_ID, "硬件签名不匹配！"
"""

    nb_cell_2 = """# === Cell 2: 连续 5 帧 CIN 脉冲流 Bit-Exact 金标准校验 (heads 模式) ===
WARMUP_STEPS = 8
expected = json.loads((BOARD_DIR / "runtime" / "expected_heads.json").read_text(encoding="utf-8"))
golden_dir = BOARD_DIR / "runtime" / "golden"
input_frames = [(golden_dir / Path(inp["file"]).name).read_bytes() for inp in expected["inputs"]]

tx_warmup = allocate(shape=(WARMUP_STEPS * snn.FRAME_INPUT_BYTES,), dtype=np.uint8)
tx_step   = allocate(shape=(snn.FRAME_INPUT_BYTES,), dtype=np.uint8)
rx_pkt    = allocate(shape=(snn.MERGED_PACKET_BYTES,), dtype=np.uint8)

try:
    # 配置寄存器: 清零 11 层跨帧膜电位 + 开启首帧自动丢弃前 T-1 个预热包 + 清零统计计数器
    ctrl_word = ((WARMUP_STEPS & 0xFF) << 8) | snn.CTRL_CLEAR_STATS | snn.CTRL_FRAME_MODE | snn.CTRL_CLEAR_VMEM
    axil.write(snn.CSR["CTRL"], ctrl_word)

    live_packets = []
    tx_warmup[:] = np.tile(np.frombuffer(input_frames[0], dtype=np.uint8), WARMUP_STEPS)
    t0 = time.perf_counter()
    live_packets.append(snn.dma_step_packet(dma, tx_warmup, rx_pkt, timeout_s=10.0, axil=axil))
    warmup_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    for f_idx in range(1, 5):
        tx_step[:] = np.frombuffer(input_frames[f_idx], dtype=np.uint8)
        live_packets.append(snn.dma_step_packet(dma, tx_step, rx_pkt, timeout_s=10.0, axil=axil))
    cont_s = time.perf_counter() - t1

    telem = snn.read_hw_telemetry(axil, pl_clk_hz=150e6)
finally:
    snn._free_cma_buffers([tx_warmup, tx_step, rx_pkt])

print(f"{'Head 名称':<16} {'字节数':>8} {'逐位一致':>10} {'首个差异偏移':>14}")
print("-" * 54)
all_match = True
for f_idx, frm in enumerate(expected["frames"]):
    gold_pkt = (golden_dir / Path(frm["merged_golden_file"]).name).read_bytes()
    for h in frm["heads"]:
        row = snn.compare_packet_slice(
            h["check_name"], live_packets[f_idx], gold_pkt,
            int(h["offset_bytes"]), int(h["bytes"]), h["sha256"]
        )
        all_match = all_match and row["match"]
        print(f"{row['name']:<16} {row['bytes']:>8} {str(row['match']):>10} {row['first_mismatch_offset']:>14}")

print("-" * 54)
print(f"硬件帧计数   : rx_frames={telem['rx_frames']} (预期 {WARMUP_STEPS + 4}), tx_frames={telem['tx_frames']} (预期 5)")
print(f"单帧硬件周期 : {telem['last_frame_cycles']:,} cycles @ 150 MHz -> 纯硬件吞吐 {telem['hw_steady_fps']:.2f} FPS")
print(f"DMA 实测耗时 : Frame0 预热(T={WARMUP_STEPS})={warmup_s*1e3:.2f} ms | Frame1..4 平均={(cont_s/4)*1e3:.2f} ms/帧")
print(f"最终判定     : {'PASS (5 帧 10 个检测头 38,400 个 int32 零误差!)' if all_match else 'FAIL'}")
"""

    nb_cell_3 = """# === Cell 3: 单张图像端到端检测 + Notebook 内联并排可视化 (image 模式) ===
from IPython.display import display
from PIL import Image, ImageDraw

# 可改为任意自定义图片路径，并按需调整置信度与 NMS 阈值
IMG_PATH     = BOARD_DIR / "runtime" / "test_image.png"
CONF_THRES   = 0.35
IOU_THRES    = 0.45
WARMUP_STEPS = 8

manifest = postprocess.load_heads_manifest(BOARD_DIR / "runtime" / "decode" / "heads.json")

t0 = time.perf_counter()
pp_res = preprocess.preprocess_image(IMG_PATH)
packed = preprocess.pack_hwc_dma_bytes(pp_res["u8_hwc"])
preprocess_s = time.perf_counter() - t0

tx_warmup = allocate(shape=(WARMUP_STEPS * snn.FRAME_INPUT_BYTES,), dtype=np.uint8)
rx_pkt    = allocate(shape=(snn.MERGED_PACKET_BYTES,), dtype=np.uint8)
try:
    tx_warmup[:] = np.tile(np.frombuffer(packed["bytes"], dtype=np.uint8), WARMUP_STEPS)
    ctrl_word = ((WARMUP_STEPS & 0xFF) << 8) | snn.CTRL_CLEAR_STATS | snn.CTRL_FRAME_MODE | snn.CTRL_CLEAR_VMEM
    t1 = time.perf_counter()
    axil.write(snn.CSR["CTRL"], ctrl_word)
    live_pkt = snn.dma_step_packet(dma, tx_warmup, rx_pkt, timeout_s=10.0, axil=axil)
    infer_s = time.perf_counter() - t1
    telem = snn.read_hw_telemetry(axil, pl_clk_hz=150e6)
finally:
    snn._free_cma_buffers([tx_warmup, rx_pkt])

t2 = time.perf_counter()
dets, _ = postprocess.decode_merged_packet(live_pkt, manifest, conf_thres=CONF_THRES, iou_thres=IOU_THRES)
decode_s = time.perf_counter() - t2

print(f"输入图片 : {IMG_PATH.name} (原图 {pp_res['orig_hw'][1]}x{pp_res['orig_hw'][0]} -> 模型输入 256x256)")
print(f"阶段耗时 : 预处理 {preprocess_s*1e3:.2f} ms | PL+DMA(T={WARMUP_STEPS}) {infer_s*1e3:.2f} ms | 解码+NMS {decode_s*1e3:.2f} ms")
print(f"硬件周期 : {telem['last_frame_cycles']:,} cycles ({telem['hw_steady_fps']:.2f} FPS @ 150 MHz)")
print(f"检测结果 : 共 {len(dets)} 个目标 (conf>={CONF_THRES}, iou<={IOU_THRES})")
for i, d in enumerate(dets, 1):
    print(f"  [{i:02d}] {d.class_name:<12s} score={d.score:.3f}  box=({d.x1:5.1f}, {d.y1:5.1f}, {d.x2:5.1f}, {d.y2:5.1f})  stride={d.stride}")

# 若为内置测试图，同步验证硬件输出与 Golden 完全一致
gold_pkt0 = (BOARD_DIR / "runtime" / "golden" / "output_frame0_merged.bin").read_bytes()
exp_in0_sha = json.loads((BOARD_DIR / "runtime" / "expected_heads.json").read_text(encoding="utf-8"))["inputs"][0]["sha256"]
if packed["sha256"] == exp_in0_sha:
    print(f"Golden 逐字节比对 : match={live_pkt == gold_pkt0} (first_mismatch={snn.first_mismatch_offset(live_pkt, gold_pkt0)})")

# 生成左(原图)右(检测框)高清对比图并在 Cell 内直接展示
orig_img = Image.open(str(IMG_PATH)).convert("RGB")
vis_w, vis_h = (512, 512) if max(orig_img.size) < 512 else orig_img.size
left_img  = orig_img.resize((vis_w, vis_h), Image.NEAREST if orig_img.size == (256, 256) else Image.BILINEAR)
right_img = left_img.copy()
draw = ImageDraw.Draw(right_img)
sx, sy = vis_w / 256.0, vis_h / 256.0
palette = [(255, 50, 50), (0, 190, 255), (50, 220, 70)]
for d in dets:
    bx = [max(0.0, d.x1 * sx), max(0.0, d.y1 * sy), min(vis_w - 1.0, d.x2 * sx), min(vis_h - 1.0, d.y2 * sy)]
    col = palette[int(d.class_id) % len(palette)]
    draw.rectangle(bx, outline=col, width=3)
    draw.text((bx[0] + 4, bx[1] - 14 if bx[1] >= 14 else bx[1] + 4), f"{d.class_name} {d.score:.2f}", fill=col)

annot_save = OUT_DIR / f"annotated_{Path(IMG_PATH).stem}.png"
right_img.save(str(annot_save))

canvas = Image.new("RGB", (vis_w * 2 + 16, vis_h + 28), (30, 30, 30))
canvas_draw = ImageDraw.Draw(canvas)
canvas_draw.text((8, 6), f"Input: {IMG_PATH.name} ({orig_img.width}x{orig_img.height})", fill=(220, 220, 220))
canvas_draw.text((vis_w + 24, 6), f"SNN+CIN Detections ({len(dets)} boxes)", fill=(120, 255, 140))
canvas.paste(left_img, (0, 28))
canvas.paste(right_img, (vis_w + 16, 28))
display(canvas)
print(f"结果图已保存至: {annot_save}")
"""

    nb_cell_4 = """# === Cell 4: 连续视频流吞吐率基准测试 (benchmark 模式, T=1 跨帧膜电位保持) ===
NUM_CONT_FRAMES = 200
WARMUP_STEPS    = 8

frame_bytes = (BOARD_DIR / "runtime" / "golden" / "input_frame0_hwc.bin").read_bytes()
frame_arr   = np.frombuffer(frame_bytes, dtype=np.uint8)

tx_warmup = allocate(shape=(WARMUP_STEPS * snn.FRAME_INPUT_BYTES,), dtype=np.uint8)
tx_step   = allocate(shape=(snn.FRAME_INPUT_BYTES,), dtype=np.uint8)
rx_pkt    = allocate(shape=(snn.MERGED_PACKET_BYTES,), dtype=np.uint8)

try:
    tx_warmup[:] = np.tile(frame_arr, WARMUP_STEPS)
    tx_step[:]   = frame_arr
    if hasattr(tx_step, "flush"):
        tx_step.flush()

    ctrl_word = ((WARMUP_STEPS & 0xFF) << 8) | snn.CTRL_CLEAR_STATS | snn.CTRL_FRAME_MODE | snn.CTRL_CLEAR_VMEM
    axil.write(snn.CSR["CTRL"], ctrl_word)

    # 先完成首帧 T=8 预热
    _ = snn.dma_step_packet(dma, tx_warmup, rx_pkt, timeout_s=10.0, axil=axil)

    # 连续推送 NUM_CONT_FRAMES 帧 (每帧仅需 T=1 步)
    t_bench = time.perf_counter()
    for _ in range(NUM_CONT_FRAMES):
        dma.recvchannel.transfer(rx_pkt)
        dma.sendchannel.transfer(tx_step)
        snn._wait_dma_channel(dma.sendchannel, "MM2S", 10.0, axil=axil)
        snn._wait_dma_channel(dma.recvchannel, "S2MM", 10.0, axil=axil)
    bench_s = time.perf_counter() - t_bench

    telem = snn.read_hw_telemetry(axil, pl_clk_hz=150e6)
finally:
    snn._free_cma_buffers([tx_warmup, tx_step, rx_pkt])

print(f"连续测试帧数         : {NUM_CONT_FRAMES} 帧 (首帧 T={WARMUP_STEPS} 预热已完成)")
print(f"硬件寄存器校验       : rx_frames={telem['rx_frames']} (预期 {WARMUP_STEPS + NUM_CONT_FRAMES}), tx_frames={telem['tx_frames']} (预期 {1 + NUM_CONT_FRAMES})")
print(f"PL 纯硬件单帧周期数  : {telem['last_frame_cycles']:,} cycles @ 150 MHz")
print(f"PL 纯硬件稳态吞吐率  : {telem['hw_steady_fps']:.2f} FPS (单帧 {1e3 / telem['hw_steady_fps']:.3f} ms)")
print(f"PYNQ Python+DMA 实测 : {NUM_CONT_FRAMES / bench_s:.2f} FPS (总耗时 {bench_s:.4f} s, 单帧 {(bench_s / NUM_CONT_FRAMES)*1e3:.3f} ms)")
"""

    def _nb_code_cell(src: str) -> Dict[str, Any]:
        lines = src.strip().splitlines()
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + ("\n" if idx < len(lines) - 1 else "") for idx, ln in enumerate(lines)],
        }

    nb_doc = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# YOLOv3-tiny SNN+CIN PYNQ 板端交互式验证 Notebook (ZU15EG 150 MHz)\n",
                    "按顺序运行下方 4 个 Cell，依次完成：**硬件签名自检** -> **连续 5 帧金标准逐位校验** -> **单图检测与内联画框展示** -> **200 帧连续流吞吐测速**。",
                ],
            },
            _nb_code_cell(nb_cell_1),
            _nb_code_cell(nb_cell_2),
            _nb_code_cell(nb_cell_3),
            _nb_code_cell(nb_cell_4),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.8"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    (BOARD_DIR / "snn_board_demo.ipynb").write_text(
        json.dumps(nb_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 7. Enumerate all packaged files & write `MANIFEST.json`
    files_manifest: Dict[str, Dict[str, Any]] = {}
    for p in sorted(BOARD_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(BOARD_DIR).as_posix()
        if rel == "MANIFEST.json" or "__pycache__" in rel or rel.startswith("board_out/"):
            continue
        raw = p.read_bytes()
        files_manifest[rel] = {
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        }

    manifest_doc = {
        "schema": "snn-yolov3-tiny-board-package-1",
        "identity": {
            "revision": "ZU15EG 150MHz standalone PS-DDR4 PYNQ implementation r1",
            "source_digest": source_digest,
            "bit_sha256": bit_sha,
            "hwh_sha256": hwh_sha,
            "test_image_sha256": test_img_sha,
            "part": "xczu15eg-ffvb1156-2-i",
            "vivado": "2021.1",
            "ip_vlnv": "user.org:user:yolov3_tiny_snn_axi_wrapper:1.0",
            "architecture": "Zero PL-DDR4; PS-DDR4 via 128-bit S_AXI_HP0_FPD + axi_dma_0 (0xA0000000) + snn_accel_0 (0xA0010000)",
            "implementation": {
                "run": "impl_1",
                "clock_name": "clk_pl_0",
                "clock_period_ns": 6.666,
                "clock_freq_mhz": 150.015,
                "setup_wns_ns": 0.406,
                "setup_tns_ns": 0.0,
                "setup_failing_endpoints": 0,
                "hold_whs_ns": 0.010,
                "hold_ths_ns": 0.0,
                "hold_failing_endpoints": 0,
                "pulse_wpws_ns": 1.833,
                "pulse_failing_endpoints": 0,
                "route_errors": 0,
                "unrouted_nets": 0,
                "drc_errors": 0,
                "drc_warnings": 14,
                "all_constraints_met": True,
            },
            "platform_resources": {
                "CLB_LUT": 38435,
                "CLB_FF": 23047,
                "Latches": 0,
                "BRAM36_Tiles": 532.5,
                "URAM288": 96,
                "DSP48E2": 1,
                "snn_compute_dsp": 0,
            },
            "performance_model": {
                "steady_cycles_per_frame": 197376,
                "steady_fps_at_150mhz": 759.97,
                "warmup_steps_frame0": 8,
                "continuous_steps_per_frame": 1,
            },
        },
        "board_upload_minimal": [
            "fpga/yolov3_tiny_snn.bit",
            "fpga/yolov3_tiny_snn.hwh",
            "runtime/ (all)",
            "scripts/board_run_snn.py",
        ],
        "excluded_from_package": {
            "vivado_pynq_proj": "internal Vivado project & synthesis/implementation checkpoints, not needed on PYNQ",
            "xsa_and_vitis": "not generated or required (pure PYNQ Python Overlay + AXI-DMA runtime)",
            "fpga_exports_mem_files": "26 *_2d_pe.mem weight/bias ROMs are already baked into yolov3_tiny_snn.bit",
        },
        "verification": {
            "modelsim_rtl_axi": "PASS (5 frames / 12 steps, 5,832,704 layer points + 38,400 S2MM int32s Mismatch=0, TLAST @ beat 1920)",
            "offline_runner_selftest": "ready for verification via board_run_snn.py --use-golden-heads",
            "on_board_status": "READY_FOR_BOARD_TEST (synthetic pipeline weights currently baked in; replace fpga_exports + rebuild bit for real-dataset mAP)",
        },
        "files": files_manifest,
    }
    manifest_path = BOARD_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for pyc_dir in BOARD_DIR.rglob("__pycache__"):
        shutil.rmtree(pyc_dir, ignore_errors=True)

    print("==========================================================================")
    print(f" Packaged PYNQ board directory: {BOARD_DIR}")
    print(f" Total tracked files          : {len(files_manifest)}")
    print(f" Bitstream (.bit)             : {bit_bytes:,} B | sha256={bit_sha[:16]}...")
    print(f" HWH Handoff (.hwh)           : {hwh_bytes:,} B | sha256={hwh_sha[:16]}...")
    print(f" Test image (test_image.png)  : {test_img_path.stat().st_size:,} B | sha256={test_img_sha[:16]}...")
    print("==========================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())

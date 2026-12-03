# YOLOv3-tiny SNN+CIN PYNQ 板卡部署包（ZU15EG 150 MHz）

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
| `fpga/yolov3_tiny_snn.bit` | `28,700,876` B；SHA-256 `d5f36f71bb7b22b91f0572981e5db9e27b2e3bbeaeae3b7d65eda3a138af46a0` |
| `fpga/yolov3_tiny_snn.hwh` | `362,705` B；SHA-256 `636b1c1c47dce89944bd7417a11f46e6621a1e0ab39dd219168f0179ee96d546` |
| `runtime/test_image.png` | `115,185` B；SHA-256 `372083c6c90ba66fa52522f52626604632508329b3b5ad38b2e8af7ff3aefdc4` |
| `runtime/golden/output_frame0_merged.bin` | `30,720` B；SHA-256 `67104145b58efe9872084cf2c8ac02f90cc2a75a56e07823306bddf38f4e9248` |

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

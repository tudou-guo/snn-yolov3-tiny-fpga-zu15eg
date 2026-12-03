# YOLOv3-Tiny SNN+CIN FPGA 加速器架构说明

本文档详细记录本复现工程在算法剪枝量化、CIN 神经元模型、13 层无乘法全流水 Verilog RTL 以及 ZU15EG PYNQ 硬件接口上的具体实现细节。

> **致谢与来源**：本架构为学习复现 *Tianci Li et al., "An FPGA Accelerator Design of Spiking Neural Network for Energy-Efficient Object Detection," IEEE Trans. on Consumer Electronics, vol. 71, no. 2, pp. 5898–5907, May 2025 (DOI: 10.1109/TCE.2024.3502112)* 的个人工程实现。

---

## 1. 13 层固定硬件对齐通道与 2D PE 并行配置

所有卷积层输出通道均按 **4 通道对齐**（匹配硬件 PE 阵列粒度），通过为各层差异化分配 `P_IN × P_OUT` 二维并行度，使全网 13 层在统一流水线周期预算（`≤ 196,608` MAC cycles）下实现负载均衡（详细数值见 [`docs/hardware_config.json`](hardware_config.json)）：

| 层号 | 模块名 | 输入分辨率 | 通道变化 (`C_in → C_out`) | 卷积核 | 神经元 / 后处理 | 权重 ROM (INT8) |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| 1 | `conv1` | `256×256` | `3 → 8` | `3×3` | CIN + `MaxPool 2×2 s=2` | 216 B |
| 2 | `conv2` | `128×128` | `8 → 16` | `3×3` | CIN + `MaxPool 2×2 s=2` | 1.13 KB |
| 3 | `conv3` | `64×64` | `16 → 24` | `3×3` | CIN + `MaxPool 2×2 s=2` | 3.38 KB |
| 4 | `conv4` | `32×32` | `24 → 48` | `3×3` | CIN + `MaxPool 2×2 s=2` | 10.13 KB |
| 5 | `conv5` | `16×16` | `48 → 116` | `3×3` | CIN + Route 分支 + `MaxPool 2×2 s=2` | 48.94 KB |
| 6 | `conv6` | `8×8` | `116 → 112` | `3×3` | CIN + `MaxPool 2×2 s=1` | 114.19 KB |
| 7 | `conv7` | `8×8` | `112 → 364` | `3×3` | CIN | 358.31 KB |
| 8 | `conv8` | `8×8` | `364 → 128` | `1×1` | CIN | 45.50 KB |
| 9 | `h1_conv` | `8×8` | `128 → 32` | `3×3` | CIN | 36.00 KB |
| 10 | `h1_out` | `8×8` | `32 → 24` | `1×1` | 整数检测头 1 (`8×8×24`) | 0.75 KB |
| 11 | `route_conv` | `8×8 → 16×16` | `128 → 44` | `1×1` | CIN + `Upsample 2×` + `Concat(44+116=160)` | 5.50 KB |
| 12 | `h2_conv` | `16×16` | `160 → 64` | `3×3` | CIN | 90.00 KB |
| 13 | `h2_out` | `16×16` | `64 → 24` | `1×1` | 整数检测头 2 (`16×16×24`) | 1.50 KB |

- **全网片上 ROM 总计**：`732,696 B`（INT8 权重）+ `4,016 B`（INT32 偏置）= **`719.45 KB`**，完全驻留于片上 BRAM/URAM，推理期**零片外权重访存**。

---

## 2. CIN 神经元与无乘法脉冲卷积（`rtl/snn_cin_conv.v`）

- **首层直接编码**：第 1 层输入为 `uint8` 原始 RGB 像素（`256×256×3`），经过整型卷积后直接进入 CIN 神经元累加器。
- **隐藏层零乘法累加（0 DSP）**：第 2–13 层输入均为 1-bit 脉冲 `s ∈ {0, 1}`，硬件上直接使用多路选择/门控加法器（`s ? W_int : 0`），彻底省去全部 DSP 乘法器。
- **CIN 连续推理机制**：
  - 帧间膜电位 `V_mem` 常驻片上缓存，连续视频流处理时不跨帧复位；
  - 减法软复位：`if (V_mem >= V_th_int) { spike = 1; V_mem -= V_th_int; }`；
  - Frame 0 默认执行 `T=8` 步预热建立稳态，后续连续帧 `Frame 1..N` 每帧仅需 **`T=1`** 步即可输出双尺度检测头。

---

## 3. ZU15EG 系统互联与 AXI4-Lite CSR 协议（`rtl/yolov3_tiny_snn_axi_wrapper.v`）

- **无 PL-DDR4 极简拓扑**：
  - `zynq_ultra_ps_e_0` (`pl_clk0 = 150.0 MHz`)
  - `axi_dma_0` (`@ 0xA000_0000`，Direct Register 模式，MM2S 32-bit 输入帧流 / S2MM 128-bit 合并双检测头输出) 直连 `S_AXI_HP0_FPD` (128-bit PS DDR4)
  - `snn_accel_0` (`@ 0xA001_0000`，`user.org:user:yolov3_tiny_snn_axi_wrapper:1.0`)
- **输出合并帧格式**：每帧由硬件自动拼接 Head 1 (`8×8×24 = 1,536 int32 = 6,144 B`) 与 Head 2 (`16×16×24 = 6,144 int32 = 24,576 B`)，共 **`30,720 B`（`1,920` 拍 128-bit beat）**，`m_axis_tlast` 精确在第 `1,920` 拍拉高。

| CSR 偏移 | 名称 | 位域说明 |
| :---: | :--- | :--- |
| `0x00` | `CTRL` | `bit0`: `clear_vmem`（写 1 自清零，触发 11 层跨帧膜电位首步清零）；`bit1`: `frame_mode`（自动屏蔽首帧前 `T-1` 步预热输出）；`bit2`: `clear_stats`；`bits[15:8]`: `warmup_steps`（默认 `8`） |
| `0x04` | `STATUS` | `bits[15:0]`: `rx_frame_cnt`；`bits[31:16]`: `tx_frame_cnt` |
| `0x08` | `CYCLES` | 最近一帧完成的精确 PL 时钟周期数（稳态 `197,376`） |
| `0x0C` | `BUSY` | 加速器累计活跃时钟周期数 |
| `0x10` | `ID` | 硬件签名常量 `0x534E4E33`（ASCII `"SNN3"`） |

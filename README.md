# YOLOv3-Tiny SNN+CIN FPGA 加速器（XCZU15EG 论文学习复现）

> [!IMPORTANT]
> **学术学习复现声明（Non-Official Learning Reproduction）**
> 本项目是对 IEEE TCE 2025 论文 ***“An FPGA Accelerator Design of Spiking Neural Network for Energy-Efficient Object Detection”***（Tianci Li, Xiaofeng Huang, Yansong Li, Nemin Qiu, Haibing Yin, Chuang Zhu, Yuan Li, *IEEE Transactions on Consumer Electronics*, Vol. 71, No. 2, pp. 5898–5907, May 2025, DOI: [`10.1109/TCE.2024.3502112`](https://doi.org/10.1109/TCE.2024.3502112)）的**个人学习与工程复现实现（非原作者官方仓库）**，仅用于学术学习、算法验证与 FPGA 软硬协同技术交流。
>
> 核心算法思想（通道剪枝与 BN 融合、尺度感知伪量化、连续推理神经元 CIN）及全流水脉动阵列硬件设计思路均源自上述原论文，特此向原作者团队致以诚挚谢意！本仓库所有 PyTorch 代码、Verilog RTL、仿真测试台与 PYNQ 运行时均为基于论文原理独立编写实现，如在实验细节或复现精度上与原论文存在差异，均属复现者个人工程实现原因，请以原论文为准。

---

## 项目简介

本项目完整复现并落地了一套基于 **YOLOv3-tiny + 连续推理神经元（CIN, Continuous Inference Neuron）** 的脉冲神经网络目标检测 FPGA 硬件加速系统，目标平台为 **Xilinx Zynq UltraScale+ XCZU15EG (`xczu15eg-ffvb1156-2-i`)**：

- **全 13 层无乘法器 SNN 核心计算（0 DSP 脉冲卷积）**：利用脉冲事件 `0/1` 门控累加取代传统乘加运算，全片仅使用 **1 颗 DSP48E2（0.03%）**，13 层 SNN 卷积与检测头核心算术均为 **0 DSP**。
- **全片上权重量化存储 + 全流水线架构**：经 4 通道硬件对齐结构化剪枝（参数量 `8.67M → 0.73M`，压缩 **91.5%**）与 8-bit 尺度感知量化后，全网权重与偏置仅 **`719.45 KB`**，全部固化在片上 BRAM/URAM 中；无需 PL 外挂 DDR4，仅靠单路 `AXI-DMA`（PS `S_AXI_HP0_FPD` 128-bit）即可全速流式推理。
- **CIN 连续帧低步数推理**：首帧 `T=8` 步预热建立跨帧膜电位状态，后续连续视频帧每帧仅需 **`T=1`** 步（不复位膜电位，减法软复位 `V_mem -= spike * V_th`），在 **150 MHz** 下稳态周期 `197,376 cycles/frame`，纯硬件吞吐率达 **`759.97 FPS`（`1.316 ms/frame`）**。
- **逐比特闭环验证**：ModelSim 全网 13 层 5 帧（12 时间步）仿真共比对 **5,832,704 个脉冲/膜电位点**与 **38,400 个 `int32` 双检测头输出**，误差严格为 **`0`**（`Mismatch Count = 0`）。

---

## 系统全景流程

```mermaid
flowchart LR
    subgraph ALG["1. 算法剪枝、量化与 CIN 转换 (core/, models/, scripts/)"]
        A1["YOLOv3-tiny ANN\n256×256 / 8.67M"] --> A2["BN-γ L1 稀疏训练\n4 通道对齐剪枝\n0.73M (-91.5%)"]
        A2 --> A3["无损 Conv+BN 融合\n8-bit 尺度感知伪量化\nQCFS + Direct-CIN QAT"]
        A3 --> A4["2D-PE 打包导出\n719.45 KB .mem ROM\n+ 5 帧金标准向量"]
    end

    subgraph HW["2. 纯 Verilog-2001 全流水硬件加速器 (rtl/, tb/)"]
        B1["AXI4-Stream 32b 输入\nAXI4-Lite CSR (SNN3)"] --> B2["13 层全流水 SNN+CIN\n2D (P_IN×P_OUT) 无乘法 PE\n0 DSP 核心算术"]
        B2 --> B3["全片上 BRAM/URAM\nLineBuffer + 膜电位 + ROM\n150 MHz / 759.97 FPS"]
    end

    subgraph PYNQ["3. ZU15EG PYNQ 板端部署 (board/)"]
        C1["PS-DDR4 128b HP0\n单 AXI-DMA 零 PL-DDR"] --> C2["纯 Python/Pillow 前后处理\nAnchor 解码 + NMS"]
        C2 --> C3["heads 逐字节核验\n单图检测 / 200 帧压测"]
    end

    ALG --> HW --> PYNQ
```

---

## 复现实验与硬件实测指标

### 1. Vivado 2021.1 布局布线资源与时序（`xczu15eg-ffvb1156-2-i`，详见 `docs/reports/`）

| 指标项 | 实测使用量 | XCZU15EG 总量 | 占比 / 状态 |
| :--- | :---: | :---: | :--- |
| **CLB LUTs** | **38,464** | 341,280 | **11.27%** |
| **CLB Registers (FF)** | **23,148** | 682,560 | **3.39%**（`0` Latch） |
| **Block RAM Tile (BRAM36)** | **518.5** | 744 | **69.69%**（含全网权重/偏置 ROM） |
| **UltraRAM (URAM288)** | **96** | 112 | **85.71%** |
| **DSP48E2** | **1** | 3,528 | **0.03%**（13 层 SNN 核心算术 **0 DSP**） |
| **工作主频 / 建立时序** | `150.015 MHz` | `WNS = +0.284 ns` | **`TNS = 0.000 ns` / `0` 违例端点**（共 `112,893` 端点） |
| **脉宽与布线检查** | `WPWS = +1.833 ns` | `Route / DRC Errors = 0` | 全网 `100%` 布通 |
| **纯硬件稳态吞吐率** | `197,376 cycles/frame` | **`759.97 FPS`** | 单帧延迟 **`1.316 ms`**（`T=1` 连续帧） |

### 2. PASCAL VOC-3（`car / person / bicycle`，`256×256`）算法压缩与 `T=8` SNN 复现实验

| 阶段 / 方法 | 参数量 / ROM | `T` (时间步) | VOC-3 mAP@0.5 | 分类 AP@0.5 (`car / person / bicycle`) |
| :--- | :---: | :---: | :---: | :---: |
| Wide YOLOv3-tiny（Darknet 预训练 + L1-γ） | `8.67M` | ANN (FP32) | `59.25%` | `61.2% / 64.2% / 52.3%` |
| 4 通道硬件对齐剪枝 + ReLU 微调 | **`0.73M` (-91.5%)** | ANN (FP32) | `47.27%` | `49.3% / 51.0% / 41.5%` |
| Conv+BN 融合 + 8-bit 伪量化 QAT | `719.45 KB` ROM | ANN (QAT) | `45.55%` | `46.0% / 50.0% / 40.7%` |
| 纯解析 ANN→SNN 转换（`train_voc3_and_export.py`） | `719.45 KB` ROM | `T=8` | `0.09%` | 短时间步转换偏差严重（验证了短 `T` 必须配合感知训练） |
| Direct-CIN QAT 20 ep（`train_direct_cin_snn.py`） | `719.45 KB` ROM | `T=8` | `16.23%` | `16.3% / 22.2% / 10.2%` |
| **Fusion：继承权重 + QCFS 预适配 + Direct-CIN QAT（`train_fusion_snn.py`）** | **`719.45 KB` ROM** | **`T=8` 纯整数** | **`42.54%`** | **`43.3% / 43.3% / 41.1%`**（平均发放率 `17.85%`，CPU int32 与 GPU 逐比特一致） |

> 注：受限于个人学习复现所使用的公开数据集（PASCAL VOC 3 类静态图）与硬件低步数配置（`T=8`），上表仅反映本复现工程的实测结果，与原论文在脉冲相机高速数据集上的指标不可直接横向对比。

---

## 仓库目录结构

```text
snn-yolov3-tiny-fpga-zu15eg/
├── README.md                              # 项目说明、论文复现声明、致谢与全流程指南
├── LICENSE                                # MIT 开源协议
├── requirements.txt                       # PyTorch 算法与导出依赖
├── run_pipeline.py                        # 一键端到端复现流程（合成序列/标准 YOLO 数据集 -> 剪枝/量化/CIN -> FPGA 导出）
├── models/
│   └── yolov3_tiny_snn.py                 # 4 通道对齐 YOLOv3-tiny 网络结构、损失函数与双头解码器
├── core/
│   ├── pruning_and_fusion.py              # BN-γ L1 稀疏训练、硬件对齐结构化剪枝、无损 Conv+BN 折叠
│   └── quantization_and_cin.py            # 尺度感知 8-bit 伪量化、整数权重/偏置/阈值转换与 CIN 整数推理模型
├── export/
│   └── fpga_exporter.py                   # 2D-PE 打包 .mem ROM 导出器、5 帧金标准测试向量生成与自检
├── scripts/
│   ├── train_voc3_and_export.py           # VOC-3 论文完整流程训练、校准与 FPGA 导出脚本
│   ├── train_fusion_snn.py                # 权重继承 + QCFS + Direct-CIN QAT 融合训练（T=8 达 42.54% mAP50）
│   ├── train_direct_cin_snn.py            # Direct-CIN 三角代理梯度 QAT 训练脚本
│   ├── verify_conversion_math.py          # BN 折叠、量化与 CIN 转换数学等价性验证脚本
│   ├── package_pynq_board.py              # 一键打包 PYNQ 板端部署目录
│   ├── build_pynq_bitstream.tcl           # Vivado 2021.1 一键封装 IP、搭建 BD、综合布线并导出 .bit/.hwh
│   ├── run_vivado_synth.tcl               # Vivado OOC 综合与 150/200 MHz 时序检查脚本
│   └── zu15eg_ps_preset.tcl               # XCZU15EG PS8 硬件配置预设（纯 PS-DDR4，无 PL-DDR）
├── rtl/                                   # 纯 Verilog-2001 可综合 13 层 YOLOv3-tiny SNN+CIN 硬件源码
│   ├── line_buffer_3x3.v                  # 3×3 流式行缓存
│   ├── snn_cin_conv.v                     # 2D (P_IN×P_OUT) 无乘法脉冲门控 PE 阵列 + CIN 减法软复位神经元
│   ├── spike_maxpool_2x2.v                # 脉冲 OR 门 2×2 MaxPool
│   ├── upsample_concat.v                  # 2× 最近邻上采样与通道拼接
│   ├── yolo_head_1x1.v                    # 1×1 检测头累加器
│   ├── yolov3_tiny_snn_top.v              # 13 层全流水 SNN+CIN 顶层模块
│   └── yolov3_tiny_snn_axi_wrapper.v      # AXI4-Stream (32b MM2S / 128b S2MM) + AXI4-Lite CSR 封装 (ID="SNN3")
├── tb/                                    # 逐比特零误差 Verilog 测试平台
│   ├── tb_verify_layers.v                 # 单层与级联单元验证
│   ├── tb_yolov3_tiny_snn.v               # 全网 13 层 5 帧（12 步）连续 CIN 验证
│   └── tb_axi_wrapper.v                   # AXI4-Stream + AXI4-Lite 端到端协议与数据核验
├── sim/
│   ├── run_modelsim.do                    # ModelSim 批处理仿真脚本
│   └── run_vivado_sim.tcl                 # Vivado XSim 自动化仿真脚本
├── board/                                 # PYNQ-ZU15EG 板端运行驱动与交互式演示
│   ├── README_BOARD.md                    # 板端 CSR 寄存器表与上板命令说明
│   ├── snn_board_demo.ipynb               # PYNQ Jupyter 交互式演示 Notebook
│   ├── scripts/board_run_snn.py           # PYNQ AXI-DMA 推理、逐字节金标准核验与 200 帧吞吐压测脚本
│   └── runtime/decode/                    # 纯 Pillow+NumPy 256×256 预处理与双头反量化/Anchor/NMS 后处理
└── docs/
    ├── ARCHITECTURE.md                    # 硬件架构、13 层固定通道表、2D PE 并行度与 CSR 协议深度文档
    ├── RELEASE_ASSETS.md                  # GitHub Releases 二进制产物（.bit/.hwh/金标准包）使用说明
    ├── hardware_config.json               # 13 层量化与 2D-PE 周期预算完整配置表
    └── reports/                           # Vivado 2021.1 布局布线资源与时序实测报告
```

---

## 快速开始

### 1. 算法训练、剪枝、量化与 FPGA `.mem` 导出（PC / GPU）

```bash
pip install -r requirements.txt

# 方式 A：使用内置合成运动目标序列一键跑通完整流程并导出 fpga_exports/（零外部数据依赖）
python run_pipeline.py

# 方式 B：在 PASCAL VOC (car/person/bicycle) 上运行完整剪枝 + 量化 + 导出流程
python scripts/train_voc3_and_export.py --voc-root /path/to/VOCdevkit

# 方式 C：运行权重继承 + QCFS + Direct-CIN 融合训练（短时间步 T=8 精度恢复至 42.54% mAP50）
python scripts/train_fusion_snn.py --ann-ckpt checkpoints/stage1c_fixed_voc3.pt --T 8

# 可选：验证 Conv+BN 融合与 CIN 转换数学等价性
python scripts/verify_conversion_math.py
```

### 2. RTL 逐比特仿真验证（ModelSim / Vivado XSim）

先生成 `fpga_exports/`（或从 GitHub Releases 解压 `.mem` 与金标准向量），然后在仓库根目录运行：

```bash
# ModelSim 批处理验证（tb_verify_layers + tb_yolov3_tiny_snn，5 帧 12 步 Mismatch=0）
vsim -c -do sim/run_modelsim.do

# 或使用 Vivado XSim
vivado -mode batch -source sim/run_vivado_sim.tcl
```

### 3. 从纯 RTL 一键重建 ZU15EG 比特流（Vivado 2021.1）

```bash
# 可选：先跑 OOC 综合检查 150/200 MHz 时序
vivado -mode batch -source scripts/run_vivado_synth.tcl

# 一键封装 IP、创建 Block Design、综合布局布线并导出 pynq_overlay/yolov3_tiny_snn.{bit,hwh}
vivado -mode batch -source scripts/build_pynq_bitstream.tcl

# 打包完整板端部署目录
python scripts/package_pynq_board.py
```

### 4. PYNQ-ZU15EG 上板运行

将自编译或从 **GitHub Releases** 下载的 `yolov3_tiny_snn.bit` 与 `yolov3_tiny_snn.hwh` 放入 `board/fpga/`（详见 [`docs/RELEASE_ASSETS.md`](docs/RELEASE_ASSETS.md) 与 [`board/README_BOARD.md`](board/README_BOARD.md)）：

```bash
cd board

# 1. 硬件签名冒烟测试（验证 AXI-Lite ID == 0x534E4E33 "SNN3"）
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --smoke-only

# 2. 单图端到端推理与画框输出
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --image test.jpg --out-dir run_out_image

# 3. 连续 200 帧 CIN (T=1) 吞吐率压测
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --mode benchmark --num-frames 200 --out-dir run_out_bench
```

---

## 致谢与论文引用（Acknowledgements & Citation）

本项目是在研读与学习以下论文的基础上完成的独立开源工程复现。衷心感谢杭州电子科技大学、北京邮电大学及北京大学研究团队在低功耗 SNN 目标检测 FPGA 加速器方向上的开创性工作：

> **Tianci Li, Xiaofeng Huang, Yansong Li, Nemin Qiu, Haibing Yin, Chuang Zhu, and Yuan Li**, *"An FPGA Accelerator Design of Spiking Neural Network for Energy-Efficient Object Detection,"* **IEEE Transactions on Consumer Electronics**, vol. 71, no. 2, pp. 5898–5907, May 2025. DOI: [`10.1109/TCE.2024.3502112`](https://doi.org/10.1109/TCE.2024.3502112).

如果您在研究或项目中使用了原论文的思想、方法或架构，请务必引用原论文：

```bibtex
@article{li2025fpga_snn_od,
  author  = {Li, Tianci and Huang, Xiaofeng and Li, Yansong and Qiu, Nemin and Yin, Haibing and Zhu, Chuang and Li, Yuan},
  title   = {An FPGA Accelerator Design of Spiking Neural Network for Energy-Efficient Object Detection},
  journal = {IEEE Transactions on Consumer Electronics},
  volume  = {71},
  number  = {2},
  pages   = {5898--5907},
  year    = {2025},
  month   = may,
  doi     = {10.1109/TCE.2024.3502112}
}
```

---

## 开源协议

本复现工程源码采用 [MIT License](LICENSE) 开源，仅供学习与研究交流使用。

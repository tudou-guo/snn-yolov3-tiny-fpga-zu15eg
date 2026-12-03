# 二进制部署产物说明（GitHub Releases）

为保持 Git 仓库轻量清晰，本仓库仅包含纯源码（PyTorch 算法与导出脚本、纯 Verilog-2001 RTL 与测试台、Vivado Tcl 重建脚本、PYNQ 板端运行脚本与文档）。以下较大的二进制部署产物建议通过 **GitHub Releases** 分发，或在本地按 `README.md` 步骤一键重新生成：

| 文件 / 压缩包 | 大小 | 说明 | 放置路径 | 生成方式 |
| :--- | :---: | :--- | :--- | :--- |
| `yolov3_tiny_snn.bit` | ~27.4 MB | XCZU15EG 150 MHz 比特流（全部 26 份 `.mem` 权重/偏置 ROM 已固化在片上 BRAM/URAM） | `board/fpga/yolov3_tiny_snn.bit` | `vivado -mode batch -source scripts/build_pynq_bitstream.tcl` |
| `yolov3_tiny_snn.hwh` | ~354 KB | 对应比特流的 Vivado 硬件交接文件（PYNQ Overlay 必需） | `board/fpga/yolov3_tiny_snn.hwh` | 同上，随 `.bit` 自动导出 |
| `board_golden_bundle.zip` *(可选)* | ~1.2 MB | 5 帧连续 CIN 金标准输入/输出流（`board/runtime/golden/`、`expected_heads.json`、`test_image.png`） | 解压至 `board/runtime/` | `python scripts/package_pynq_board.py` |
| `fpga_exports_mem_2d_pe.zip` *(可选)* | ~300 KB | 26 份 2D-PE 打包 `.mem` 权重/偏置 ROM（用于不重训直接跑仿真或 Vivado 综合） | 解压至 `fpga_exports/` | `python run_pipeline.py` 或 `scripts/train_voc3_and_export.py` |

## 板端最小运行步骤（PYNQ-ZU15EG）

从 GitHub Releases 下载上述 `.bit`、`.hwh`（及可选金标准包）放到 `board/` 对应位置后，在开发板 `board/` 目录下执行：

```bash
# 1. 硬件签名冒烟测试（验证 ID == 0x534E4E33 "SNN3"）
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --smoke-only

# 2. 单图端到端推理
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --image test.jpg --out-dir run_out_image

# 3. 200 帧连续 CIN (T=1) 吞吐率实测
sudo python3 scripts/board_run_snn.py --bitstream fpga/yolov3_tiny_snn.bit --hwh fpga/yolov3_tiny_snn.hwh --mode benchmark --num-frames 200 --out-dir run_out_bench
```

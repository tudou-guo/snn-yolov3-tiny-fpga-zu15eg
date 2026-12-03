# =============================================================================
# ModelSim SE-64 Batch Verification Script
# Usage (from repository root):
#   vsim -c -do sim/run_modelsim.do
# =============================================================================

if {[file exists work]} {
    vdel -lib work -all
}
vlib work

vlog rtl/line_buffer_3x3.v \
     rtl/snn_cin_conv.v \
     rtl/spike_maxpool_2x2.v \
     rtl/upsample_concat.v \
     rtl/yolo_head_1x1.v \
     rtl/yolov3_tiny_snn_top.v \
     tb/tb_verify_layers.v \
     tb/tb_yolov3_tiny_snn.v

echo ">>> [1/2] Running Module & Cascade Verification (tb_verify_layers)..."
vsim -c work.tb_verify_layers -do "run -all"

echo ">>> [2/2] Running Full 13-Layer YOLOv3-tiny SNN 5-Frame Verification (tb_yolov3_tiny_snn)..."
vsim -c work.tb_yolov3_tiny_snn -do "run -all"

quit -f

# ==============================================================================
# File: scripts/run_vivado_synth.tcl
# Description:
#   Automated Vivado Non-Project Out-of-Context (OOC) Batch Synthesis & Timing
#   Verification Script for `yolov3_tiny_snn_axi_wrapper`.
#
#   Target Device:
#     `xczu15eg-ffvb1156-2-i` (Zynq UltraScale+ MPSoC ZU15EG platform).
#
#   Usage (from repository root):
#     vivado -mode batch -nojournal -log vivado_synth_reports/vivado_synth.log \
#            -source scripts/run_vivado_synth.tcl
# ==============================================================================

set rpt_dir "vivado_synth_reports"
file mkdir $rpt_dir

puts "=========================================================================="
puts " (Vivado Batch Synthesis) YOLOv3-tiny SNN+CIN Accelerator AXI IP Wrapper"
puts "=========================================================================="

# ------------------------------------------------------------------------------
# 1. Select Target Zynq UltraScale+ Device (`xczu15eg-ffvb1156-2-i`)
# ------------------------------------------------------------------------------
set preferred_part "xczu15eg-ffvb1156-2-i"
if {[llength [get_parts $preferred_part]] > 0} {
    set target_part $preferred_part
} elseif {[llength [get_parts xczu9eg-*]] > 0} {
    set target_part [lindex [get_parts xczu9eg-*] 0]
} elseif {[llength [get_parts xczu*]] > 0} {
    set target_part [lindex [get_parts xczu*] 0]
} else {
    set target_part [lindex [get_parts xc7z*] 0]
}
puts " -> Selected Target FPGA Part : $target_part"

set_part $target_part

# ------------------------------------------------------------------------------
# 2. Read Synthesizable RTL & 2D-PE Packed Weight/Bias `.mem` Initialization Files
# ------------------------------------------------------------------------------
set rtl_files [list \
    "rtl/line_buffer_3x3.v" \
    "rtl/snn_cin_conv.v" \
    "rtl/spike_maxpool_2x2.v" \
    "rtl/upsample_concat.v" \
    "rtl/yolo_head_1x1.v" \
    "rtl/yolov3_tiny_snn_top.v" \
    "rtl/yolov3_tiny_snn_axi_wrapper.v" \
]

foreach vf $rtl_files {
    puts " -> Reading Verilog RTL: $vf"
    read_verilog $vf
}

set mem_files [lsort [glob -nocomplain "fpga_exports/*_2d_pe.mem"]]
puts " -> Registering [llength $mem_files] packed 2D-PE .mem ROM files..."
if {[llength $mem_files] > 0} {
    read_mem $mem_files
}

# ------------------------------------------------------------------------------
# 3. Create & Read Clock Constraint XDC (200 MHz = 5.000 ns matching ZU15EG NPU clk)
# ------------------------------------------------------------------------------
set xdc_file "$rpt_dir/snn_axi_timing.xdc"
set fp [open $xdc_file "w"]
puts $fp "# Primary Accelerator Clock Constraint: 200.0 MHz (5.000 ns)"
puts $fp "create_clock -period 5.000 -name aclk \[get_ports aclk\]"
close $fp

read_xdc $xdc_file

# ------------------------------------------------------------------------------
# 4. Run Out-of-Context (OOC) Hardware Synthesis
#    (`-mode out_of_context` synthesizes AXI wrapper as an internal Zynq PL IP
#     core without inserting synthetic package IBUF/OBUF pads on AXI buses)
# ------------------------------------------------------------------------------
puts " -> Starting synth_design on top module `yolov3_tiny_snn_axi_wrapper`..."
synth_design \
    -top yolov3_tiny_snn_axi_wrapper \
    -part $target_part \
    -mode out_of_context \
    -flatten_hierarchy rebuilt

# ------------------------------------------------------------------------------
# 5. Export Utilization, RAM/URAM Mapping, and Timing Summary Reports
# ------------------------------------------------------------------------------
puts " -> Writing hardware resource & RAM inference reports..."
report_utilization \
    -file "$rpt_dir/utilization_summary.rpt"

report_utilization \
    -hierarchical \
    -hierarchical_depth 3 \
    -file "$rpt_dir/utilization_hierarchical.rpt"

report_ram_utilization \
    -detail \
    -file "$rpt_dir/ram_utilization.rpt"

# 5a. Timing Summary @ 200 MHz (5.000 ns — ZU15EG `clk_wiz_npu` target)
puts " -> Evaluating Timing Summary @ 200 MHz (period = 5.000 ns)..."
report_timing_summary \
    -delay_type max \
    -report_unconstrained \
    -check_timing_verbose \
    -max_paths 10 \
    -file "$rpt_dir/timing_summary_200mhz.rpt"

set tp_200 [get_timing_paths -max_paths 1 -setup]
set wns_200 [get_property SLACK $tp_200]

# 5b. Timing Summary @ 150 MHz (6.667 ns — Paper target frequency)
puts " -> Evaluating Timing Summary @ 150 MHz (period = 6.667 ns)..."
create_clock -period 6.667 -name aclk [get_ports aclk]
report_timing_summary \
    -delay_type max \
    -report_unconstrained \
    -check_timing_verbose \
    -max_paths 10 \
    -file "$rpt_dir/timing_summary_150mhz.rpt"

set tp_150 [get_timing_paths -max_paths 1 -setup]
set wns_150 [get_property SLACK $tp_150]

# Restore 200 MHz constraint before saving synthesized checkpoint
create_clock -period 5.000 -name aclk [get_ports aclk]
write_checkpoint -force "$rpt_dir/yolov3_tiny_snn_axi_wrapper_synth.dcp"

puts "=========================================================================="
puts " (Vivado Batch Synthesis Summary)"
puts "   Target Part            : $target_part"
puts "   Top Module             : yolov3_tiny_snn_axi_wrapper"
puts "   WNS @ 150 MHz (6.667ns): ${wns_150} ns"
puts "   WNS @ 200 MHz (5.000ns): ${wns_200} ns"
puts "   Reports Directory      : $rpt_dir/"
puts "=========================================================================="
exit 0

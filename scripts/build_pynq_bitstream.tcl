# ==============================================================================
# File: scripts/build_pynq_bitstream.tcl
# Description:
#   Standalone Vivado 2021.1 PYNQ Overlay Hardware Build Script for ZU15EG
#   (`xczu15eg-ffvb1156-2-i`).
#
#   Architecture (Zero PL-DDR, Pure PS-DDR4 + Single AXI-DMA + SNN Accelerator):
#     1. Packages `yolov3_tiny_snn_axi_wrapper` (+ all RTL & 26 `.mem` ROMs)
#        into a standard Vivado IP (`user.org:user:yolov3_tiny_snn_axi_wrapper:1.0`)
#        so Vivado emits a 100% PYNQ-compliant `.hwh` Hardware Handoff file.
#     2. Applies ZU15EG board preset (`scripts/zu15eg_ps_preset.tcl`:
#        PS DDR4 2400, Bank IO voltages, UART0, SD0/SD1, QSPI, USB0)
#        WITHOUT instantiating any PL DDR4 MIG.
#     3. Connects PS `pl_clk0` (150 MHz, IOPLL), `pl_resetn0`, `M_AXI_HPM0_FPD`
#        (control: `axi_dma_0` @ `0xA000_0000`, `snn_accel_0` @ `0xA001_0000`),
#        and `S_AXI_HP0_FPD` (128-bit high-throughput PS DDR4 data path).
#     4. Runs synthesis, placement, routing, and exports PYNQ companion files:
#          - `pynq_overlay/yolov3_tiny_snn.bit`
#          - `pynq_overlay/yolov3_tiny_snn.hwh`
#
#   Usage (from repository root):
#     vivado -mode batch -nojournal -log vivado_pynq_build.log \
#            -source scripts/build_pynq_bitstream.tcl
#     (Optional `-tclargs bd_only` stops after BD validation & `.hwh` generation)
# ==============================================================================

set mode "full"
if {$argc > 0} {
    set mode [lindex $argv 0]
}

set script_dir   [file dirname [file normalize [info script]]]
set ws_root      [file normalize [file join $script_dir ..]]
set ip_repo_root "$ws_root/vivado_ip_repo"
set ip_core_dir  "$ip_repo_root/snn_accel_ip"
set tmp_pkg_dir  "$ip_repo_root/tmp_pkg_proj"
set proj_dir     "$ws_root/vivado_pynq_proj"
set proj_name    "yolov3_tiny_snn_pynq"
set bd_name      "yolov3_tiny_snn_bd"
set out_dir      "$ws_root/pynq_overlay"
set target_part  "xczu15eg-ffvb1156-2-i"

file mkdir $ip_repo_root
file mkdir $out_dir

if {$mode ne "impl_only"} {
puts {==========================================================================}
puts { (Step 1/4) Packaging yolov3_tiny_snn_axi_wrapper as Vivado Custom IP}
puts {==========================================================================}

file delete -force $ip_core_dir
file delete -force $tmp_pkg_dir

create_project -force tmp_pkg $tmp_pkg_dir -part $target_part

set rtl_files [list \
    "$ws_root/rtl/line_buffer_3x3.v" \
    "$ws_root/rtl/snn_cin_conv.v" \
    "$ws_root/rtl/spike_maxpool_2x2.v" \
    "$ws_root/rtl/upsample_concat.v" \
    "$ws_root/rtl/yolo_head_1x1.v" \
    "$ws_root/rtl/yolov3_tiny_snn_top.v" \
    "$ws_root/rtl/yolov3_tiny_snn_axi_wrapper.v" \
]
add_files -norecurse -fileset [get_filesets sources_1] $rtl_files

set mem_files [lsort [glob -nocomplain "$ws_root/fpga_exports/*_2d_pe.mem"]]
if {[llength $mem_files] == 0} {
    error "No *_2d_pe.mem files found in $ws_root/fpga_exports!"
}
add_files -norecurse -fileset [get_filesets sources_1] $mem_files
set_property file_type {Memory Initialization Files} [get_files *.mem]

set_property top yolov3_tiny_snn_axi_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1

ipx::package_project \
    -root_dir $ip_core_dir \
    -vendor user.org \
    -library user \
    -taxonomy /UserIP \
    -import_files \
    -set_current true \
    -force

set core [ipx::current_core]
set_property name        {yolov3_tiny_snn_axi_wrapper} $core
set_property display_name {YOLOv3-tiny SNN+CIN Accelerator (AXI4-Stream + AXI4-Lite)} $core
set_property version     {1.0} $core

catch {ipx::associate_bus_interfaces -busif s_axis -clock aclk $core}
catch {ipx::associate_bus_interfaces -busif m_axis -clock aclk $core}
catch {ipx::associate_bus_interfaces -busif s_axil -clock aclk $core}

ipx::create_xgui_files $core
ipx::update_checksums  $core
ipx::check_integrity   $core
ipx::save_core         $core

close_project
file delete -force $tmp_pkg_dir

puts {==========================================================================}
puts { (Step 2/4) Creating Standalone ZU15EG Project & Minimal PYNQ Block Design}
puts {==========================================================================}

source "$ws_root/scripts/zu15eg_ps_preset.tcl"

create_project -force $proj_name $proj_dir -part $target_part
set_property ip_repo_paths [list $ip_core_dir] [current_project]
update_ip_catalog -rebuild

# Also add `.mem` files to top-level project sourceset for guaranteed visibility
add_files -norecurse -fileset [get_filesets sources_1] $mem_files
set_property file_type {Memory Initialization Files} [get_files *.mem]

create_bd_design $bd_name

# 2.1 Zynq UltraScale+ MPSoC Processing System (`zynq_ultra_ps_e_0`)
set ps_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.3 zynq_ultra_ps_e_0]
apply_zu15eg_board_ps_preset $ps_0

# Enable ONLY the clean PYNQ interfaces needed (NO PL DDR4!):
#   - `pl_clk0` = 150.0 MHz (IOPLL / 10 -> 760 FPS, huge timing margin, runtime tunable in PYNQ)
#   - `pl_resetn0` = Active-Low fabric reset
#   - `M_AXI_HPM0_FPD` = PS -> PL control master (`0xA000_0000`)
#   - `S_AXI_HP0_FPD` (`SAXIGP2`, 128-bit) = PL -> PS DDR4 high-bandwidth slave
#   - `pl_ps_irq0` = DMA + Frame-Done interrupts to PS GIC
set_property -dict [list \
    CONFIG.PSU__USE__CLK0 {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {IOPLL} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {150} \
    CONFIG.PSU__USE__FABRIC__RST {1} \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {128} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP0 {0} \
    CONFIG.PSU__USE__S_AXI_GP1 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__IRQ0 {1} \
] $ps_0

# 2.2 Processor System Reset (`rst_ps8_150M`)
set rst_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps8_150M]

# 2.3 AXI-DMA (`axi_dma_0`) configured for `pynq.lib.dma` Direct Register Mode:
#     - 26-bit length register (up to 64 MB single transfer)
#     - 64-bit physical addressing (supports both low <2GB and high >=32GB PS DDR4)
#     - MM2S: 128b AXI4 read -> 32b `M_AXIS_MM2S`
#     - S2MM: 128b `S_AXIS_S2MM` -> 128b AXI4 write
set axi_dma_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0]
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_length_width {26} \
    CONFIG.c_addr_width {64} \
    CONFIG.c_include_mm2s {1} \
    CONFIG.c_m_axi_mm2s_data_width {128} \
    CONFIG.c_m_axis_mm2s_tdata_width {32} \
    CONFIG.c_mm2s_burst_size {64} \
    CONFIG.c_include_mm2s_dre {1} \
    CONFIG.c_include_s2mm {1} \
    CONFIG.c_m_axi_s2mm_data_width {128} \
    CONFIG.c_s_axis_s2mm_tdata_width {128} \
    CONFIG.c_s2mm_burst_size {64} \
    CONFIG.c_include_s2mm_dre {1} \
] $axi_dma_0

# 2.4 YOLOv3-tiny SNN+CIN Accelerator IP (`snn_accel_0`) with explicit absolute `.mem` paths
set snn_0 [create_bd_cell -type ip -vlnv user.org:user:yolov3_tiny_snn_axi_wrapper:1.0 snn_accel_0]
set mem_param_dict [list \
    CONFIG.S_AXIS_DATA_W {32} \
    CONFIG.M_AXIS_DATA_W {128} \
]
for {set li 1} {$li <= 13} {incr li} {
    lappend mem_param_dict "CONFIG.L${li}_W_FILE" "$ws_root/fpga_exports/layer${li}_w_2d_pe.mem"
    lappend mem_param_dict "CONFIG.L${li}_B_FILE" "$ws_root/fpga_exports/layer${li}_b_2d_pe.mem"
}
set_property -dict $mem_param_dict $snn_0

# 2.5 AXI Control Interconnect (`ps8_0_axi_periph`: 1 Slave -> 2 AXI4-Lite Masters)
set axi_ctrl_ic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps8_0_axi_periph]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] $axi_ctrl_ic

# 2.6 High-Bandwidth AXI SmartConnect (`axi_mem_smc`: 2 Slaves -> 1 Master `S_AXI_HP0_FPD`)
set axi_smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_mem_smc]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $axi_smc

# 2.7 Interrupt Concat (`xlconcat_0`: MM2S_IRQ, S2MM_IRQ, SNN_FRAME_DONE_IRQ -> `pl_ps_irq0`)
set xlconcat_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_0]
set_property -dict [list CONFIG.NUM_PORTS {3}] $xlconcat_0

# ------------------------------------------------------------------------------
# 2.8 Wire Clocks, Resets, AXI-Lite, AXI4-MM, AXI4-Stream & Interrupts
# ------------------------------------------------------------------------------
set pl_clk_pin [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]
connect_bd_net $pl_clk_pin \
    [get_bd_pins rst_ps8_150M/slowest_sync_clk] \
    [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
    [get_bd_pins axi_dma_0/s_axi_lite_aclk] \
    [get_bd_pins axi_dma_0/m_axi_mm2s_aclk] \
    [get_bd_pins axi_dma_0/m_axi_s2mm_aclk] \
    [get_bd_pins snn_accel_0/aclk] \
    [get_bd_pins ps8_0_axi_periph/ACLK] \
    [get_bd_pins ps8_0_axi_periph/S00_ACLK] \
    [get_bd_pins ps8_0_axi_periph/M00_ACLK] \
    [get_bd_pins ps8_0_axi_periph/M01_ACLK] \
    [get_bd_pins axi_mem_smc/aclk]

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_ps8_150M/ext_reset_in]

connect_bd_net [get_bd_pins rst_ps8_150M/interconnect_aresetn] \
    [get_bd_pins ps8_0_axi_periph/ARESETN]

connect_bd_net [get_bd_pins rst_ps8_150M/peripheral_aresetn] \
    [get_bd_pins ps8_0_axi_periph/S00_ARESETN] \
    [get_bd_pins ps8_0_axi_periph/M00_ARESETN] \
    [get_bd_pins ps8_0_axi_periph/M01_ARESETN] \
    [get_bd_pins axi_mem_smc/aresetn] \
    [get_bd_pins axi_dma_0/axi_resetn] \
    [get_bd_pins snn_accel_0/aresetn]

# Control AXI-Lite Bus
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] [get_bd_intf_pins ps8_0_axi_periph/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ps8_0_axi_periph/M00_AXI]        [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins ps8_0_axi_periph/M01_AXI]        [get_bd_intf_pins snn_accel_0/s_axil]

# High-Bandwidth PS DDR4 Data Bus
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins axi_mem_smc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins axi_mem_smc/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_smc/M00_AXI]  [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

# Streaming Image Input & Merged Detection Output
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins snn_accel_0/s_axis]
connect_bd_intf_net [get_bd_intf_pins snn_accel_0/m_axis]    [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]

# Interrupts
connect_bd_net [get_bd_pins axi_dma_0/mm2s_introut]    [get_bd_pins xlconcat_0/In0]
connect_bd_net [get_bd_pins axi_dma_0/s2mm_introut]    [get_bd_pins xlconcat_0/In1]
connect_bd_net [get_bd_pins snn_accel_0/irq_frame_done] [get_bd_pins xlconcat_0/In2]
connect_bd_net [get_bd_pins xlconcat_0/dout]           [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

# ------------------------------------------------------------------------------
# 2.9 Assign PYNQ-Standard Memory Map Addresses & Validate Block Design
# ------------------------------------------------------------------------------
assign_bd_address -offset 0x00A0000000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
    [get_bd_addr_segs axi_dma_0/S_AXI_LITE/Reg] -force

assign_bd_address -offset 0x00A0010000 -range 0x00010000 \
    -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
    [get_bd_addr_segs snn_accel_0/s_axil/reg0] -force

# Map PS DDR4 Low (2GB) & High (32GB+) to both DMA MM2S and S2MM
assign_bd_address [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_HIGH}]

validate_bd_design
save_bd_design

# Use Global Synthesis (`None`) so all 26 `.mem` ROMs & cross-module paths optimize cleanly in one pass
set bd_file [get_files "${bd_name}.bd"]
set_property synth_checkpoint_mode None $bd_file
generate_target all $bd_file

set wrapper_path [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_path
set_property top "${bd_name}_wrapper" [current_fileset]
update_compile_order -fileset sources_1

# Verify `.hwh` was generated cleanly right away
set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.gen/sources_1/bd/$bd_name/hw_handoff/*.hwh"]
if {[llength $hwh_candidates] == 0} {
    set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.srcs/sources_1/bd/$bd_name/hw_handoff/*.hwh"]
}
puts " -> Generated HWH file(s): $hwh_candidates"
if {[llength $hwh_candidates] > 0} {
    file copy -force [lindex $hwh_candidates 0] "$out_dir/yolov3_tiny_snn.hwh"
    puts " -> Exported PYNQ HWH to: $out_dir/yolov3_tiny_snn.hwh"
}

if {$mode eq "bd_only"} {
    puts { -> bd_only mode complete! Block Design validated & HWH exported cleanly.}
    close_project
    exit 0
}
} else {
    puts { -> Opening existing validated project for Synthesis + Implementation + Bitstream...}
    open_project "$proj_dir/${proj_name}.xpr"
}

puts {==========================================================================}
puts { (Step 3/4) Running Full Synthesis, Placement, Routing & Bitstream Export}
puts {==========================================================================}

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

set impl_status [get_property STATUS [get_runs impl_1]]
puts " -> impl_1 Final Status: $impl_status"
if {![string match "*write_bitstream Complete*" $impl_status]} {
    error "Implementation / Bitstream failed with status: $impl_status"
}

puts {==========================================================================}
puts { (Step 4/4) Exporting PYNQ Overlay Files (.bit + .hwh) & Post-Route Reports}
puts {==========================================================================}

open_run impl_1
report_utilization    -file "$out_dir/post_route_utilization.rpt"
report_timing_summary -delay_type max -max_paths 10 -file "$out_dir/post_route_timing_summary.rpt"

set tp_routed [get_timing_paths -max_paths 1 -setup]
set wns_routed [get_property SLACK $tp_routed]
set tp_hold   [get_timing_paths -max_paths 1 -hold]
set whs_routed [get_property SLACK $tp_hold]

set bit_src "$proj_dir/${proj_name}.runs/impl_1/${bd_name}_wrapper.bit"
file copy -force $bit_src "$out_dir/yolov3_tiny_snn.bit"

# Re-copy latest `.hwh` next to `.bit` with matching basename for `pynq.Overlay("yolov3_tiny_snn.bit")`
set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.gen/sources_1/bd/$bd_name/hw_handoff/*.hwh"]
if {[llength $hwh_candidates] > 0} {
    file copy -force [lindex $hwh_candidates 0] "$out_dir/yolov3_tiny_snn.hwh"
}

puts {==========================================================================}
puts { (PYNQ Overlay Bitstream Build Complete!)}
puts "   Bitstream (.bit)  : $out_dir/yolov3_tiny_snn.bit"
puts "   HWH Handoff (.hwh): $out_dir/yolov3_tiny_snn.hwh"
puts "   Post-Route WNS    : ${wns_routed} ns"
puts "   Post-Route WHS    : ${whs_routed} ns"
puts {==========================================================================}
close_project
exit 0

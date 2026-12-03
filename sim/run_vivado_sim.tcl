# =============================================================================
# Vivado 2021.1 Automation TCL Script: Project Creation, Synthesis Setup & XSim
# Usage (from repository root):
#   vivado -mode batch -source sim/run_vivado_sim.tcl
# =============================================================================

set script_dir [file dirname [file normalize [info script]]]
set ws_root    [file normalize [file join $script_dir ..]]
set proj_name "yolov3_tiny_snn_fpga"
set proj_dir  "$ws_root/vivado_proj"
# Target device: Zynq UltraScale+ XCZU9EG (ZCU102 class FPGA)
set fpga_part "xczu9eg-ffvb1156-2-e"

create_project -force $proj_name $proj_dir -part $fpga_part

# 1. Add Synthesizable RTL Sources
add_files -fileset sources_1 [glob $ws_root/rtl/*.v]
set_property top yolov3_tiny_snn_top [current_fileset]

# 2. Add Memory Initialization Files (.mem)
add_files -fileset sources_1 [glob $ws_root/fpga_exports/*.mem]

# 3. Add Simulation Testbenches (switch `top` to `tb_yolov3_tiny_snn` for full-net sim)
add_files -fileset sim_1 [list $ws_root/tb/tb_verify_layers.v $ws_root/tb/tb_yolov3_tiny_snn.v]
set_property top tb_verify_layers [get_filesets sim_1]
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

# 4. Link `fpga_exports` into XSim behavioral run directory so relative paths resolve
set xsim_dir "$proj_dir/${proj_name}.sim/sim_1/behav/xsim"
file mkdir $xsim_dir
set link_target [file nativename "$ws_root/fpga_exports"]
set link_path   [file nativename "$xsim_dir/fpga_exports"]
if {![file exists "$xsim_dir/fpga_exports"]} {
    if {$::tcl_platform(platform) eq "windows"} {
        exec cmd /c mklink /J $link_path $link_target
    } else {
        file link -symbolic "$xsim_dir/fpga_exports" "$ws_root/fpga_exports"
    }
}

set_property -name {xsim.simulate.runtime} -value {all} -objects [get_filesets sim_1]

puts "=================================================================="
puts " Vivado project created at $proj_dir ($fpga_part)."
puts " Launching XSim behavioral verification of tb_verify_layers..."
puts "=================================================================="
launch_simulation
close_sim
close_project

# Reproducible Vivado 2026.2 Batch Build for Dual-Core Kria KV260 INT8 Object Detection DPU Overlay
set viv_dir    [file normalize [file dirname [info script]]]
set ovl_dir    [file normalize "$viv_dir/.."]
set build_dir  [file normalize "$ovl_dir/build/vivado"]
if {[info exists ::env(VIVADO_PRJ_DIR)] && $::env(VIVADO_PRJ_DIR) ne ""} {
    set prj_dir [file normalize $::env(VIVADO_PRJ_DIR)]
} else {
    set prj_dir [file normalize "$build_dir/prj"]
}
set ip_repo    [file normalize "$ovl_dir/build/ip/repo"]
set rtl_file   [file normalize "$ovl_dir/rtl/free_cycle_counter.v"]
set xdc_file   [file normalize "$viv_dir/kv260_od_dpu.xdc"]

set target_mhz 200
if {[info exists ::env(OD_PL_CLK_MHZ)] && $::env(OD_PL_CLK_MHZ) ne ""} {
    set target_mhz $::env(OD_PL_CLK_MHZ)
}

file mkdir $build_dir

set vivado_bin_root [file normalize [file join $::env(XILINX_VIVADO) "data/xhub/boards/XilinxBoardStore/boards"]]
if {[file isdirectory $vivado_bin_root]} {
    set_param board.repoPaths [list $vivado_bin_root]
}

set prj_name "k_od"
create_project $prj_name $prj_dir -part xck26-sfvc784-2LV-c -force

set kv_board [lindex [get_board_parts -quiet -latest_file_version *kv260_som*] 0]
if {$kv_board ne ""} {
    puts "INFO: Using KV260 SOM board part: $kv_board"
    set_property board_part $kv_board [current_project]
} else {
    puts "INFO: KV260 board part not found; targeting raw part xck26-sfvc784-2LV-c"
}

if {![file isdirectory $ip_repo]} {
    error "Unpacked HLS IP directory not found at: $ip_repo"
}
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog -rebuild

add_files -norecurse $rtl_file
add_files -fileset constrs_1 -norecurse $xdc_file
update_compile_order -fileset sources_1

set bd_name "bd"
create_bd_design $bd_name

set ps_ip [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
if {$kv_board ne ""} {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps_ip
}

set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
    CONFIG.PSU__USE__S_AXI_GP5 {1} \
    CONFIG.PSU__SAXIGP5__DATA_WIDTH {128} \
    CONFIG.PSU__USE__IRQ0 {1} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $target_mhz \
] $ps_ip

set rst_ip [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset proc_sys_reset_0]
set dpu0_ip [create_bd_cell -type ip -vlnv kv260od:hls:kv260_od_dpu:2.0 kv260_od_dpu_0]
set dpu1_ip [create_bd_cell -type ip -vlnv kv260od:hls:kv260_od_dpu:2.0 kv260_od_dpu_1]
set timer_ip [create_bd_cell -type module -reference free_cycle_counter free_cycle_counter_0]

set irq_cat [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat xlconcat_irq]
set_property -dict [list CONFIG.NUM_PORTS {2}] $irq_cat

set smc_ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc_ctrl]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] $smc_ctrl

set smc_in0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc_in0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_in0

set smc_out0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc_out0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_out0

set smc_in1 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc_in1]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_in1

set smc_out1 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc_out1]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $smc_out1

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
    [get_bd_pins proc_sys_reset_0/slowest_sync_clk] \
    [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp1_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp2_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp3_fpd_aclk] \
    [get_bd_pins axi_smc_ctrl/aclk] \
    [get_bd_pins axi_smc_in0/aclk] \
    [get_bd_pins axi_smc_out0/aclk] \
    [get_bd_pins axi_smc_in1/aclk] \
    [get_bd_pins axi_smc_out1/aclk] \
    [get_bd_pins kv260_od_dpu_0/ap_clk] \
    [get_bd_pins kv260_od_dpu_1/ap_clk] \
    [get_bd_pins free_cycle_counter_0/clk]

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins proc_sys_reset_0/ext_reset_in]
connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
    [get_bd_pins axi_smc_ctrl/aresetn] \
    [get_bd_pins axi_smc_in0/aresetn] \
    [get_bd_pins axi_smc_out0/aresetn] \
    [get_bd_pins axi_smc_in1/aresetn] \
    [get_bd_pins axi_smc_out1/aresetn] \
    [get_bd_pins kv260_od_dpu_0/ap_rst_n] \
    [get_bd_pins kv260_od_dpu_1/ap_rst_n] \
    [get_bd_pins free_cycle_counter_0/rst_n]

connect_bd_net [get_bd_pins free_cycle_counter_0/count_out] \
    [get_bd_pins kv260_od_dpu_0/hw_timer] \
    [get_bd_pins kv260_od_dpu_1/hw_timer]

connect_bd_net [get_bd_pins kv260_od_dpu_0/interrupt] [get_bd_pins xlconcat_irq/In0]
connect_bd_net [get_bd_pins kv260_od_dpu_1/interrupt] [get_bd_pins xlconcat_irq/In1]
connect_bd_net [get_bd_pins xlconcat_irq/dout] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] [get_bd_intf_pins axi_smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_ctrl/M00_AXI] [get_bd_intf_pins kv260_od_dpu_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins axi_smc_ctrl/M01_AXI] [get_bd_intf_pins kv260_od_dpu_1/s_axi_control]

connect_bd_intf_net [get_bd_intf_pins kv260_od_dpu_0/m_axi_gmem_in]  [get_bd_intf_pins axi_smc_in0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_in0/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

connect_bd_intf_net [get_bd_intf_pins kv260_od_dpu_0/m_axi_gmem_out] [get_bd_intf_pins axi_smc_out0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_out0/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]

connect_bd_intf_net [get_bd_intf_pins kv260_od_dpu_1/m_axi_gmem_in]  [get_bd_intf_pins axi_smc_in1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_in1/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP2_FPD]

connect_bd_intf_net [get_bd_intf_pins kv260_od_dpu_1/m_axi_gmem_out] [get_bd_intf_pins axi_smc_out1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_out1/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP3_FPD]

assign_bd_address
set ctrl_seg0 [lindex [get_bd_addr_segs zynq_ultra_ps_e_0/Data/SEG_kv260_od_dpu_0_*] 0]
if {$ctrl_seg0 ne ""} {
    set_property offset 0xA0000000 $ctrl_seg0
    set_property range  64K        $ctrl_seg0
}
set ctrl_seg1 [lindex [get_bd_addr_segs zynq_ultra_ps_e_0/Data/SEG_kv260_od_dpu_1_*] 0]
if {$ctrl_seg1 ne ""} {
    set_property offset 0xA0010000 $ctrl_seg1
    set_property range  64K        $ctrl_seg1
}

save_bd_design
validate_bd_design

set bd_file [get_files ${bd_name}.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file normalize "$prj_dir/${prj_name}.gen/sources_1/bd/${bd_name}/hdl/${bd_name}_wrapper.v"]
set_property top ${bd_name}_wrapper [current_fileset]
update_compile_order -fileset sources_1

set_property strategy "Vivado Implementation Defaults" [get_runs impl_1]

set max_threads 1
if {[info exists ::env(VIVADO_MAX_THREADS)] && $::env(VIVADO_MAX_THREADS) ne ""} {
    set max_threads $::env(VIVADO_MAX_THREADS)
}
set viv_jobs 1
if {[info exists ::env(VIVADO_JOBS)] && $::env(VIVADO_JOBS) ne ""} {
    set viv_jobs $::env(VIVADO_JOBS)
}
set_param general.maxThreads $max_threads
puts "INFO: Running Vivado with maxThreads=$max_threads, jobs=$viv_jobs"

launch_runs synth_1 -jobs $viv_jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
    error "Synthesis failed!"
}

launch_runs impl_1 -to_step write_bitstream -jobs $viv_jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "Implementation or write_bitstream failed!"
}

open_run impl_1
report_timing_summary -delay_type max -report_unconstrained -check_timing_verbose -max_paths 10 -file "$build_dir/timing_summary.rpt"
report_utilization -file "$build_dir/utilization.rpt"

set wns [get_property STATS.WNS [get_runs impl_1]]
puts "INFO: Implementation completed with WNS = $wns ns"
if {$wns < 0.0} {
    error "Timing failed: WNS ($wns ns) < 0.0 ns!"
}

file copy -force "$prj_dir/${prj_name}.runs/impl_1/${bd_name}_wrapper.bit" "$build_dir/kv260_od_dpu.bit"
write_hw_platform -fixed -include_bit -force -file "$build_dir/kv260_od_dpu.xsa"
puts "SUCCESS: Exported $build_dir/kv260_od_dpu.bit and kv260_od_dpu.xsa"
exit

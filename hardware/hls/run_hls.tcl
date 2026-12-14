set hls_dir [file normalize [file dirname [info script]]]
set build_root [file normalize "$hls_dir/../build"]
file mkdir "$build_root/ip"

open_project -reset prj_kv260_od_dpu
set_top kv260_od_dpu
add_files "$hls_dir/kv260_od_dpu.h"
add_files "$hls_dir/kv260_od_dpu.cpp"
add_files -tb "$hls_dir/tb_kv260_od_dpu.cpp"

open_solution -reset "sol_kv260_od"
set_part {xck26-sfvc784-2LV-c}
create_clock -period 5.0 -name default
config_interface -m_axi_addr64=true -m_axi_alignment_byte_size=16 -m_axi_max_widen_bitwidth=128

csim_design -clean
csynth_design
export_design -rtl verilog -format ip_catalog -vendor kv260od -library hls -version 2.0 -output "$build_root/ip/kv260_od_dpu_ip.zip"

exit

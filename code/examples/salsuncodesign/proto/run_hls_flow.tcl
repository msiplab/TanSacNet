# run_hls_flow.tcl: see run_hls_flow.sh
set s $::env(SRC)
set cfl "-I$s -DSZY=$::env(SZY) -DSZX=$::env(SZX) -DBAND=[expr $::env(SZY)/4] -DHALO=0 -DLW=$::env(LW) -DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_R=2 -DEST_OPAR_O=2 -DTERMINATION=1 -DEST_IN_SCALE_BITS=4 -DEST_WGT_I=3 -DCOEF_WRAP=1 -DQBITS=10 -DEST_W_BRAM"
open_project -reset prj
set_top flow_top
add_files $s/flow_top.cpp -cflags $cfl
add_files $s/est_fl.cpp -cflags $cfl
add_files -tb $s/tb_flow.cpp -cflags "$cfl -DPARTS={$::env(PART)} -DDATADIR=\\\"$::env(DIR)\\\""
add_files -tb $s/est_df.cpp -cflags $cfl
open_solution -reset sol -flow_target vitis
set_part xcu250-figd2104-2L-e
create_clock -period 300.000000MHz -name default
config_interface -m_axi_conservative_mode=1
csynth_design
if {$::env(DO) == "syn"} { export_design -flow syn }
# the tasks form a cycle, which the deadlock detection takes for a deadlock
if {$::env(DO) == "cosim"} { cosim_design -rtl verilog -disable_deadlock_detection -ldflags "-lpthread" }
exit

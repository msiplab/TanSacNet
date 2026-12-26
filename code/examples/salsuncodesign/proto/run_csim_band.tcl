# EST_DEFS: options of est_df.h and band_df.h (e.g. "-DEST_IN_SCALE_BITS=4")
set est [expr {[info exists ::env(EST_DEFS)] ? $::env(EST_DEFS) : ""}]
set prj [expr {[info exists ::env(PRJ)] ? $::env(PRJ) : "band_df_csim"}]
set cfl "-DSZY=$::env(SZY) -DSZX=$::env(SZX) -DBAND=$::env(BAND) -DHALO=$::env(HALO) $est"
open_project -reset $prj
set_top salsun2d_band_df
add_files band_df.cpp -cflags $cfl
add_files est_df.cpp -cflags $est
add_files -tb tb_band_df.cpp -cflags $cfl
add_files -tb testdata_band
open_solution -reset sol -flow_target vitis
set_part xcu250-figd2104-2L-e
create_clock -period 3.333
csim_design
exit

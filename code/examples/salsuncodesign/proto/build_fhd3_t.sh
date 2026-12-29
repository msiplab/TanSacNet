#!/bin/bash
# The build of build_fhd3_d.sh with boundary termination, estimator inputs
# and weights within +-4, and coefficients that wrap on overflow (three
# units, 300 MHz requested)
cd "$(dirname "$0")"
A="TARGET=hw SZY=1080 SZX=1920 BAND=41 HALO=7 NCU=3 BUILD_DIR=build/hw_t3 LINK_CFG=band_df_3cu_qd.cfg"
E="-DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_R=2 -DEST_OPAR_O=2 -DQMEM_DDR=1 -DEST_W_BRAM -DTERMINATION=1 -DEST_IN_SCALE_BITS=4 -DEST_WGT_I=3 -DCOEF_WRAP=1"
make xo $A EST_DEFS="$E" > build_hw_fhd_cu3_t.log 2>&1 || { echo "make exit=$?" >> build_hw_fhd_cu3_t.log; exit 1; }
make xclbin $A EST_DEFS="$E" >> build_hw_fhd_cu3_t.log 2>&1
echo "make exit=$?" >> build_hw_fhd_cu3_t.log

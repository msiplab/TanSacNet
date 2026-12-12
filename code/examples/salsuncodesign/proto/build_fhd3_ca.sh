#!/bin/bash
# The build of build_fhd3_fx.sh with the angle words in DDR written and read
# in one burst per stage (hls::burst_maxi) instead of one burst per group:
# three units at 300 MHz
cd "$(dirname "$0")"
A="TARGET=hw SZY=1080 SZX=1920 BAND=41 HALO=7 NCU=3 BUILD_DIR=build/hw_ca3 LINK_CFG=band_df_3cu_qd.cfg"
E="-DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_O=2 -DQMEM_DDR=1 -DEST_W_BRAM"
make xo $A EST_DEFS="$E" > build_hw_fhd_cu3_ca.log 2>&1 || { echo "make exit=$?" >> build_hw_fhd_cu3_ca.log; exit 1; }
make xclbin $A EST_DEFS="$E" >> build_hw_fhd_cu3_ca.log 2>&1
echo "make exit=$?" >> build_hw_fhd_cu3_ca.log

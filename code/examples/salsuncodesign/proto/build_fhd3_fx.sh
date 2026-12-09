#!/bin/bash
# The build of build_fhd3_qd.sh with the band buffers A and B in two banks,
# the IDCT of a band during the DCT of the next, and the coefficients, the
# rotations and the DCT in fixed point ([18 15], COEF_W and COEF_I of
# band_df.h): three units at 300 MHz
cd "$(dirname "$0")"
A="TARGET=hw SZY=1080 SZX=1920 BAND=41 HALO=7 NCU=3 BUILD_DIR=build/hw_fx3 LINK_CFG=band_df_3cu_qd.cfg"
E="-DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_O=2 -DQMEM_DDR=1 -DEST_W_BRAM"
make xo $A EST_DEFS="$E" > build_hw_fhd_cu3_fx.log 2>&1 || { echo "make exit=$?" >> build_hw_fhd_cu3_fx.log; exit 1; }
make xclbin $A EST_DEFS="$E" >> build_hw_fhd_cu3_fx.log 2>&1
echo "make exit=$?" >> build_hw_fhd_cu3_fx.log

#!/bin/bash
# R3 W1/3 estimators and the stage task (build_fhd3_sh.sh) with the angles
# in DDR (QMEM_DDR = 1), the weights and skip FIFOs of the estimator in
# block RAM (EST_W_BRAM), so that a unit takes about 100 URAM, bands of 41
# block rows (7 per frame instead of 9 of 31), 3 compute units
cd "$(dirname "$0")"
A="TARGET=hw SZY=1080 SZX=1920 BAND=41 HALO=7 NCU=3 BUILD_DIR=build/hw_qd3 LINK_CFG=band_df_3cu_qd.cfg"
E="-DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_O=2 -DQMEM_DDR=1 -DEST_W_BRAM"
make xo $A EST_DEFS="$E" > build_hw_fhd_cu3_qd.log 2>&1 || { echo "make exit=$?" >> build_hw_fhd_cu3_qd.log; exit 1; }
make xclbin $A EST_DEFS="$E" >> build_hw_fhd_cu3_qd.log 2>&1
echo "make exit=$?" >> build_hw_fhd_cu3_qd.log

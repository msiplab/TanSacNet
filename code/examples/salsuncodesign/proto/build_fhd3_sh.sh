#!/bin/bash
# Estimators of 3 residual blocks of width 1/3 (45 and 24 hidden units), two
# outputs per cycle in the output layer (build_fhd3_w033.sh), with one stage
# task for the analysis and the synthesis (the same rotation units), the
# angle words collected by a task of their own and the requests of the DCT
# in its pixel loop
cd "$(dirname "$0")"
A="TARGET=hw SZY=1080 SZX=1920 BAND=31 HALO=7 NCU=3 BUILD_DIR=build/hw_sh"
E="-DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_O=2 "
make xo $A EST_DEFS="$E" > build_hw_fhd_cu3_sh.log 2>&1 || { echo "make exit=$?" >> build_hw_fhd_cu3_sh.log; exit 1; }
make xclbin $A EST_DEFS="$E" >> build_hw_fhd_cu3_sh.log 2>&1
echo "make exit=$?" >> build_hw_fhd_cu3_sh.log

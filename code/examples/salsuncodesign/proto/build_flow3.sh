#!/bin/bash
# build_flow3.sh [hw|hw_emu] [rows] [columns] [LW] [folder]: three units of flow_top, 300 MHz. Default: the card build,
# Full HD, in build/hw_b3. sw_emu does not work (it takes hls::burst_maxi for a number).
cd "$(dirname "$0")"; T=${1:-hw} H=${2:-1080} W=${3:-1920} LW=${4:-170} B=${5:-build/hw_b3}
source /tools/Xilinx/Vitis/2024.1/settings64.sh > /dev/null; source /opt/xilinx/xrt/setup.sh > /dev/null
export CPATH=/usr/include/x86_64-linux-gnu LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
P=xilinx_u250_gen3x16_xdma_4_1_202210_1
F="-t $T --platform $P --save-temps --temp_dir $B/_x --log_dir $B/logs --report_dir $B/reports"
D="-DSZY=$H -DSZX=$W -DBAND=$((H/4)) -DHALO=0 -DLW=$LW -DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_R=2 -DEST_OPAR_O=2 -DTERMINATION=1 -DEST_IN_SCALE_BITS=4 -DEST_WGT_I=3 -DCOEF_WRAP=1 -DQBITS=10 -DEST_W_BRAM"
C=flow_3cu.cfg; mkdir -p $B
if [ $T = hw_emu ]; then sed '/^\[vivado\]/,$d' $C > $B/emu.cfg; C=$B/emu.cfg; emconfigutil --platform $P --od $B > /dev/null; fi
v++ -c $F -k flow_top -I$PWD $D -o $B/flow.xo flow_top.cpp est_fl.cpp && { [ -n "$XO_ONLY" ] || v++ -l $F --config $C -o $B/flow.xclbin $B/flow.xo; }
echo "exit=$?"

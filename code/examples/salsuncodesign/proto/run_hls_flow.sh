#!/bin/bash
# run_hls_flow.sh <name> <csynth|syn|cosim> <dir> <rows> <columns> <LW> <s,e,base>: HLS of flow_top, and the logic
# synthesis (syn) or the RTL simulation of one part (cosim; <dir> with yref.bin of csim_flow.sh), in build/<name>
DIR=$(realpath "$3"); cd "$(dirname "$0")"; source /tools/Xilinx/Vitis/2024.1/settings64.sh > /dev/null
export CPATH=/usr/include/x86_64-linux-gnu LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
export DO=$2 DIR SZY=$4 SZX=$5 LW=$6 PART=$7 SRC=$PWD; mkdir -p build/$1; cd build/$1
vitis_hls -f $SRC/run_hls_flow.tcl > hls.log 2>&1; r=$?; echo "exit=$r" >> hls.log; tail -1 hls.log; exit $r

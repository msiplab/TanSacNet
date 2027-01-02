#!/bin/bash
# csim_flow.sh <dir> <rows> <columns> <LW> <parts>: the reference (flow_ref.cpp, writes <dir>/yref.bin) and the C
# simulation of flow_top with a thread per task, by g++. <dir> from export_band_stream.m, in <parts> one "s,e,base"
# after another, e.g.
#   ./csim_flow.sh testdata_fhd 1080 1920 170 "0,162,0 162,318,155 318,480,310"
# Each part is a process of its own (the kernel keeps its weights in static variables). KEEPREF=1: yref.bin as it is.
cd "$(dirname "$0")"; I=/tools/Xilinx/Vitis_HLS/2024.1/include; DIR=$(realpath "$1"); mkdir -p build/csim_flow; B=$(mktemp -d build/csim_flow/XXXXXX)
F="-O2 -std=c++14 -w -pthread -DGXX_SIM -I$I -I. -DSZY=$2 -DSZX=$3 -DBAND=$(($2/4)) -DHALO=0 -DLW=$4 -DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_R=2 -DEST_OPAR_O=2 -DTERMINATION=1 -DEST_IN_SCALE_BITS=4 -DEST_WGT_I=3 -DCOEF_WRAP=1 -DQBITS=10 -DEST_W_BRAM"
g++ $F -DLOCAL_EXT=1 flow_ref.cpp band_df.cpp est_df.cpp -o $B/ref & p=$!; n=0
for q in $5; do g++ $F "-DPARTS={$q}" "-DDATADIR=\"$DIR\"" tb_flow.cpp flow_top.cpp est_fl.cpp est_df.cpp -o $B/tb$n & n=$((n+1)); done; wait $p || exit 1; wait
[ -n "$KEEPREF" ] || $B/ref "$DIR" || exit 1
r=0; pids=(); for ((i=0;i<n;i++)); do $B/tb$i > $B/tb$i.log 2>&1 & pids+=($!); done
for ((i=0;i<n;i++)); do wait ${pids[$i]} || r=1; cat $B/tb$i.log; done
echo "exit=$r"; exit $r

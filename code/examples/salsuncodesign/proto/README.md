# Dataflow angle estimator (prototype)

`est_df.cpp` is a hand-written Vitis HLS prototype of the angle estimator
of the band kernel as a layer pipeline: every layer (LayerNorm, FC, GELU,
FC, residual add, three times, then the output FC) is its own task, and
groups of NB = 15 blocks stream through them, so the throughput is that of
the slowest layer (an FC layer) instead of the sum of all layers. The
weights are loaded once into the memory of each FC task. The first
estimator only (135 features, 135 hidden units, 49 angles); the
LayerNorm is in fixed point.

Current form: one instance for the five estimators of a network with 3
residual blocks of width 1 (sizes and parameter offsets of estimator k at
run time, the parameters of all five in the memory of each task), NB = 5
lanes of P = 24 inputs (120 multiply-adds per cycle per FC task), the
weights in URAM, the inputs of the next group read during the current
one, the outputs sent during the last pass, and GELU by a table of 1025
points interpolated linearly (`gelu_table.h`).

C simulation (`vitis_hls -f run_csim.tcl`, test data from
`export_est_df.m`): the angles of all five estimators equal those of the
MATLAB fixed-point model (with the same GELU table) exactly.

Synthesis (`./run_hls.sh`, xcu250, 3.33 ns target): estimated clock
3.66 ns (FIFO accesses); DSP 1032, LUT 176k, FF 235k, BRAM 241, URAM 62;
810 cycles per group of 5 blocks for the FC tasks of the first estimator
(162 cycles per block, against 1487 in the current kernel), 216 for the
others (43, against 558).

## Band kernel (`band_df.cpp`)

A whole band kernel around the dataflow estimator: block DCT, five
analysis stages (each a dataflow of the feature gather, the estimator
engine and the rotations of a column), the coefficient mask (folded into
the last rotation), the synthesis rotations and atom extensions, and the
inverse DCT, as `salsun2d_hls_band.m` computes them. The coefficients of
the band are in two buffers of five banks (row mod 5, URAM); the angles
go to memory as 18-bit theta/pi for the synthesis, an angle of the five
blocks of a group as a row, five rows to a 512-bit word (no transpose);
sin and cos come from an interpolated table (`sin_table.h`); the sign
parameters and the mask are applied as sign flips and zeros; the
rotations take one block per cycle, rotation-major over the blocks of a
column; the LayerNorm normalization is in fixed point. The feature
gather gives one row of the five lanes per cycle over the nine
neighbors (the blocks of the next neighbor read meanwhile), and the
rotation takes the angles one row per cycle.

C simulation (`run_csim_band.tcl`, data from `export_band_df.m`), 40 x 40
frames, one band without halo or two 6-row bands with halo 7: max error
against the MATLAB fixed-point model 1.3e-5 (max |y| 0.155).

Synthesis for Full HD (1080 x 1920, 31-row bands, halo 7): estimated
clock 3.66 ns; LUT 259k, FF 280k, DSP 1258, BRAM 370, URAM 190. Per
column of a band, the gather takes 1299-1866 cycles and the rotation
879-2067 (4538-5105 and 5038-6928 before), below the estimator from
stage 1 on (about 2300); stage 0 is bound by its first FC (about 7650).

On the card (Alveo U250, three compute units at 300 MHz): 0.138 s/frame
with a frame per unit (0.160 before, 0.199 before that), 0.131 s/frame
over 60 s of calls, 0.149 with a frame split over the units; the output
equals the fixed-point model (max error 4.4e-5). 12.6 M cycles per band
for a unit (15.4 M before), against about 12.7 M from the synthesis
estimates. Two changes to the reading of the input: `src` has an m_axi
bundle of its own (sharing one with `dst`, whose writes are 128 bits
wide, the DCT read the float pixels one per beat in bursts of 16 with
one burst in flight, about 2 M cycles per band), and the DCT requests
the runs of the next column ahead (`hls::burst_maxi`) and reads a column
while it transforms the previous one (about 0.5 M cycles less). The
link (`band_df_3cu.cfg`) runs `phys_opt_design` after placement: without
it the write enables of the URAM buffers A and B, which have no input
register, failed timing (286.5 MHz). Board power 61.9 W under load,
50.5 W idle: 8.1 J/frame (9.6 before, 11.3 before that).

### Angles on chip

The angles of the analysis of a band are kept in URAM for the synthesis
(`qmem`) instead of going through DDR. They are rounded to `QBITS` bits
of theta/pi and stored as offsets of `QOFS` bits from a center per angle
index (prm, 147 centers after the small parameters), saturated; the
analysis rotates with the stored angles as well (closed loop), as
`salsun2d_band_fixed_model` with `AngleBits`, `AngleCenters` and
`OffsetBits` computes. The centers are the medians of the angles on a
calibration frame (`salsun2d_angle_centers`). Storing the angles as
offsets from centers is an idea of Shogo Muramatsu. With `QOFS = QBITS`
(centers zero) the angles are stored as they are.

Rounded angles change the output beyond the rounding of the angles
alone: a rounding of the kernel and of the model may fall on neighboring
steps and the difference grows through the following stages, so the
test benches compare the reconstruction MSE of the kernel and of the
model (within 1%) instead of the samples.

| Angles | URAM per unit (card) | Clock | s/frame (60 s) | J/frame | MSE / 18 bits (12 Full HD frames, card) |
|---|---|---|---|---|---|
| 18 bits in DDR | 144 | 300 MHz | 0.131 | 8.1 | 1 |
| 10 bits on chip (default) | 259 | 300 MHz | 0.128 | 8.05 | 1.001 |
| 9-bit grid, offsets of 8 bits (`QBITS=9 QOFS=8`) | 236 | 299 MHz | 0.131 | 8.1 | 1.008 |

Eight bits per angle make a word of 280 bits (four URAM wide instead of
five). Plain 8-bit angles cost the same URAM and 1.9% of MSE; offsets of
8 bits on a 10-bit grid saturate too often (+23%). The cycles per band
do not change (about 12.6 M): the speed comes from the clock. The 10-bit
kernel first failed timing at the read of `qmem` (293 MHz); placing with
`ExtraTimingOpt` and routing with `AggressiveExplore` gave 300 MHz, and
`qmem` now has a read latency of 3. Card output against the model: MSE
ratio 1.0000 (10 bits) and 1.0006 (offsets). Four units do not fit: the
fourth (SLR1) has 128 URAM sites, so two units would have to share an
SLR (288 URAM of 320 for the DDR version, too many with the angles on
chip).

### Simplified estimators (LayerNorm, FC, tanh, skip, asin)

The estimators above standardized their state with statistics of the
frame (from the host) and had a LayerNorm in every residual block. The
kernel now runs a simpler estimator, which takes nothing from the host:

    state -> LayerNorm (over the features of a block) -> NRES x (FC, tanh, FC, skip) -> FC -> asin(tanh(z))

(`train_salsun2d_variants` with `StandardizationScope='layer'`,
`ResidualLayerNorm=false`, `Activation='tanh'`,
`OutputMapping='asintanh'`). The composition of simple layers (LN, CONV,
SKIP, TANH, SIN) and the mapping of the outputs to angles by an inverse
trigonometric function are ideas of Shogo Muramatsu. tanh and
asin(tanh(z)) = 2 atan(tanh(z/2)) are tables of 1025 points
(`act_table.h`, written by `pack_est_df.m`); the state is read times 2^6
(`EST_IN_SCALE_BITS`, 6 by default). The statistics ports of the kernel are kept for the
host but not used.

The residual blocks may be narrower than their input (`EST_NH0`,
`EST_NH1`: hidden units of estimator 0 and of the others; `EST_NRES`:
residual blocks), so the FC layers are no longer square: with width 0.5
(68 and 36 hidden units) the first FC layer of a block takes 6 x 68 = 408
cycles per group of 5 blocks and the second 3 x 135 = 405, against 810
with width 1, with the same multipliers.

Reconstruction MSE relative to the earlier estimator (R3 W1, 800 epochs,
distilled alike; held-out frames 551..700, and two independent
simulations A and B; in floating point):

| Estimator | held-out | A | B |
|---|---|---|---|
| earlier R3 W1 (seeds 0..2) | 1.00..1.01 | 1.00..1.02 | 1.00..1.02 |
| R3 W1 (seeds 0..2) | 0.68..0.69 | 0.60..0.61 | 0.69..0.70 |
| R3 W0.5 | 0.716 | 0.611 | 0.713 |
| R2 W1 | 0.733 | 0.638 | 0.749 |
| R2 W0.5 | 0.750 | 0.649 | 0.787 |
| R1 W1 | 0.843 | 0.714 | 0.852 |
| R1 W0.5 | 0.929 | 0.782 | 0.944 |

With angles of 10 bits the fixed-point model is within 0.6% of the
floating-point MSE (R3 W1 and R3 W0.5). The C simulation of the
estimator (`tb_est_df.cpp`) equals the fixed-point model exactly for
both widths.

On the card (Full HD, 3 units, 10-bit angles on chip; `build_fhd3_v2.sh`,
`build_fhd3_w05.sh`). The time per frame is that of the calls of the
MEX function (three frames per call, one per unit) in a stream of 60
frames; `salsun2d_band_df_u250` adds about 0.02 s per frame on the host.

| | earlier R3 W1 | R3 W1 | R3 W0.5 | R3 W0.5, faster rotations |
|---|---|---|---|---|
| Clock | 300 MHz | 293.2 MHz | 297.6 MHz | 290.9 MHz |
| LUT per unit | 154 k | 104 k | 113 k | 149 k |
| Registers per unit | 189 k | 157 k | 160 k | 183 k |
| DSP / BRAM / URAM per unit | 1262 / 141 / 259 | 1202 / 207 / 259 | 1199 / 165 / 259 | 1401 / 262 / 259 |
| s/frame (card and transfers) | 0.128 | 0.133 | 0.098 | 0.069 |
| Board power under load | 61.9 W | 59.5 W | 58.3 W | 62.9 W |
| MSE of the card output (test frames) | 9.46e-6 | 3.60e-6 | 4.08e-6 | 4.08e-6 |
| MSE card / fixed-point model | 1.001 | 1.0001 | 1.0000 | 1.0000 |

With the FC layers of width 0.5 the rotations took about 60% of the
cycles of a band (by the reports of the HLS: 9.3 M cycles, of which the
rotations of the synthesis 3.0 M, and the analysis stages 1 to 3, paced by
their rotations, 2.6 M). In the last column (`build_fhd3_rot.sh`)

- the rotations work on `ROT_L` = 5 columns of the band at a time, one
  block of each per cycle (a rotation unit per column, which rotates W and
  then U in stage 0), in the analysis and in the synthesis;
- the inverse DCT is two tasks, the transform of a column and the storing
  of the previous one.

The outputs are those of the earlier kernel bit by bit in the C
simulation; a band is about 6.2 M cycles by the reports. The analysis
stages are now paced by the FC layers (stage 0: 1.77 M cycles, stages 1 to
4: 0.62 M each).

An FC layer may now compute more outputs per cycle than its pass has
inputs to read (`EST_OPAR_R=2` with 36 hidden units: the pass idles up to
`P` cycles). Two outputs per cycle in all FC layers
(`build_fhd3_rot_o2.sh`; a band about 4.8 M cycles, 2230 DSP per unit by
the HLS) did not route with three units (congestion).

Narrower estimators shorten the passes of the FC layers instead. With
width 1/3 (45 and 24 hidden units, the fewest that a pass of `P` = 24
inputs takes) and two outputs per cycle in the output layer only
(`build_fhd3_w033.sh`, `-DEST_NH0=45 -DEST_NH1=24 -DEST_OPAR_O=2`) the FC
layers of estimator 0 take 270 cycles per group instead of 408, and the
stages 1 to 4 are paced by the reading of the angles and the rotations.
Networks of 800 epochs, MSE of held-out frames (floating point; angles of
10 bits in fixed point add 0.6%):

| Residual blocks, width | Hidden units | MSE | Ratio |
|---|---|---|---|
| 3, 0.5 | 68 / 36 | 5.13e-6 | 1.00 |
| 3, 1/3 | 45 / 24 | 5.41e-6 | 1.06 |
| 2, 0.5 | 68 / 36 | 5.63e-6 | 1.10 |
| 3, 0.25 | 34 / 18 | 5.93e-6 | 1.16 |
| 2, 1/3 | 45 / 24 | 6.06e-6 | 1.18 |
| 1, 0.5 | 68 / 36 | 6.89e-6 | 1.34 |

On the card, R3 W1/3 runs at 279.7 MHz in 0.059 s per frame (card and
transfers; 0.069 s for R3 W0.5), with 60.4 W of board power under load;
148 k LUT, 185 k registers, 1518 DSP, 263 BRAM and 265 URAM per unit. The
MSE of the card output for the test frames is 4.22e-6 (4.08e-6 for R3
W0.5), 1.0002 times that of the fixed-point model.

More residual blocks cost no cycles (the layers are tasks of a pipeline),
and five blocks of width 1/3 have an MSE 0.98 times that of R3 W0.5 (0.97
with another seed; R4 W0.5: 0.97), but with about 2000 DSP per unit three
units did not route (congestion). The same gain comes from the training
alone: R3 W1/3 distilled from that R5 W1/3 network instead of the earlier
teacher (`TeacherFile` of `train_salsun2d_variants`, 800 epochs) has 0.98
times the MSE of R3 W0.5 on the held-out frames (1.06 with the earlier
teacher). On the card, with the same build: 0.059 s per frame, 59.6 W
under load, MSE of the test frames 4.02e-6 (0.9998 times that of the
fixed-point model), below the 4.08e-6 of R3 W0.5 at 0.069 s per frame.
Longer training helps as well: 1600 epochs give 0.93 times the MSE of R3
W0.5 with the earlier teacher and 0.89 with an R4 W0.5 teacher; with the
latter the MSE of the card output for the test frames is 3.67e-6 (0.9999
times that of the fixed-point model), with the same build.

The kernel now has one task for a stage of the analysis and of the
synthesis (`stage`: the same rotation units for both, all rotations from A
to B after the atom extension from B to A; in the synthesis the estimator
idles and the angle words come from qmem), the angle words collected by a
task of their own (`collectAngles`), and the read requests of the DCT
issued in its pixel loop. Separate tasks for the analysis and the
synthesis (with eight columns at a time, or more residual blocks) did not
route with three units (LUT: about 160 k per unit). With the build of R3
W1/3 (`build_fhd3_sh.sh`, the options of `build_fhd3_w033.sh`) the three
units run at 300 MHz with 124 k LUT, 166 k registers, 1342 DSP, 230 BRAM
and 265 URAM per unit; the output is that of the earlier kernel (MSE of
the test frames 3.67e-6 with the R3 W1/3 network of 1600 epochs), in
0.054 s per frame (card and transfers; 0.059 s with the earlier kernel,
measured alike), with 59.8 W of board power under load (60.4 W): 4.9 J per
frame instead of 5.2 J (with the overhead of MATLAB). `build_fhd3_r5w033.sh`
and `build_fhd3_r5w033_u.sh` (R5 W1/3, weights in BRAM with `-DEST_W_BRAM`
or in URAM) are the builds that did not route with the earlier kernel.

`salsun2d_band_df_mex` now takes any number of frames in one call: frame j
runs on unit mod(j, units), and every unit has two sets of frame buffers,
so that the next frame of a unit goes to the card while it works on one
and the output of a frame comes back while it works on the next
(`salsun2d_band_df_u250` passes all frames at once). With the same
output bit by bit, 60 frames take 0.051 s per frame with `build_fhd3_sh.sh`
including MATLAB (0.077 s before; 0.058 s with `build_fhd3_w033.sh`): the
time of the kernels, about 0.050 s.

With the angles in DDR again (`-DQMEM_DDR=1`: the `qmem` argument after
`stats_out`, which `salsun2d_band_df_mex` detects) and the weights and the
skip FIFOs of the estimator in block RAM (`-DEST_W_BRAM`), a unit takes
about 100 URAM instead of 265, so that bands of 41 block rows fit (7 bands
per frame instead of 9 of 31). `build_fhd3_qd.sh` (three units,
`band_df_3cu_qd.cfg`) runs at 300 MHz; on the card the output is that of
the fixed-point model (MSE of the test frames 3.666e-6 with the R3 W1/3
network of 1600 epochs, 0.9999 times that of the model), in 0.0488 s per
frame including MATLAB (`build_fhd3_sh.sh` measured alike: 0.0508 s), with
64.7 W of board power under load: 3.16 J per frame (3.29 J).

With the band buffers A and B in two banks (the first and the second half
of the coefficients of a block, 256 bits each), the IDCT of a band during
the DCT of the next (`idctAndDct`), and the coefficients, the Givens
rotations, the DCT, the IDCT and the atom extension in fixed point (the
coefficients in [18 15], rounded after every rotation and transform; the
pixels in [18 17], the cosines and sines in [18 16]: one DSP per product;
`COEF_W` and `COEF_I` of `band_df.h`), `build_fhd3_fx.sh` (three units)
runs at 300 MHz (WNS -0.001 ns, 299.9 MHz after the scaling of v++), with
90 k LUT, 119 k registers, 1118 DSP, 307 BRAM and 56 URAM per unit after
routing. By the HLS (one unit, the same flow) the LUT fall from 231 k to
190 k, the registers from 312 k to 221 k and the DSP from 1419 to 1109
(the rotations, the DCT and IDCT, the atom extension and the gather). In a
model of the rotations and the DCT in MATLAB (three frames of FHD), 18
bits of the coefficients give 1.0008 times the MSE of single precision,
16 bits 1.012 times. On the card the output is within 0.0020 of the
fixed-point model (MSE of the test frames 3.669e-6, 1.0008 times that of
the model), in 0.0478 s per frame including MATLAB, with 60.5 W of board
power under load: 2.89 J per frame (3.16 J with `build_fhd3_qd.sh`). The
range of the coefficients (+-4) is that of the test frames (at most 1.28,
with a guard bit): for images of a larger range (the DC coefficient of a
bright block of [0, 1] reaches 4), one more integer bit (`-DCOEF_I=4`) is
needed.

With the angle words in DDR written in one burst per stage and read in one
burst per stage (`hls::burst_maxi`; before, `collectAngles` wrote one burst
per group and waited for its write response), `build_fhd3_ca.sh` (three
units) runs at 300 MHz. In the co-simulation (a frame of 80 x 200, bands
of 6 block rows, `-m_axi_latency 200`) a frame takes 924 k cycles instead
of 1432 k, but on the card a unit takes 131.7 ms per frame instead of
137.2 ms (4 % less): the latency of 200 cycles overstated the wait for the
write responses. The output is that of `build_fhd3_fx.sh` (MSE of the test
frames 3.669e-6, 1.0008 times that of the fixed-point model), in 0.0460 s
per frame including MATLAB, with 60.1 W of board power under load: 2.77 J
per frame (2.89 J with `build_fhd3_fx.sh`). The co-simulation needs a
frame of at least (BAND + 2 HALO) * 4 rows (80 with bands of 6), or the
reads of a band pass the end of the frame.

With the default latency of the AXI ports in the co-simulation (64, that
of the builds), `build_fhd3_fx.sh` takes 967 k cycles and
`build_fhd3_ca.sh` 906 k (6.4 % less; 4.0 % on the card). By the dataflow
profile of the co-simulation (`-enable_dataflow_profiling`), stage 0 waits
for the FC of the estimator (26 % of a band), stages 1 to 4 for `gather`
(41 %: 104 cycles per group in three loops, while the FC takes 72), and
the synthesis stages for `rotate` (22 %). With the gather in one pipelined
loop over the groups and their neighbors (the own blocks go to the
rotation as the neighbor (1, 1) is read, and the neighbor (0, 0) of the
next group is read during the last neighbor of a group),
`build_fhd3_ga.sh` (three units) runs at 300 MHz: 844 k cycles in the
co-simulation, 119.7 ms per frame and unit on the card instead of 131.7
ms. The output is the same, in 0.0420 s per frame including MATLAB, with
61.2 W of board power under load: 2.57 J per frame.

With two Givens rotations per cycle (`SLOTA` and `SLOTB` of `band_df.cpp`:
the 28 rotations of a half in 16 steps of rotations of disjoint pairs of
channels, which commute bit by bit; in stage 0 the rotations of W and U at
once), `rotate` takes 10.0 k cycles instead of 16.0 k at most (by the HLS,
one unit: 49 DSP instead of 33, 40 BRAM instead of 20, 40 k LUT instead of
32 k). `build_fhd3_gp.sh` (three units) runs at 300 MHz: 779 k cycles in
the co-simulation, 111.4 ms per frame and unit on the card. The output is
the same, in 0.0392 s per frame including MATLAB, with 62.2 W of board
power under load: 2.44 J per frame.

By the profile of `build_fhd3_gp.sh`, stages 1 to 4 wait for the layer
normalization (82 cycles per group in a loop per group, while the FC takes
72) and the DCT/IDCT for its pixel per cycle (9 % of a band). With the
sums and the normalization of a layer each in one pipelined loop over the
groups, and the DCT/IDCT at two pixels per cycle (64-bit words of two
rows of pixels for `src` and `dst`; the memory layout is the same),
`build_fhd3_ab.sh` (three units) runs at 300 MHz: 712 k cycles in the
co-simulation, 102.1 ms per frame and unit on the card. The output is the
same, in 0.0361 s per frame including MATLAB, with 63.3 W of board power
under load: 2.29 J per frame.

The synthesis stages wait for `rotate` (19 % of a band), which read a
tile, rotated it and wrote it in turn. With the writes of a tile along
with the reads of the next in one pipelined loop (a block in place of a
block, written out before the block of the next tile takes its place; the
words of the angles at the same time, a cycle later to `qa`), a tile of
stages 1 to 3 takes 1155 cycles instead of 1650. `build_fhd3_c.sh`
(three units) runs at 300 MHz: 673 k cycles in the co-simulation, 96.4 ms
per frame and unit on the card. The output is the same, in 0.0343 s per
frame including MATLAB, with 63.9 W of board power under load: 2.19 J per
frame.

Stage 0 waits for the FC layers of its residual blocks (270 cycles per
group of blocks, 35 % of a band). With two outputs per cycle in these
layers (`-DEST_OPAR_R=2`; a pass of a layer now also covers the sending of
its outputs, one per cycle, so that the layers with few inputs and many
outputs of stages 1 to 4 idle instead of not fitting), a group of stage 0
takes 150 cycles, those of the output layer, and stages 1 to 4 their 72 as
before (they wait for the reading of their inputs). `build_fhd3_d.sh`
(three units, 1883 DSP per unit instead of 1163) does not meet the timing
at 300 MHz and runs at 288 MHz: 573 k cycles in the co-simulation, 85.5 ms
per frame and unit on the card. The output is the same, in 0.0307 s per
frame including MATLAB (more than 30 frames per second), with 69.3 W of
board power under load: 2.13 J per frame.

What did not route, or did not synthesize (Vitis 2024.1):

- Four units. With the URAM of a unit below the 128 of SLR1, the block
  RAM of SLR1 overflowed first (the shell takes about 164 RAMB18 there);
  narrower ports for the small parameters (`max_widen_bitwidth=32`: 2
  RAMB18 instead of 30), the skip FIFOs and the angle words in URAM and
  the FIFOs of the FC outputs in LUTRAM brought a unit to 475 RAMB18 by
  the HLS, but the unit in SLR1 did not route (congestion level 7, beside
  the shell) with any placement tried. A smaller unit for SLR1 does not
  fit either by the HLS: with 12 instead of 24 inputs per lane of the FC
  (half the throughput of the estimator) and 3 instead of 5 columns per
  rotation, the LUT fall only 16 % (232 k to 195 k) and the block RAM
  rises to about 660 RAMB18 after Vivado, above the about 604 free in SLR1.
- The IDCT of a band during the DCT of the next one, and the transfers of
  the tiles of the rotations during the rotations, with three units:
  routing failed at the ports of the band buffers A and B (URAM, 512 bits,
  both ports busy at once), 427 to 99645 overlapping nodes with four
  placements for the first overlap alone, about 15 k to 283 k with both.
  The first overlap added to the three units above, without any of the
  changes made for four units, failed likewise (peak congestion 98 %,
  about 64 k overlapping nodes left, at A of one unit and the FC of
  another). With A and B in two banks and the fixed point above, it routes
  (`build_fhd3_fx.sh`).
- Vitis HLS crashed (segmentation fault in the loop flatten cost model)
  with the second overlap and some choices of URAM for the FIFOs, and with
  LUTRAM bindings of the buffers of the rotations or of the AXI ports.

Ranges of the fixed point (`EST_DEFS` of the Makefile and of
`run_csim_band.tcl`; the defaults are those of the builds above):

- `-DEST_IN_SCALE_BITS=4`: estimator inputs within +-4 instead of +-1, the
  format of the coefficients (`COEF_I=3`), so they are neither rounded nor
  saturated. Natural images reach 2.2.
- `-DEST_WGT_I=3`: weights within +-4 instead of +-2, still 18 bits. The
  host needs `WeightFractionBits=15` (`salsun2d_band_df_u250`,
  `pack_est_df`, `export_band_df`).
- `-DCOEF_WRAP=1`: the DCT and the atom extension wrap on overflow (two's
  complement) instead of saturating, as the rotations do; an idea of Shogo
  Muramatsu. Their sums are linear, so an overflow on the way cancels if
  the result is in range. The estimator inputs and the weights must not
  wrap: the first go to the squares of the LayerNorm, the second are
  factors of products.

C simulation with the estimators of `build_fhd3_d.sh`, 80 x 120, angles of
10 bits, MSE of a bright crop of a BSDS500 test image: 1.191e-4 with the
defaults (as before these options), 7.05e-5 with +-4 / +-4, the same with
`COEF_WRAP=1` (floating point 6.95e-5); within 0.6 % of the fixed-point
model.

Synthesis of one unit with the options of `build_fhd3_d.sh` for 300 MHz
(logic synthesis by Vivado 2024.1, before placement and routing):

| ranges | LUT | FF | DSP | RAMB18 | URAM | longest path |
|---|---|---|---|---|---|---|
| defaults | 115,063 | 133,084 | 1,883 | 830 | 56 | 2.801 ns |
| +-4 / +-4 | 114,880 | 132,997 | 1,883 | 830 | 56 | 2.801 ns |
| +-4 / +-4, `COEF_WRAP=1` | 113,268 | 131,664 | 1,883 | 830 | 56 | 2.801 ns |

The wider ranges cost nothing, and the wrapping saves 1.4 % of the LUT and
1.0 % of the FF, in the DCT, the IDCT and the atom extension. The longest
path is in the FC layers of the estimator in all three. The defaults meet
300 MHz here too but ran at 288 MHz after routing. The last row was built
together with boundary termination (`build_fhd3_t.sh`, below).

Boundary termination (`-DTERMINATION=1`; circular by default): the atom
extension stays circular, and the estimator reads zeros for the neighbors
beyond the frame and for the blocks that received the coefficients of the
opposite boundary (the first column in stage 1, the first row in stage 3),
whose angles are zero, as `salsun2d_infer` computes it for parameters
trained with `BoundaryOperation='Termination'`. It needs such parameters
(`salsun2d_band_df_u250(...,BoundaryOperation='Termination')`; checked in
`export_band_df` too) and whole angles (`QOFS` = `QBITS`).

C simulation, 160 x 120 in bands of 6 rows, a bright crop of a BSDS500 test
image and a wave frame, MSE of the kernel and its ratio to the fixed-point
model:

| boundary, ranges | natural, 10 bits | wave, 10 bits | natural, 18 bits | wave, 18 bits |
|---|---|---|---|---|
| circular, defaults | 2.432e-5 (0.997) | 1.048e-6 (1.003) | 2.400e-5 (1.000) | 1.038e-6 (1.005) |
| termination, defaults | 2.551e-5 (0.998) | 1.488e-6 (1.003) | 2.513e-5 (1.000) | 1.474e-6 (1.002) |
| termination, +-4 / +-4, `COEF_WRAP=1` | 1.953e-5 (1.003) | 1.488e-6 (1.003) | 1.919e-5 (1.000) | 1.474e-6 (1.002) |

(parameters trained with each boundary; bits of the angles). The circular
results equal those of the source before this option. With 18 bits the
test bench reports a failure for all of them, also for the source before:
its limit of 1e-4 per sample is below their largest differences (2.4e-4 to
5.8e-4). By the HLS for the size of `build_fhd3_d.sh`, termination with
+-4 / +-4 and `COEF_WRAP=1` takes 240 k LUT and 225 k FF per unit
(defaults: 240 k and 229 k), the same DSP, block RAM and URAM, the same
cycles within 0.001 % and all loops at the same intervals.

`build_fhd3_t.sh` is `build_fhd3_d.sh` with `-DTERMINATION=1`,
`-DEST_IN_SCALE_BITS=4`, `-DEST_WGT_I=3` and `-DCOEF_WRAP=1`, the build for
the parameters trained with boundary termination. It meets the timing at
300 MHz (three units, 18.5 h for the linking):

| build | clock | slack at 300 MHz | LUT | FF | BRAM | URAM | DSP |
|---|---|---|---|---|---|---|---|
| `build_fhd3_d.sh` | 288 MHz | -0.138 ns | 289,573 | 396,061 | 1,245 | 168 | 5,649 |
| `build_fhd3_t.sh` | 300 MHz | +0.018 ns | 286,881 | 393,512 | 1,245 | 168 | 5,649 |

(three units together, without the platform; BRAM in blocks of 36 kbit).
Whether the clock comes from the changes or from the variation between
runs of the placement and routing was not examined; the slack is small.

On the card, Full HD, 60 s of continuous operation (three runs, the same
time per frame in all):

| build | per frame and unit | per frame, with MATLAB | power under load | idle | energy per frame |
|---|---|---|---|---|---|
| `build_fhd3_d.sh` | 85.5 ms | 0.0307 s | 69.3 W | 48.5 W | 2.13 J |
| `build_fhd3_t.sh` | 81.5 ms | 0.0284 s (35.2 fps) | 66.1-66.8 W | 45.5-46.6 W | 1.88-1.90 J |

The two builds ran on different machines and cards (same model and shell),
so all but the time per unit also contain the differences of these. MSE of
the output of `build_fhd3_t.sh` against the models computed by
`salsun2d_infer` (the Full HD frames of `../README.md`, "Comparison with block DCT and an
LPPUFB with shared angles"):

| trained on | data | card | card / fixed-point model | loss to floating point |
|---|---|---|---|---|
| wave | 3 wave frames | 3.928e-6 | 1.0004 | 0.015 dB |
| wave | 6 natural images | 1.993e-5 | 1.0001 | 0.014 dB |
| BSDS500 | 3 wave frames | 4.207e-6 | 1.0012 | 0.006 dB |
| BSDS500 | 6 natural images | 3.477e-6 | 1.0016 | 0.084 dB |

Within 16 pixels of the frame edges the ratio to the fixed-point model is
0.9995 to 1.0094. The largest difference of a sample from that model is
0.002 to 0.020, as for `build_fhd3_d.sh`.

### Processing the bands as the lines arrive

With boundary termination the output of a band does not depend on the
opposite edge of the frame, so a band can start as soon as its rows and the
7 rows below have arrived. `host_stream.cpp` (XRT, no MATLAB) does this with
the same xclbin of `build_fhd3_t.sh`: one band per kernel call, on the three
units in turn, with two sets of frame buffers per unit. The arrival of the
lines is simulated (evenly spaced, without blanking); there is no camera.

```
export_band_stream(outDir,u,params,yref)       % MATLAB: frames, parameters, expected output
g++ -O3 -march=native -std=c++17 -I/opt/xilinx/xrt/include host_stream.cpp \
    -o host_stream -L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid -pthread
./host_stream <xclbin> <outDir> band 30 900    # mode, frames/s of the arrival, frames
```

On the card, Full HD at 30 frames/s, from the start of the arrival of a
frame until the output is in the memory of the host (with the transfers and
the reordering of the pixels; median over 300 frames, 900 for `band`):

| mode | first output | last output | throughput without waiting for the lines |
|---|---|---|---|
| `whole`: after the frame has arrived, a frame per unit | 120.9 ms | 120.9 ms | 36.7 fps |
| `split`: after the frame has arrived, its bands on the three units | 49.0 ms | 73.8 ms | not measured |
| `band`: each band when its rows have arrived | 21.3 ms | 49.6 ms | 35.0 fps |

In the mode `band` a line comes out at most 22.5 ms after it arrived, and
the delay did not grow over 900 frames (last output after at most 50.2 ms).
A call takes 12.3 ms per band, against 81.5 ms for the seven bands of a
frame in one call, hence the lower throughput. The times do not include
reading a camera, converting its pixels or a display.

The atom extension still reads rows of the opposite edge, to which the
program writes zeros. The output is the same for every repetition of an
input, but not identical to that of whole frames: it differs in the first 3
and the last block row at most, by up to 1.5e-3 (natural images) and 1.5e-5
(wave), and the MSE by less than 0.002 %. The rounding of (a + b) / 2 in the
atom extension is the likely cause; this was not examined further.

`tb_band_fhd.cpp` and `tb_band_split.cpp` are not yet updated to these
estimators.

## Kernel that flows through the frame (`flow_top.cpp`)

The band kernel computes the stages one after another over a band and
keeps its coefficients and angles in the meantime. With boundary
termination no block needs the opposite edge of the frame, so the stages
can follow one another down the frame instead, a few block rows apart, and
only those rows are kept. `flow_top.cpp` does this:

- The frame is split side by side into one part per unit, each with the 7
  block columns on both sides that its output depends on: for Full HD
  (480 block columns) the columns 0-161, 162-317 and 318-479, from
  memories of 170 columns. The frame is line by line on both sides of the
  kernel; nothing is transposed.
- The memory of a unit grows with the width of its part, not with the
  height of the frame.
- All stages share one estimator (`est_fl.cpp`, the layers of `est_df.cpp`)
  and one rotation unit, group by group. The rotated blocks return to the
  input of the next stage, so the tasks form a cycle. A group starts only
  if its blocks are there and all results under way fit into the streams
  behind it, so the cycle cannot block itself.
- The atom extension keeps the coefficients that would cross the frame at
  the boundary. The output differs from that of `band_df.cpp` by the
  rounding there: in at most 2.1 % of the pixels of a Full HD frame, by up
  to 3.3e-3, and the MSE to the input by at most 0.002 % (6 natural and 3
  wave frames). `flow_ref.cpp` computes the same from the whole frame at once
  (`LOCAL_EXT=1` in `band_df.h`, off by default) and is the reference for
  all comparisons below.

The time follows from the cycles: 14,904 per block row of 170 columns in
the RTL simulation (14,892 by design), 4.07 million for a Full HD frame, so
13.6 ms or 74 fps at 300 MHz; 60 fps need 244 MHz.

Build (`build_flow3.sh`, three units, the estimators and number formats of
`build_fhd3_t.sh`), three units together without the platform:

| build | clock | slack at 300 MHz | LUT | FF | BRAM | URAM | DSP |
|---|---|---|---|---|---|---|---|
| `build_fhd3_t.sh` | 300 MHz | +0.018 ns | 286,881 | 393,512 | 1,245 | 168 | 5,649 |
| `build_flow3.sh` | 300 MHz | +0.012 ns | 313,509 | 414,530 | 858 | 42 | 5,583 |

On the card, Full HD (`host_flow.cpp`, XRT, no MATLAB), 300 frames without
waiting between them:

| data | per frame | throughput | kernel, per frame and unit |
|---|---|---|---|
| 6 natural images, repeated | 13.49 ms | 74.1 fps | 13.41-13.44 ms |
| 3 wave frames, repeated | 13.51 ms | 74.0 fps | 13.42-13.47 ms |

(kernel: medians of the three units). `build_fhd3_t.sh` reached 35.2 fps
with MATLAB and 36.7 fps with `host_stream.cpp`, on another card of the
same model. The transfers, 2 to 5 ms
per frame and direction, overlap the kernel. All pixels of these and the
other frames run (909 in all) equal the reference bit by bit, and nothing
was written outside the parts.

With frames arriving at 60 fps the units kept up over 300 frames. The
output was in the memory of the host 21.4 ms after the last line of the
frame had arrived (median; at most 23.5 ms). The host starts a frame only
when all its lines are there, so the time in which a frame arrives
(16.7 ms) adds to this; starting with the first lines would need a kernel
that waits for lines, which is not implemented. The power was not measured.

```
export_band_stream(outDir,u,params)            % MATLAB: frames and parameters
./csim_flow.sh <outDir> 1080 1920 170 "0,162,0 162,318,155 318,480,310"
                                               # the reference yref.bin; C simulation of the first frame
./build_flow3.sh                               # about 13 h, build/hw_b3/flow.xclbin
g++ -O3 -march=native -std=c++17 -I/opt/xilinx/xrt/include host_flow.cpp \
    -o host_flow -L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid -pthread
./host_flow build/hw_b3/flow.xclbin <outDir> 0 300 170 3 0:162:0 162:318:155 318:480:310
```

Other checks, all equal to the reference: the RTL simulation
(`run_hls_flow.sh`) of four small frames or parts of them, and of six with
random pauses in the models of the memories; the hardware emulation of
three units with `host_flow.cpp` (120 x 160, two frames). The RTL
simulation must run without the deadlock detection, and the emulation
prints its messages: it takes the cycle of the tasks for a deadlock, but
all runs completed. Software emulation does not work for this kernel.

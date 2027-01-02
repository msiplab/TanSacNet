# SA-LSUN 2-D: GPU training and FPGA inference

HW/SW co-design of the 2-D SA-LSUN in `../salsun/main_salsun2d.m`: the
network parameters are trained on the GPU, and inference (analysis, coefficient
mask and synthesis) runs on an Alveo U250.

```
temsip07 (GPU)                  temsip02 (FPGA build)                temsip07 (FPGA)
train on GPU ──> params (.mat) ───────────────────────────────────> FPGA inference ──> compare with GPU
                                 MATLAB reference -> HDL Coder ->
                                 Vitis HLS -> v++ -> xclbin ───────> (copy xclbin)
```

## Status

| Step | Description | Status |
|---|---|---|
| 1 | MATLAB reference implementation without Deep Learning Toolbox | done |
| 2 | HLS-friendly rewrite (fixed sizes, loops, parameters as arguments) | done |
| 3 | HDL Coder -> Vitis HLS, `sw_emu`, hardware build on temsip02 | whole-frame builds failed in routing (see Slack); streaming band design built (237.7 MHz) and validated on the U250: 10 frames match the reference to 8e-7; 90-lane engine failed timing (congestion); fixed-point estimators validated on the U250 (SLR3, 234.0 MHz, 0.43 s/frame); retrained estimators with 3 residual blocks of width 1: 248.5 MHz, 0.29 s/frame (slower than an optimized CPU or GPU implementation; see "Fair comparison with CPUs and GPUs"); Full HD dataflow band kernel (`proto/`), three units at 300 MHz: 0.131 s/frame, 8.1 J/frame, a third of the energy of the A800; angles on chip (10 bits): 0.128 s/frame, 8.05 J/frame |
| 4 | GPU training -> FPGA inference -> comparison in one script on temsip07 | |
| 5 | Fixed-point conversion and accuracy evaluation | fixed-point estimators in the band design, validated on the U250 |

## Files

| File | Description |
|---|---|
| `salsun2d_extract_params.m` | Extracts all parameters from a `dlnetwork` (Mode `'Whole'`, ThetaMode `'Reuse'`, optional `Lv1_AcMask`) into a plain struct |
| `salsun2d_infer.m` | Reference inference: `[y,coefs,thetas] = salsun2d_infer(x,params)` |
| `salsun2d_cast_params.m` | Casts the parameters, e.g. to double for a high-precision reference |
| `Salsun2dInferTestCase.m` | Compares `salsun2d_infer` with `predict` of the `dlnetwork` |
| `salsun2d_base_field.m` | Base field separation of a sequence: none, batch time average, or causal first-order IIR (`Rho`), on the whole frame or the block-DC part only |
| `salsun2d_infer_sequence.m` | Frame-by-frame inference of a sequence with base field and causal standardization statistics (`'image'`, `'previous'`, `'ema'`, `'fir2'`); reference for a streaming implementation |
| `Salsun2dSequenceTestCase.m` | Tests of the two above and of the `Statistics` option of `salsun2d_infer` |
| `salsun2d_wave_data.m` | Wave equation data of `../salsun/createdata_waveEq.m`, vectorized |
| `measure_receptive_field.m`, `measure_statistics_stability.m` | Measurements for the discussion on tiled/streamed processing (receptive field, frame-to-frame stability of the standardization statistics) |
| `salsun2d_hls_band.m` | Streaming HLS design: one band of `BandRows` block rows with `L.Halo` = 7 rows of circular context; angles on chip; statistics given per channel; returns the band and the channel sums |
| `hls/salsun2d_band_kernel.cpp`, `.cfg` | Vitis kernel: one frame per run, bands with halo loaded from DDR, valid rows stored, sums accumulated; placed in SLR0 |
| `mex/salsun2d_band_mex.cpp`, `salsun2d_band_u250.m` | Run the band kernel from MATLAB (one frame per call; statistics policy on the host) |
| `salsun2d_band_frame.m`, `salsun2d_band_sequence.m`, `salsun2d_stats_from_sums.m` | Host logic of the band kernel in MATLAB (same band schedule), sequence driver with previous / EMA / FIR statistics |
| `Salsun2dHlsBandTestCase.m` | Band design vs. reference stream, frame assembly, moved last band |
| `salsun2d_band_fixed_model.m`, `salsun2d_round_fixed.m` | Reference model of the fixed-point estimators of the band design (rounded weights, quantizer), and the rounding of `ap_fixed` (nearest, saturate) |
| `salsun2d_calibrate_formats.m`, `salsun2d_static_quantizer.m`, `evaluate_salsun2d_fixed_estimator.m` | Fixed-point formats from calibration frames, quantizer with fixed formats, and the evaluation of the estimators with fixed formats |
| `salsun2d_check_band_mask.m` | Checks that the coefficient mask suits the band design (last stage reduced to 7 angles) |
| `salsun2d_infer_klt.m` | SA-LSUN with local KLT rotations instead of the estimators, a naive training-free baseline for the study below (not a local block PCA; see there) |
| `evaluate_salsun2d_baselines.m` | Dimensionality reduction of SA-LSUN against block DCT, an LPPUFB with shared angles and an LSUN with angles per position, with 2 of 16 coefficients kept, on wave data or natural images (see "Comparison with block DCT and an LPPUFB with shared angles") |
| `train_salsun2d_lsun.m`, `salsun2d_invariant_estimator.m`, `salsunInvariantAngleLayer.m`, `salsun2d_extract_invariant.m` | Training of the shared-angle baseline: the SA-LSUN network with one set of learned angles shared by every block, which is a 2-D nonseparable LPPUFB (type-I NSOLT), not an LSUN |
| `salsun2d_natural_data.m`, `train_salsun2d_natural.m` | Natural training images from a folder (gray, center crop, offset) and the training of the estimators of the U250 configuration on them |
| `salsun2d_hls_layout.m` | Fixed configuration of the HLS version and offsets of each parameter in the packed vector |
| `salsun2d_pack_params.m` | Packs the parameters into one single vector (489,085 values) and checks the configuration |
| `salsun2d_hls.m` | HLS version: `y = salsun2d_hls(x,w)`, explicit loops only |
| `Salsun2dHlsTestCase.m` | Compares `salsun2d_hls` with `salsun2d_infer` |
| `salsun2d_create_test_network.m` | Network with randomly perturbed parameters, used by the tests (optional `BoundaryOperation`, `EstimatorFunction`, `EstimatorOptions`) |
| `Salsun2dPluggableTestCase.m` | Plug-in estimators and the boundary operation `'Termination'` in `salsun2d_extract_params` and `salsun2d_infer` |
| `salsun2d_assert_plain.m` | Refuses parameters with `'Termination'` or another estimator in the functions that support only circular boundaries and the default estimator |
| `salsun2d_hls_tb.m`, `run_salsun2d_hls_codegen.m` | HDL Coder (Vitis HLS 2024.1) code generation into `codegen/salsun2d_hls/hdlsrc` |

```matlab
params = salsun2d_extract_params(reconnet);   % reconnet as in main_salsun2d.m
y = salsun2d_infer(single(x),params);         % same as reconnet.predict
w = salsun2d_pack_params(params);
y = salsun2d_hls(single(x),w);                % HLS version, same result
runtests({'Salsun2dInferTestCase','Salsun2dHlsTestCase'})
run_salsun2d_hls_codegen([300 300])           % Vitis HLS C++ for 300 x 300 images
```

## Streaming options (reference only)

`salsun2d_infer_sequence` adds two options that a streaming FPGA
implementation can realize causally, without waiting for the whole frame
or sequence. Both are open loop (computed from the original frames):

- `BaseField='iir'`: a leaky integrator b_t = Rho*b_(t-1) + (1-Rho)*base(u_t)
  of the block-DC part (`Scope='dc'`) or the whole frame; the network
  processes u - b_(t-1) and b_(t-1) is added back to the output.
- `Statistics='previous'|'ema'|'fir2'`: the estimator inputs are
  standardized with the statistics of the previous frame(s) instead of
  the current frame. `salsun2d_infer(x,params,Statistics=stats)` takes
  such statistics and returns the measured ones.

With `BaseField='none'` and `Statistics='image'` the result equals
`salsun2d_infer` frame by frame; with a base field and no mask the
reconstruction is still perfect. The HLS design does not have these
options yet; they are meant for evaluation with trained networks first.

## Structure of the inference

Analysis: block DCT -> initial rotation -> [atom extension -> intermediate
rotation] x 4 (right, left, down, up) -> coefficient mask. Synthesis runs the
same stages in reverse with transposed rotations and the final rotation, then
the block IDCT. Only the analysis side has angle estimators (5 of them); the
synthesis side reuses their angles.

Each estimator: neighbor blocks (3 x 3, circular boundary) -> standardization
over all blocks of the image -> 3 residual blocks (LayerNorm, FC, GELU with
tanh, FC, skip) -> FC to the angles. With block 4 x 4, overlap 3 x 3 and
width 2, this is about 480k multiply-accumulates per block, almost all in the
estimators.

## Plug-in estimators and the boundary operation 'Termination'

`fcn_createsalsunlgraph2d` takes `EstimatorFunction` (the estimator of every
rotation, see the interface there) and `BoundaryOperation`. The MATLAB
reference follows both:

- `salsun2d_extract_params` recognizes the default estimator
  (`fcn_createparamestimator2dlgraph`) and the estimator of constant angles
  (`fcn_createconstestimatorlgraph`, `Type` `'constant'`); for another
  estimator, `EstimatorExtractor=f` gives `est = f(getLayer,prefix)` with a
  function handle `est.Function(Y,est,q)` that `salsun2d_infer` calls for the
  angles.
- `BoundaryOperation='Termination'`, as in the NSOLT of SaivDr: the stages
  with the target channels `'Difference'` (h1 after `'Right'`, v1 after
  `'Down'`) rotate the blocks of the first column (row), which hold the
  coefficients of the opposite boundary after the circular shift, by -I (zero
  angles, Mus = -1), and the next stage shifts those coefficients back. The
  estimators of these stages see zeros for those blocks, and the default
  estimator takes zeros beyond the boundary (`Padding` `'zero'` of
  `salsunLocalStateExtraction2dLayer`). No basis function wraps around: the
  coefficients of the first block column (row) do not depend on the pixels
  of the last one (up to rounding, `Salsun2dPluggableTestCase`).
- `train_salsun2d_variants` passes `BoundaryOperation`, `EstimatorFunction`,
  `EstimatorOptions` and `EstimatorExtractor` on; with `'Termination'` the
  distillation compares the angles after the termination.

With the default estimator and `'Circular'` the outputs of `salsun2d_infer`
are those of the earlier code bit by bit (four trained networks), and the
extracted parameters only gain the fields `BoundaryOperation`, `Padding` and
`Termination`. The fast MEX inference, the HLS versions, the band designs and
the U250 kernels support only circular boundaries and the default estimator,
and refuse other parameters (`salsun2d_assert_plain`), except the dataflow
kernel of `proto/` built with `TERMINATION=1`, which takes `'Termination'`
(`salsun2d_band_df_u250(...,BoundaryOperation='Termination')`). The GPU inference
(`salsun2d_infer_fast` with a `gpuArray`, i.e. `salsun2d_infer_gpu`) also
takes `'Termination'` with estimators that use no statistics of the frame
(`StandardizationScope` `'layer'` or `'none'`); `salsun2d_infer_fast` on the
CPU refuses it.

## Streaming design for the FPGA (band-wise, overlap-save)

`salsun2d_hls_band` implements the streaming form validated with
`salsun2d_infer_stream`: a frame is processed in bands of `BAND` block
rows, each with `L.Halo` = 7 block rows of circular context above and
below (6 for the structural receptive field of the analysis, 1 for the
synthesis; with this halo a band equals whole-frame processing exactly).
The angles of a band stay on chip, the standardization statistics are an
input (per channel and estimator) and the channel sums of the valid
blocks are an output, so the policy (previous frame, EMA, 2-tap FIR)
stays on the host.

```sh
make xclbin TARGET=sw_emu DESIGN=salsun2d_hls_band SZY=32 SZX=32 BAND=2
make xclbin TARGET=hw DESIGN=salsun2d_hls_band BAND=16        # 300 x 300, 5 bands
```

```matlab
build_mex_salsun2d
y = salsun2d_band_u250(u,params,'hw',BandRows=16,Statistics='fir2');
```

Software emulation (32 x 32, band 2, trained parameters): kernel vs.
whole-frame reference 5e-7, statistics within 1e-6. HLS for 300 x 300
with 16-row bands: URAM 38%, BRAM 24%, DSP 14%, LUT 42% of one SLR,
Fmax 369 MHz (two floats per URAM word with `ARRAY_RESHAPE`; without it
URAM is 86%). Compute overhead (16 + 14)/16 = 1.9x, plus the moved last
band: 5 bands of 30 rows for 75 rows, 2.0x.

Hardware (U250, temsip02, 2024.1): the build runs through place and
route without congestion warnings (3 h 46 m); the kernel clock is scaled
to 237.7 MHz. Ten frames of the wave data (300 x 300, FIR-2 statistics)
match the whole-frame reference with the same statistics to 8e-7, and
the statistics are exact because the rows repeated by the moved last
band are left out of the sums (`skipRows`). Throughput: 2.7 s/frame on
the card against 1.06 s/frame for the MATLAB reference on the CPU; the
kernel is a single unpipelined band engine (15 lanes), so the remaining
work is throughput, not correctness.

### Throughput of the band engine

Cycle budget of the 15-lane engine from the HLS report, per band of 16
rows (about 127 M cycles measured): fully connected layers 62% (two
groups of 15 blocks per weight), rotations 12-18% (one Givens generator
per block, sequential products), LayerNorm / GELU / residual add 15%,
feature extraction 4%, band load and store under 1% (so overlapping the
DDR transfers with the computation would gain nothing). The revised
engine processes a group of `L.NColGroup` = 3 columns at a time with one
lane per block in the fully connected layers (90 lanes, one weight per
cycle), pipelines the feature extraction, the residual add and the
LayerNorm (15 lanes), the GELU (3 tanh units) and the rotation products,
and shares one instance of each rotation function between analysis and
synthesis. HLS estimate: about 39 M cycles per band (3.3x), LUT 46%,
DSP 33%, BRAM 34%, URAM 19% of one SLR. Two pitfalls met on the way:
`mod` on doubles inside a pipelined loop becomes a 2100-cycle `fmod`
replicated per pipeline stage (1.2 M LUT), so circular indices are
integer; and the two generator calls of an unrolled block pair are
serialized by HLS on one instance.

The 90-lane engine routed but failed timing: congestion level 6-7 in
SLR0, the worst kernel path (in the 15-lane LayerNorm, reaching the 90
banks of the intermediate arrays) had 6.3 ns of route delay, and the
DDR clocks of the shell missed their target, which stops the build. The
engine is now built with one column group (`L.NColGroup` = 1, 30 lanes
in the fully connected layers: one weight per cycle for the 30 blocks of
a column, 2x the 15-lane engine), LUT 34%, DSP 23%, BRAM 12% of one
SLR. `hls/salsun2d_band_kernel_slr2.cfg` (with `LINK_CFG=`) places the
kernel in SLR2 with DDR[2] and congestion-oriented directives, for
trying the 90-lane engine away from the shell.

Hardware, 30-lane engine with the matrix rotations (one column group):
built in 3 h 27 m with congestion warnings but without failing shell
clocks, kernel clock 238.8 MHz; ten frames match the reference to
7.5e-7; 1.52 s/frame for the kernel call (1.61 s/frame with the host
policy), against 2.68 s/frame for the 15-lane engine (1.76x) and 0.92
s/frame for the MATLAB reference on the CPU.

### The estimators predict rotation angles

Measured with the trained parameters (frames 11-15, MSE relative to the
reference): angle noise of 0.003 / 0.01 / 0.03 rad gives 1.03 / 1.28 /
3.5, so the angles need about 11-12 bits; constant angles (no
adaptation) give 162 and angles computed on every other block 86, since
neighboring angles differ by 0.11-0.35 rad against a spread of 0.3-0.9
rad (the local adaptation is essential). The output layer is 3% of the
multiply-adds of the estimators; the residual weights are nearly full
rank (rank 125 of 135 for 99% of the energy), so a low-rank
approximation without retraining does not work (half rank: 3.5).

Two consequences are used in the band design without changing the
model:

* With the mask keeping channels 1 and 9, only the first row of the
  last rotation matters, which depends only on its first Pa-1 = 7
  angles (pairs (1,2)..(1,8)); noise of 1 rad on the other 21 angles
  leaves the MSE unchanged. The last stage applies 7 rotations, and the
  last estimator stores 7 angles (`L.LastStageNAngles`,
  `salsun2d_check_band_mask`).
* The rotations are applied to the coefficients directly as the
  sequence of Givens rotations (synthesis: transposes in reverse order)
  instead of forming the matrix and multiplying, with the cosines and
  sines of a column computed first. HLS: 0.14-0.18 M cycles per call
  with a fixed latency, against 0.8-5.3 M before (about 1.7 M instead
  of 10-33 M cycles per band); LUT 30%, DSP 20% of one SLR.

Hardware, 30-lane engine with the direct Givens rotations: built in 4 h
20 m, kernel clock 262.9 MHz; ten frames match the reference to 6.9e-7;
1.01 s/frame for the kernel call (1.12 s/frame with the host policy),
1.5x the matrix rotations and 2.65x the 15-lane engine, against 0.94
s/frame for the MATLAB reference on the CPU. About 53 M cycles per band,
of which the fully connected layers are about 36 M. The 90-lane engine
placed in SLR2 (`salsun2d_band_kernel_slr2.cfg`) routed but missed a
DDR clock of the shell by 0.004 ns.

## HLS version (whole frame)

`salsun2d_hls` fixes the configuration of `main_salsun2d.m` (stride [4 4],
overlapping factor [3 3], no DC leakage, neighbor [3 3], 3 residual blocks,
width 2) and takes all parameters in one vector `w`, so that retraining on
the GPU does not require rebuilding the FPGA kernel. Two observations keep it
simple:

- The features of an estimator are circular shifts of the same channels, so
  their mean and variance over the image equal those of the channels. The
  standardization statistics are computed once per channel.
- Each estimator reads the neighbors of a block before rotation, so rotated
  coefficients are written to a second buffer.

HDL Coder generates Vitis HLS C++ for 300 x 300 images with no conformance
errors or warnings. The generated C++, compiled with the Vitis HLS math
library (C simulation, 32 x 32 with mask), differs from the double-precision
reference by 7.7e-4, against 6.7e-4 for the single-precision MATLAB version.
The generated code is not optimized yet (everything is inlined into one
function, no pragmas); that is step 3.

## Fixed-point estimators of the band design

`evaluate_salsun2d_fixed_estimator` rounds the estimator signals with
formats fixed in advance (`salsun2d_calibrate_formats` on frames 1-10,
`salsun2d_static_quantizer`), as hardware needs, and reports the MSE on
frames 11-15 relative to the floating-point network. With one format per
signal and estimator, 14-bit signals and 12-bit weights cost 0.1-0.2%.
With `Common=true`, one format for all inputs of the fully connected
layers (features, LayerNorm and GELU outputs of every estimator) and one
for all weight matrices, so that one fixed-point layer serves every
call:

| signals | weights | MSE / float |
|---|---|---|
| 14 bits | 14 bits | 1.0011 |
| 16 bits | 16 bits | 1.0002 |
| 16 bits | 18 bits | 1.0001 |
| 18 bits | 18 bits | 1.0001 |

The band design uses 18-bit signals (11 fraction bits, one bit of
headroom), 18-bit weights (16 fraction bits) and 48-bit accumulators
(`L.FixSignal`, `L.FixWeight`, `L.FixAcc`), the widths of the DSP
multipliers and block RAMs. The fully connected layers multiply-add
`L.FcInputs` = 4 inputs per lane and cycle (120 multipliers for 30
lanes, one DSP each) with exact accumulation; the weights are packed
row by row (`salsun2d_pack_params(...,RowMajorWeights=true)`) and read
as two aligned words of four. The LayerNorm sums are exact fixed-point
sums (II = 1); the standardization, the LayerNorm scaling and the GELU
stay in single precision and are rounded to the signal format; the data
path (DCT, rotations, atom extensions) stays in single precision.

In MATLAB the band design emulates the fixed-point values in double
precision with the same rounding (`salsun2d_round_fixed`), so its tests
stay fast; code generation produces `ap_fixed` types. The reference is
`salsun2d_infer` with `salsun2d_band_fixed_model` (rounded weights and a
quantizer for the three signal classes, `EstimatorTags=true`). The
code generation turns off integer saturation
(`SaturateOnIntegerOverflow = false`): the saturating casts hid from HLS
that the four weights lie in two words (II 2-4 instead of 1).

Results (MATLAB emulation and `sw_emu`): band design vs. fixed-point
model 2.0-2.5e-5, fixed-point model vs. float 4.6e-5 (max |y| 0.2). HLS:
estimator call of the first stage at most 12.2 M cycles against 43.8 M
in single precision; LUT 44%, DSP 20%, BRAM 17%, URAM 19% of one SLR.

Hardware: in SLR0 the build failed routing (conflicts in the DDR
controller of the shell) and in SLR3 it first missed a shell clock by
7 ps; with the post-route physical optimization enabled
(`hls/salsun2d_band_kernel_slr3.cfg`, DDR[3]) it builds in 4 h 57 m at
234.0 MHz. Ten frames (300 x 300, FIR-2 statistics) match the
fixed-point model to 3e-5 and the floating-point network to 2.1e-4 with
the same MSE (3.633e-6 on frame 1 for both). The kernel call takes 0.43
s/frame (0.55 s/frame with the host policy), 2.3x faster than the
direct-Givens single-precision engine and 2.3x faster than the MATLAB
reference on the CPU (0.97 s/frame); about 20 M cycles per band.

## Band design with smaller estimators

`make xclbin ... RES=3 WIDTH=1` builds the band design for retrained
estimators with 3 residual blocks of width 1 (`salsun2d_band_config`,
`salsun2d_estimator_size`; the host picks the matching xclbin). Two
changes were needed: the intermediate arrays of the estimators hold
max(features, hidden) rows (with width 0.5 they were too small, which
only the generated code showed), and the rotations are applied rotation
by rotation over the blocks of a column (II = 1) instead of unrolling the
28 rotations of a block (II = 28), whose wiring a congestion analysis of
a failed build showed in 75-96% of the congested windows.

Hardware (U250, SLR3, `hls/salsun2d_band_kernel_slr3.cfg`), parameters
trained for 800 epochs with distillation: 248.5 MHz; ten frames match the
fixed-point model to 2.7e-5 with the MSE of the floating-point network;
0.29 s/frame for the kernel call (0.41 s/frame with the host policy),
against 0.43 s/frame with the current estimators and 0.95 s/frame for
the MATLAB reference on the CPU (an unoptimized reference; see below).
The design with 4 residual blocks of width 0.5 failed routing (conflicts
inside the kernel).

## Fair comparison with CPUs and GPUs

The CPU times above are those of `salsun2d_infer`, a block-by-block
reference that favors the FPGA. `salsun2d_infer_fast` computes the same
frame with every step vectorized over all blocks (matrix products for the
fully connected layers, Givens rotations on the coefficient rows of all
blocks at once), in single precision with the same last-stage shortcut as
the kernel. It matches the reference to 3e-7 and runs in MATLAB, on
`gpuArray` inputs, and as generated C (MATLAB Coder MEX). Seconds per
300x300 frame (median of repeated calls, data already on the device):

| Implementation | R3 W2 | R3 W1 |
|---|---|---|
| CPU, MATLAB, 1 thread (temsip02) | 1.22 | 0.64 |
| CPU, MATLAB, 36 threads (temsip02) | 0.144 | **0.113** |
| CPU, generated C (MEX), 1 thread | 0.88 | 0.50 |
| GPU A800 (temsip01) | 0.051 | **0.049** |
| GPU RTX A6000 (temsip08) | 0.138 | 0.139 |
| GPU Quadro RTX 6000 (temsip07) | 0.157 | 0.157 |
| FPGA U250, one compute unit (kernel call) | 0.43 (current estimators) | 0.29 |

The GPU times in this table (and in the energy table below) were
measured with an earlier version of `salsun2d_infer_fast`; the current
one (fixed sizes for code generation) is about twice as fast on the
GPUs, see "Corrected GPU comparison" below. With one compute unit (0.29
s/frame) the FPGA kernel was about 2.6 times slower than the
multithreaded CPU; the three-unit kernel with whole frames (0.040
s/frame, below) is 2.7 times faster than the multithreaded CPU and 1.8
(3.2 with three frames per call on the GPU too) times slower than the
A800. The generated C does not use more threads
(no `parfor`, matrix products without an optimized BLAS) and is not the
best CPU figure. The FPGA is a single 300 MHz-class compute unit using a
fraction of the device; more compute units, wider FC lanes, or
energy per frame are where it can compete.

Energy per frame (R3 W1, 60 s of frames back to back, the same frames as
above). Board power from `xrt-smi examine -r electrical` (U250) and
`nvidia-smi` (GPUs); CPU package plus DRAM power from RAPL (both sockets
of temsip02, Xeon Gold 6240 x 2). The FPGA and GPU figures leave out the
host CPU that drives them; "above idle" subtracts the power of the idle
device (U250 with the xclbin loaded):

| Device | s/frame | Idle W | Load W | J/frame | J/frame above idle |
|---|---|---|---|---|---|
| CPU, 36 threads | 0.109 | 57.0 | 247.1 | 26.9 | 20.7 |
| CPU, 1 thread | 0.555 | 57.0 | 115.2 | 63.9 | 32.3 |
| GPU A800 | 0.047 | 44.6 | 97.9 | **4.6** | 2.5 |
| GPU RTX A6000 | 0.139 | 78.9 | 90.1 | 12.5 | 1.6 |
| GPU Quadro RTX 6000 | 0.157 | 51.4 | 56.9 | 9.0 | 0.87 |
| FPGA U250, one compute unit | 0.288 | 31.4 | 32.9 | 9.5 | **0.45** |
| FPGA U250, two compute units (packed angles) | 0.178 | 36.3 | 38.9 | 6.9 | 0.46 |
| FPGA U250, two compute units, 46-row bands | 0.103 | 36.9 | 40.2 | 4.1 | 0.34 |
| FPGA U250, two compute units, whole frames | 0.062 | 37.8 | 41.2 | 2.6 | 0.21 |
| FPGA U250, three compute units, whole frames | **0.040** | 45.3 | 51.3 | **2.1** | 0.24 |

The FPGA uses a third of the energy of the multithreaded CPU per frame,
about as much as the Quadro RTX 6000 and twice as much as the A800. Its
9.5 J are almost all the idle power of the card (31 W; the kernel adds
1.5 W), so more frames per second from the same card lower the energy per
frame almost in proportion.

Two compute units (`hls/salsun2d_band_kernel_2cu.cfg`, SLR3 with DDR[3]
and SLR2 with DDR[2]) failed routing with single-precision angles in
every placement (SLR3 + SLR2, SLR3 + SLR1, SLR3 + SLR0); the angle store
(46 URAM) and its multiplexers appeared in all congested regions. With
the angles stored as 18-bit fractions of pi, four per URAM word (22
URAM; `L.FixAngle`, `salsun2d_round_angle`), the SLR3 + SLR2 build
routed at 235.4 MHz: ten frames match the fixed-point model to 2.7e-5,
0.178 s/frame for the kernel call (0.32 s/frame with the host policy),
6.9 J/frame. A one-unit build of the same kernel in SLR3 failed routing
(20977 node overlaps), so routing in one SLR remains marginal.

Further changes of the two-unit kernel: the DCT, inverse DCT, mask and
channel-sum loops at II = 1 (they had II = 4 to 11), eight FC inputs per
lane from weight rows aligned to words of 8
(`salsun2d_hls_layout(...,AlignedWeights=true)`), and the estimators
processing the blocks of a column in groups of up to 15 rows
(`L.NFcLanes`) instead of one lane per block row. The last change is
what made the builds route again (the FC lanes and their memory banks
were in the congested windows of the failed builds), and it frees the
band height from the lanes. With 46-row bands (60 rows with halo, two
bands per frame, one per compute unit) the kernel computes 120 block
rows per frame instead of 150 and built at 270.4 MHz: ten frames match
the fixed-point model to 2.4e-5, 0.103 s/frame for the kernel call
(0.24 s/frame with the host policy), 4.1 J/frame, less than the A800.
The same kernel with 16-row bands: 237.9 MHz, 0.17 s/frame.

Whole frames: a band of the whole frame height needs no halo (the
circular boundary of the frame is that of the band; Makefile BAND=75
HALO=0), 75 block rows per frame. Each compute unit takes one whole
frame, two consecutive frames at a time (`salsun2d_band_mex` with
szy x szx x 2 inputs, `salsun2d_band_u250(...,Halo=0,FramesPerCall=2)`),
both with the statistics of the two frames before them (the MSE grows by
0.3-0.7% on the wave simulations for the one frame more of delay of the
second frame). Built at 284.4 MHz: ten frames match the fixed-point
model with the same statistics to 3.2e-5, 0.124 s per call of two
frames, 0.062 s/frame (0.066 s/frame with the host for 100 frames,
`InitFast=true`), 2.6 J/frame.

The host adds little in the steady state: the host-inclusive times of
ten frames were dominated by the statistics of the first frame from the
fixed-point reference (about 1.5 s); `InitFast=true` measures them with
`salsun2d_infer_fast` (0.15 s).

Three compute units (`hls/salsun2d_band_kernel_3cu.cfg`: SLR3, SLR2 and
SLR0 with their DDR banks; SLR1 holds most of the shell), each with one
whole frame of a group of three (`FramesPerCall=3`; the MSE grows by
0.8-1.4% on the wave simulations), with the FC layers of the estimators
in one pipeline over their input groups (the inputs of the next group
read during the current one): built at 261.5 MHz, ten frames match the
fixed-point model with the same statistics to 2.7e-5, 0.121 s per call
of three frames, 0.040 s/frame (0.047 s/frame with the host for 100
frames), 2.1 J/frame. The same kernel without the FC change failed
timing (hold) with three units.

### Corrected GPU comparison

The earlier GPU figures used an older `salsun2d_infer_fast`. With the
current code (same method: 60 s of frames back to back, board power;
300 x 300, R3W1), and with the GPUs also allowed several frames per
call as the three-unit FPGA kernel is (frames side by side as one wide
frame, the same statistics rule):

| Device | Frames per call | s/frame | Load W | J/frame |
|---|---|---|---|---|
| GPU A800 | 3 | **0.0124** | 141.9 | **1.76** |
| FPGA U250, three compute units | 3 | 0.040 | 51.3 | 2.07 |
| GPU A800 | 1 | 0.0222 | 116.7 | 2.59 |
| GPU Quadro RTX 6000 | 3 | 0.0200 | 136.3 | 2.73 |
| GPU RTX A6000 | 3 | 0.0177 | 165.4 | 2.93 |
| GPU Quadro RTX 6000 | 1 | 0.0586 | 63.0 | 3.69 |
| GPU RTX A6000 | 1 | 0.0528 | 99.9 | 5.27 |
| CPU, 36 threads | 1 | 0.108 | 248.4 | 26.8 |

The A800 is 3.2 times faster than the three-unit FPGA kernel and uses
15% less energy per frame; the FPGA uses less energy than the other
GPUs and than the A800 frame by frame.

Full HD frames (1920 x 1080, R3W1, six sources). The FPGA is the
dataflow band kernel of `proto/` (31-row bands with halo 7, three
compute units at 300 MHz, one frame per unit, 60 s of calls); the A800
and CPU figures take one frame per call:

| Device | s/frame | Load W | J/frame |
|---|---|---|---|
| GPU A800 | **0.0997** | 227.6 | 22.7 |
| FPGA U250, three compute units | 0.131 | 61.9 | 8.1 |
| FPGA U250, angles on chip (10 bits) | 0.128 | 62.7 | **8.05** |
| FPGA U250, angles on chip (offsets of 8 bits from centers, 299 MHz) | 0.131 | 62.0 | 8.1 |
| CPU, 36 threads | 2.37 | | |

In Full HD the A800 is 1.3 times faster than the FPGA, and the FPGA uses
a third of its energy per frame (about 50 W of the 61.9 W is the idle
power of the card with the xclbin loaded). With the angles on chip (no
DDR traffic for them) the time and energy hardly change; the angles
cost URAM instead (see `proto/README.md`). The earlier band kernel of
`hls/` did not fit one SLR for Full HD (HLS: 330 URAM, 1322 BRAM per
unit) and would have taken about 1.4 s/frame with three units.

## Smaller estimators by retraining (study)

`run_estimator_sweep` retrains SA-LSUN with fewer residual blocks R
and/or a narrower hidden layer (Width W, hidden = W x features), with
optional distillation from a trained network (`TeacherFile`), on three
GPU machines; `evaluate_heldout_sweep` evaluates every network on data
not used in training: later frames of the same simulation (551-700) and
two independent simulations with other sources (A: two sources; B: one
off-center source). The training-frame MSE is misleading (held-out MSE
4-15x the training MSE, the gap growing with the epochs), so the
comparison uses the held-out data. MSE relative to the current
estimators (R3 W2) trained for the same number of epochs (held-out
frames / A / B):

| epochs | estimators (with distillation) | multiply-adds | MSE ratio |
|---|---|---|---|
| 100 | R3 W1 (7 seeds) | 0.51 | 1.03 / 1.04 / 1.04 |
| 100 | R3 W0.5 | 0.27 | 1.16 / 1.13 / 1.17 |
| 200 | R6 W0.5 | 0.52 | 1.02 / 1.03 / 1.03 |
| 200 | R3 W1 | 0.51 | 1.09 / 1.08 / 1.09 |
| 200 | R3 W0.5 | 0.27 | 1.19 / 1.14 / 1.18 |
| 400 | R6 W0.5 | 0.52 | 1.04 / 0.99 / 1.01 |
| 400 | R3 W1.5 | 0.76 | 1.06 / 1.02 / 1.03 |
| 400 | R3 W1 | 0.51 | 1.10 / 1.04 / 1.07 |
| 400 | R3 W0.5 | 0.27 | 1.17 / 1.11 / 1.13 |
| 400 | R4 W0.5 (2 seeds) | 0.36 | 1.11 / 1.05 / 1.09 |
| 400 | R8 W0.25 (2 seeds) | 0.35 | 1.09 / 1.05 / 1.07 |
| 800 | R3 W1 (3 seeds) | 0.51 | 1.07 / 1.01 / 1.02 |
| 800 | R6 W0.5 | 0.52 | 1.00 / 1.00 / 1.00 |
| 800 | R4 W0.5 | 0.36 | 1.07 / 1.02 / 1.04 |

At 800 epochs the current estimators vary by seed as much as these
differences (held-out 6.19-7.01e-6, A 17.1-20.7e-6 over 3 seeds). R3 W1
trained for 1600 epochs (6.41 / 17.0 / 7.12e-6) is better than the
current estimators trained for 800 (6.56 / 18.3 / 7.67e-6).

Findings: halving the multiply-adds keeps the accuracy within a few
percent (R6 W0.5) to 10% (R3 W1); a quarter costs 11-19%. Distillation
(DistillWeight 20) removes the failed trainings of small networks (seed
spread about 1%); a weight of 100 does not help, nor does a better
teacher. One residual block is not enough, a 1 x 1 neighborhood (5x) and
a bottleneck projection of the features (2.7x on training frames) are
much worse. Longer training improves every configuration: the current
estimators reach held-out MSE 10.6e-6 (100 epochs, median), 8.4e-6
(200), 7.3e-6 (400) and 6.5e-6 (800), with no change of the hardware.
For the FPGA, R3 W1 keeps the LayerNorm work and halves the fully
connected layers and the GELU; R6 W0.5 is slightly more accurate but
doubles the LayerNorm and residual additions.

## Parametric replacements of the estimators (study)

Can a parametric angle estimator replace the learned one (and remove the
fully connected layers)? Frames 11-15, MSE relative to the trained
network:

| estimator | MSE / learned |
|---|---|
| linear map of the estimator features to the angles (least squares on frames 1-10) | 28 |
| local KLT of the rotated channels, 3 x 3 blocks (`salsun2d_infer_klt`) | 49 |
| local KLT, 3 x 3 without the block itself | 95 |
| local KLT, 5 x 5 | 66 |
| local KLT of the block alone | 4.1 |
| constant angles (no adaptation) | 162 |

Here the local KLT of a block is the rotation whose rows are the
eigenvectors, in decreasing order of the eigenvalues, of the second-moment
matrix of the rotated channels over the neighboring blocks (one sample per
block, the coefficient vector of the channels being rotated). It is
computed anew at each rotation (the W and U halves of the initial rotation
and each intermediate stage). It is not a local block PCA:

* The mean is not subtracted, so the matrix is the second-moment
  (correlation) matrix, not the covariance matrix.
* It does not rotate the whole block: the DC channel is kept, and the two
  halves (and, in the intermediate stages, the antisymmetric half only) are
  rotated separately, within the structure of SA-LSUN.
* It is greedy stage by stage, and the later atom extensions undo the
  decorrelation, so the transform as a whole is not a KLT of the blocks.

The local KLT orders the energy greedily stage by stage; it cannot
anticipate that only channels 1 and 9 survive the mask after the last
atom extension, which the learned estimators exploit end to end. Even
with the block itself as the only sample the greedy KLT is 4x worse
(with one sample the matrix has rank one, so only the first row of each
rotation is determined by the data).

This is a comparison with naive implementations. The statistics of the
local KLT are 9 samples per block with uniform weights and a small ridge,
without centering, shrinkage of the estimate, or accumulation over frames,
and the criterion ignores the mask. Within these implementations, a
training-free parametric estimator is not viable, and the estimators
were made cheaper by training smaller ones end to end. Whether refined
training-free estimators could do better was not studied.

## Comparison with block DCT and an LPPUFB with shared angles

The aim of SA-LSUN is dimensionality reduction, not coding: the synthesis
uses the angles that the estimators compute from the input (161 per
block), which are part of the transform and not counted as kept
dimensions. The comparison is therefore one of energy compaction into the
kept dimensions, not of quality at equal rate.

`evaluate_salsun2d_baselines` compares the estimators of the U250 kernel
(`results/c_tanh_asin_r3w033_tR4_1600ep_seed0.mat`) with conventional
transforms that keep the same 2 of the 16 coefficients of each block, on
held-out data (15 frames each of frames 551-700 and of the independent
simulations A and B of `evaluate_heldout_sweep`). The shared-angle
baseline is the SA-LSUN network with one set of angles shared by every
block. This is a 2-D nonseparable linear-phase paraunitary filter bank
(LPPUFB, type-I NSOLT; every analysis atom of the two trained models is
exactly symmetric or antisymmetric), not an LSUN, whose angles can change
with the position. The three differ in how the angles are chosen: shared
by every block (this LPPUFB), learned per position and fixed regardless
of the input (LSUN), or estimated from the local state of the input
(SA-LSUN). The LPPUFB with learned angles is trained by `train_salsun2d_lsun` on the same frames, loss and optimizer as
the estimators (400 epochs; 200 epochs give the same MSE within 0.1%). MSE
x 1e-6 (frames 551-700 / A / B):

| method | MSE | error above the fixed-point SA-LSUN (MSE ratio in dB) |
|---|---|---|
| block DCT, 2 fixed coefficients (= LPPUFB with zero angles) | 417 / 748 / 472 | +20.0 / +18.6 / +19.6 dB |
| block DCT, 2 largest per block (kept coefficients vary by block; reference) | 219 / 458 / 245 | +17.2 / +16.5 / +16.7 dB |
| LPPUFB, circular mean of the learned angles | 565 / 979 / 628 | +21.3 / +19.8 / +20.8 dB |
| LPPUFB, learned shared angles | 270 / 523 / 317 | +18.1 / +17.0 / +17.8 dB |
| SA-LSUN, floating point | 4.16 / 10.3 / 5.18 | -0.03 / -0.02 / -0.03 dB |
| SA-LSUN, fixed-point model of the FPGA kernel | 4.19 / 10.3 / 5.21 | 0 |

The mask keeps the DC and channel 9, which are the two DCT coefficients
with the largest mean energy, so the LPPUFB with zero angles is the block DCT.
Learning shared angles gains 1.6-1.9 dB over the DCT; the adaptive angles
of SA-LSUN gain another 17-18 dB. Averaging the adaptive angles does not
give useful fixed angles (worse than zero angles).

Natural images (`Data='natural'`): 16 test images of MATLAB (cameraman,
peppers, kobi, lighthouse, ...) in gray scale minus 0.5, the larger ones
resized to 512 on the shorter side and cropped to 512 x 512; the
estimators and the LPPUFB are those trained on the wave data. The two DCT
coefficients with the largest energy are again the DC and channel 9.

| method | mean MSE x 1e-4 | mean PSNR | error above the fixed-point SA-LSUN (mean and range over images) |
|---|---|---|---|
| block DCT, 2 fixed coefficients | 21.4 | 28.3 dB | +15.1 dB (+7.6 to +18.8) |
| block DCT, 2 largest per block (reference) | 11.6 | 31.0 dB | +12.4 dB (+4.7 to +16.1) |
| LPPUFB, circular mean of the learned angles | 30.8 | 26.6 dB | +16.8 dB (+10.0 to +20.9) |
| LPPUFB, learned shared angles | 12.4 | 30.9 dB | +12.5 dB (+7.3 to +15.4) |
| SA-LSUN, floating point | 0.587 | 43.5 dB | -0.12 dB (-0.5 to 0) |
| SA-LSUN, fixed-point model of the FPGA kernel | 0.605 | 43.4 dB | 0 |

Trained on wave data only, the estimators still reduce the error on all 16
images, by 12-15 dB on average. The fixed-point estimators lose more than
on the wave data (0.12 dB on average, up to 0.5 dB), probably because their
formats were calibrated on the wave data. The fixed-point model does not
model the range of the coefficient path (+-4); images in [0, 1] would need
a kernel built with `COEF_I=4`, or the offset used here.

Estimators trained on natural images: `train_salsun2d_natural` trains the
estimators of the U250 configuration (3 residual blocks, width 1/3, tanh,
asin(tanh)) without distillation for 800 epochs on the 200 training images
of BSDS500 (gray, center 300 x 300, minus 0.5; about 11 h on a Quadro RTX
6000), and `train_salsun2d_lsun(TrainingData=...)` the LPPUFB with shared angles on
the same images (400 epochs). Evaluated with `TrainingData` set to the
same images, and with `NaturalFolder` set to the 200 test images of
BSDS500, which were not used for training. Mean MSE of the fixed-point
SA-LSUN, with the error of the LPPUFB with learned shared angles trained on
the same data in parentheses (MSE ratio in dB):

| evaluation data | trained on wave data | trained on BSDS500 |
|---|---|---|
| 16 MATLAB images (x 1e-4) | 0.605 (+12.5 dB) | 0.123 (+20.2 dB) |
| 200 BSDS500 test images (x 1e-4) | 1.14 (+13.7 dB) | 0.228 (+20.8 dB) |
| wave, frames 551-700 (x 1e-6) | 4.19 (+18.1 dB) | 4.09 (+18.2 dB) |
| wave, simulation A (x 1e-6) | 10.3 (+17.0 dB) | 4.73 (+20.4 dB) |
| wave, simulation B (x 1e-6) | 5.21 (+17.8 dB) | 3.94 (+19.1 dB) |

On natural images the error drops to about 1/5 (7-8 dB in PSNR); on the
200 BSDS500 test images the mean PSNR is 47.6 dB, 22.3 dB above the block
DCT with 2 fixed coefficients on average and at least 17 dB on every
image. The error on the wave data does not grow either (less than half
on simulation A); whether this comes from the training images or from
training without distillation was not separated. The block DCT and the
LPPUFB with shared angles barely change. The fixed-point estimators lose 0.3 dB on
natural images and 0.1-0.2 dB on the wave data.

On the card (hw_d3, Full HD, 3 CUs) these weights replace the deployed
ones without a rebuild. On 6 large natural images of MATLAB (parkavenue,
foggysf1, hallway, foggyroad, foggysf2, baby; resized to cover Full HD,
center crop, minus 0.5) the mean MSE drops from 1.97e-5 to 3.33e-6
(+7.7 dB, better on every image), the card matches the fixed-point model
(1.0016 on average, at most 1.0115) and the speed is unchanged (0.0315
s/frame). On the 3 wave frames used for the speed measurements the MSE
grows from 3.669e-6 to 4.354e-6 (0.74 dB), unlike the 300 x 300 held-out
data above: on wave data the better weights depend on the data.

### With boundary termination, and with an LSUN

The results above are for circular boundaries, the default of the U250
kernel.
Here the LPPUFB, the LSUN and the SA-LSUN are trained again with
`BoundaryOperation='Termination'`, under the same conditions: the same
training images, and the parameters of the epoch with the smallest loss
on held-out training images (`ValidationFrames`; wave frames 136-150 of
the training simulation, i.e. 135:149 of the 149 training frames, and
every tenth of the 200 BSDS500 training images). The LSUN
(`train_salsun2d_lsun(Angles='position')`, about 906,000 angles) starts
from the angles of the trained LPPUFB (`InitialAnglesFile`). The SA-LSUN
for wave data is trained by distillation in three steps (800, 800 and
1600 epochs), the one for natural images directly (800 epochs).

"Range" is the range of values that the fixed-point estimators represent
for their inputs / weights: +-1 / +-2 by default (also in the U250 kernel),
+-4 / +-4 with `InputScaleBits=4,WeightFractionBits=15`, both in 18 bits.

Trained on wave data, wave data, MSE x 1e-6 (frames 551-700 / A / B):

| method | MSE | error above the fixed-point SA-LSUN (MSE ratio in dB) |
|---|---|---|
| block DCT, 2 fixed coefficients | 417 / 748 / 472 | +19.0 / +17.9 / +18.8 dB |
| LPPUFB, learned shared angles | 270 / 525 / 318 | +17.1 / +16.4 / +17.1 dB |
| LSUN, learned angles per position | 298 / 610 / 352 | +17.5 / +17.0 / +17.5 dB |
| SA-LSUN, floating point | 5.26 / 12.0 / 6.20 | -0.02 / -0.02 / -0.02 dB |
| SA-LSUN, fixed point (either range) | 5.29 / 12.1 / 6.23 | 0 |

200 test images of BSDS500 (center 300 x 300, the size the LSUN is
trained for), mean PSNR:

| method | trained on BSDS500 | trained on wave data |
|---|---|---|
| block DCT, 2 fixed coefficients | 24.74 dB | 24.74 dB |
| LPPUFB, learned shared angles | 26.42 dB | 26.41 dB |
| LSUN, learned angles per position | 26.42 dB (*) | 25.74 dB |
| SA-LSUN, floating point | 46.88 dB | 40.07 dB |
| SA-LSUN, fixed point, range +-1 / +-2 (default) | 46.09 dB | 39.94 dB |
| SA-LSUN, fixed point, range +-4 / +-4 | 46.83 dB | 40.06 dB |

(*) No epoch improved the validation loss, so the LSUN keeps its initial
angles, those of the LPPUFB.

- The LSUN overfits: its training loss keeps falling, but on the held-out
  wave data it is 0.4-0.7 dB worse than the LPPUFB. The validation frames
  continue the training simulation, which may be why they do not reveal
  this in full.
- The SA-LSUN trained on BSDS500 gives 4.38 / 5.67 / 4.74 on the wave data
  (range +-1 / +-2; 4.24 / 5.43 / 4.62 with +-4 / +-4), less than the one
  trained on wave data.
- Against circular boundaries, the fixed-point SA-LSUN loses 0.7-1.0 dB on
  the wave data (trained on wave data) and 0.9 dB on BSDS500 (trained on
  BSDS500, range +-1 / +-2). The training set is smaller as well (134
  instead of 149 frames, 180 instead of 200 images), so this is not the
  effect of the boundary alone.
- With the default range the estimators trained on BSDS500 lose
  0.78 dB to fixed point on the BSDS500 images (up to 5.1 dB): estimator
  inputs of natural images reach 2.2, and three weights exceed 2. With
  +-4 / +-4 the loss is 0.05 dB (up to 0.12 dB).

The fixed-point values of these tables are computed by the model, not
measured. The U250 kernel with boundary termination and the range +-4 / +-4
(`proto/build_fhd3_t.sh`, 300 MHz) was run on the card with the SA-LSUNs
of this section on Full HD frames: 0.0284 s per frame (35.2 fps), with an
MSE within 0.2 % of the fixed-point model on average (`proto/README.md`).
Processing the bands as the lines arrive (`proto/host_stream.cpp`, the same
kernel, simulated arrival at 30 frames/s) shortens the time from the first
line of a frame to its last output from 120.9 to 49.6 ms.
A second kernel (`proto/flow_top.cpp`), which goes through the frame from
top to bottom instead of band by band, takes 13.5 ms per frame (74 fps) on
another U250 card, with a quarter of the URAM and two thirds of the block RAM.

## Fixed-point word lengths (simulated)

`evaluate_salsun2d_wordlength` runs the double-precision reference with
simulated rounding (`salsun2d_fixed_quantizer`, one power-of-two scaling
per tensor, or per channel for the block coefficients) on the trained
network (5 frames of 300 x 300). MSE relative to the double reference:

| bits | parameters only | signals only | both | both, coefficients per channel |
|---|---|---|---|---|
| 8  | 1.14 | 144 | 147 | – |
| 10 | 1.005 | 12.8 | 12.8 | 1.47 |
| 12 | 1.001 | 1.67 | 1.67 | 1.033 |
| 14 | 1.000 | 1.035 | 1.035 | 1.002 |
| 16 | 1.000 | 1.001 | 1.001 | 1.000 |

Sensitivity at 12 bits, one signal class at a time: block coefficients
1.66 (one scaling per tensor; the channels differ by orders of
magnitude), angles 1.006, everything else (rotation matrices,
standardized features, LayerNorm, hidden layer, parameters) <= 1.001.
So the estimators, which hold about 98% of the arithmetic, can use
12-bit signals and 10 to 12-bit weights, while the data path needs
14 to 16 bits with per-channel scaling.

## Numerical note

With the coefficient mask, rounding errors in the estimated angles do not
cancel between analysis and synthesis, and they grow by about 5x per stage.
With randomly perturbed parameters, the single-precision `dlnetwork` and the
single-precision reference both differ from the double-precision result by up
to about 7e-3 rad in the last estimator. Results in single precision (and
later in fixed point) are therefore judged by their error from the
double-precision reference (`salsun2d_cast_params(params,'double')`), not by
exact agreement with the GPU.

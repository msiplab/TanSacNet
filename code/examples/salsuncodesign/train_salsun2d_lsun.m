function results = train_salsun2d_lsun(options)
%TRAIN_SALSUN2D_LSUN Train the LPPUFB baseline with angles shared by every block
%
%   results = train_salsun2d_lsun() trains the network of SA-LSUN with
%   salsun2d_invariant_estimator (one set of learnable angles for all
%   blocks), which is a 2-D nonseparable linear-phase paraunitary filter
%   bank (LPPUFB, type-I NSOLT) and not an LSUN (an LSUN can change its
%   angles with the position). It is trained with train_salsun2d_variants on the same data, loss and
%   optimizer as the SA-LSUN estimators (frames 2-150, 300 x 300, 2 of the
%   16 coefficients kept, mini-batch 8). The angles start at zero, which is
%   the block DCT for the mask of 2 coefficients. The parameters are saved
%   to OutputDir/none.mat and evaluated by evaluate_salsun2d_baselines
%   (LsunFile).
%
%   Options: MaxEpochs (400), OutputDir (results/lsun_invariant_<epochs>ep),
%   Seed (0), TrainingData (default [], the wave data; e.g.
%   salsun2d_natural_data for natural images). Requires a GPU for
%   practical training times (about 23 s per epoch on a Quadro RTX 6000;
%   200 and 400 epochs give the same MSE within 0.1%).
%
% Requirements: MATLAB R2026b, Deep Learning Toolbox
%
% Copyright (c) 2026, Shogo MURAMATSU
%
% All rights reserved.
%
% Contact address: Shogo MURAMATSU,
%    Faculty of Engineering, Niigata University,
%    8050 2-no-cho Ikarashi, Nishi-ku,
%    Niigata, 950-2181, JAPAN
%
% http://msiplab.eng.niigata-u.ac.jp/
%
arguments
    options.MaxEpochs (1,1) double {mustBeInteger,mustBePositive} = 400
    options.OutputDir = ''
    options.Seed (1,1) double = 0
    options.TrainingData {mustBeNumeric} = []
end
here = fileparts(mfilename('fullpath'));
addpath(here,fullfile(here,'..','..'),fullfile(here,'..','salsun'));
outputDir = options.OutputDir;
if isempty(outputDir)
    outputDir = fullfile(here,'results',sprintf('lsun_invariant_%dep',options.MaxEpochs));
end
results = train_salsun2d_variants(Variants={'none'},MaxEpochs=options.MaxEpochs, ...
    MiniBatchSize=8,NumCoefs=2,Crop=[300 300],NumFrames=149,OutputDir=outputDir, ...
    Seed=options.Seed,StatsModes={'image'},TrainingData=options.TrainingData, ...
    EstimatorFunction=@salsun2d_invariant_estimator, ...
    EstimatorExtractor=@salsun2d_extract_invariant);
end

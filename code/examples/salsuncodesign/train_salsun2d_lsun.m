function results = train_salsun2d_lsun(options)
%TRAIN_SALSUN2D_LSUN Train the LPPUFB (shared angles) or LSUN (angles per position) baseline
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
%   results = train_salsun2d_lsun(Angles='position') trains the LSUN
%   instead: the estimators are fcn_createconstestimatorlgraph, so every
%   block has its own learned angles, fixed regardless of the input. The
%   angles then belong to the block positions of the 300 x 300 training
%   frames (75 x 75 blocks) and apply to frames of that size only. Its
%   parameters (estimators of Type 'constant') are saved to
%   OutputDir/none.mat and evaluated by evaluate_salsun2d_baselines
%   (LsunPositionFile).
%
%   Options: Angles ('shared' or 'position'), MaxEpochs (400), OutputDir
%   (results/lsun_invariant_<epochs>ep, or results/lsun_position_<epochs>ep;
%   with the boundary operation 'Termination' ending in _termination),
%   BoundaryOperation ('Circular', default, or 'Termination'),
%   ValidationFrames (default []: indices of the training frames held out
%   to keep the parameters of the best epoch) and InitialAnglesFile
%   (default '': start from zero angles; for 'position' a none.mat of
%   'shared', to start every block from its angles), see
%   train_salsun2d_variants,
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
    options.Angles {mustBeMember(options.Angles,{'shared','position'})} = 'shared'
    options.MaxEpochs (1,1) double {mustBeInteger,mustBePositive} = 400
    options.OutputDir = ''
    options.Seed (1,1) double = 0
    options.TrainingData {mustBeNumeric} = []
    options.BoundaryOperation {mustBeMember(options.BoundaryOperation,{'Circular','Termination'})} = 'Circular'
    options.ValidationFrames (1,:) double {mustBeInteger,mustBePositive} = []
    options.InitialAnglesFile {mustBeTextScalar} = ''
end
here = fileparts(mfilename('fullpath'));
addpath(here,fullfile(here,'..','..'),fullfile(here,'..','salsun'));
outputDir = options.OutputDir;
if isempty(outputDir)
    if strcmp(options.Angles,'shared')
        outputDir = fullfile(here,'results',sprintf('lsun_invariant_%dep',options.MaxEpochs));
    else
        outputDir = fullfile(here,'results',sprintf('lsun_position_%dep',options.MaxEpochs));
    end
    if strcmp(options.BoundaryOperation,'Termination')
        outputDir = [outputDir '_termination'];
    end
end
if strcmp(options.Angles,'shared')
    estimator = {'EstimatorFunction',@salsun2d_invariant_estimator, ...
        'EstimatorExtractor',@salsun2d_extract_invariant};
else
    estimator = {'EstimatorFunction',@tansacnet.salsun.fcn_createconstestimatorlgraph};
end
results = train_salsun2d_variants(estimator{:},Variants={'none'},MaxEpochs=options.MaxEpochs, ...
    MiniBatchSize=8,NumCoefs=2,Crop=[300 300],NumFrames=149,OutputDir=outputDir, ...
    Seed=options.Seed,StatsModes={'image'},TrainingData=options.TrainingData, ...
    BoundaryOperation=options.BoundaryOperation,ValidationFrames=options.ValidationFrames, ...
    InitialAnglesFile=options.InitialAnglesFile);
end

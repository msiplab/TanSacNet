function results = train_salsun2d_natural(folder,options)
%TRAIN_SALSUN2D_NATURAL Train the estimators of the U250 kernel on natural images
%
%   results = train_salsun2d_natural(folder) trains SA-LSUN with the
%   estimator configuration of the U250 kernel (3 residual blocks, width
%   1/3, tanh, output asin(tanh), layer normalization of the state, 2 of
%   16 coefficients kept) on the natural images of folder
%   (salsun2d_natural_data, central 300 x 300 in gray scale minus 0.5),
%   e.g. the training images of BSDS500, without distillation. The
%   parameters are saved to OutputDir/none.mat and evaluated by
%   evaluate_salsun2d_baselines (ParamsFile).
%
%   Options: MaxEpochs (800), OutputDir (results/natural_r3w033_<epochs>ep;
%   with the boundary operation 'Termination' ending in _termination),
%   Seed (0), BoundaryOperation ('Circular', default, or 'Termination') and
%   ValidationFrames (default []: indices of the training images held out
%   to keep the parameters of the best epoch, see train_salsun2d_variants).
%
% Requirements: MATLAB R2026b, Deep Learning Toolbox, Image Processing Toolbox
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
    folder {mustBeTextScalar}
    options.MaxEpochs (1,1) double {mustBeInteger,mustBePositive} = 800
    options.OutputDir = ''
    options.Seed (1,1) double = 0
    options.BoundaryOperation {mustBeMember(options.BoundaryOperation,{'Circular','Termination'})} = 'Circular'
    options.ValidationFrames (1,:) double {mustBeInteger,mustBePositive} = []
end
here = fileparts(mfilename('fullpath'));
addpath(here,fullfile(here,'..','..'),fullfile(here,'..','salsun'));
outputDir = options.OutputDir;
if isempty(outputDir)
    outputDir = fullfile(here,'results',sprintf('natural_r3w033_%dep',options.MaxEpochs));
    if strcmp(options.BoundaryOperation,'Termination')
        outputDir = [outputDir '_termination'];
    end
end
u = salsun2d_natural_data(folder);
fprintf('%d training images from %s\n',size(u,3),folder);
results = train_salsun2d_variants(Variants={'none'},MaxEpochs=options.MaxEpochs, ...
    MiniBatchSize=8,NumCoefs=2,Crop=[300 300],OutputDir=outputDir,Seed=options.Seed, ...
    StatsModes={'image'},TrainingData=u,NumResidualBlocks=3,Width=1/3, ...
    NeighborBlocks=[3 3],StandardizationScope='layer',StandardizationEpsilon=1e-8, ...
    ResidualLayerNorm=false,Activation='tanh',OutputMapping='asintanh', ...
    BoundaryOperation=options.BoundaryOperation,ValidationFrames=options.ValidationFrames);
end

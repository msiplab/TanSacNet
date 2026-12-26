function T = evaluate_salsun2d_baselines(options)
%EVALUATE_SALSUN2D_BASELINES Dimensionality reduction of SA-LSUN against block DCT and an LPPUFB with shared angles
%
%   T = evaluate_salsun2d_baselines() compares the reconstruction MSE of
%   the trained SA-LSUN (ParamsFile, default the estimators of the U250
%   kernel) with conventional transforms, all keeping 2 of the 16
%   coefficients of each 4 x 4 block. The aim of SA-LSUN is dimensionality
%   reduction, not coding: the angles that the estimators compute from the
%   input (161 per block) are part of the transform and are not counted as
%   kept dimensions. Methods:
%
%   - block DCT, 2 fixed coefficients: the two with the largest mean energy
%     on the training images (for the wave data, they are the DC and the
%     coefficient of channel 9, the ones the SA-LSUN mask keeps; the same
%     holds for the natural images below)
%   - block DCT, the 2 largest coefficients of each block (a reference:
%     the kept coefficients change from block to block)
%   - LPPUFB with zero angles (the SA-LSUN network with the same angles in
%     every block is a 2-D nonseparable linear-phase paraunitary filter
%     bank, type-I NSOLT, not an LSUN; with zero angles it equals the
%     fixed-coefficient DCT for this mask)
%   - LPPUFB with the circular mean over the blocks of the angles of the
%     learned estimators on every tenth training image
%   - LPPUFB with learned angles shared by every block (LsunFile, from
%     train_salsun2d_lsun; skipped if empty or missing)
%   - LSUN: angles learned for each block position, fixed regardless of
%     the input (LsunPositionFile, from train_salsun2d_lsun with Angles
%     'position'; skipped if empty or missing, or if the frames of the
%     data do not have the block grid it was trained for, e.g. 300 x 300)
%   - SA-LSUN, floating point, and its fixed-point model of the FPGA
%     kernel (salsun2d_band_fixed_model with AngleBits, InputScaleBits and
%     WeightFractionBits; the defaults 10, 6 and 16 are those of the U250
%     kernel, InputScaleBits=4 and WeightFractionBits=15 widen the ranges
%     of the estimator inputs and weights to +-4 for natural images)
%   The learned LPPUFB and LSUN are left out if their boundary operation
%   ('Circular' or 'Termination') is not that of the SA-LSUN.
%
%   Data 'wave' (default): held-out wave data, frames 551-700 of the
%   training simulation and the independent simulations A and B of
%   evaluate_heldout_sweep (every Step-th frame of each), one column of T
%   per set. Data 'natural': the test images of MATLAB in NaturalImages
%   (Image Processing Toolbox), in gray scale, minus Offset (0.5, so that
%   the coefficients stay within the range of the kernel); images whose
%   shorter side is at least 512 are resized to 512 on that side and
%   cropped to the central 512 x 512, the others cropped to multiples of 4.
%   With NaturalFolder (e.g. the test images of BSDS500), all the images of
%   that folder are used instead of NaturalImages, with the same
%   preparation. NaturalCrop (e.g. [300 300], default [] for none) then
%   crops every image to its center of that size, so that the LSUN with
%   angles per position applies; smaller images are left out. One column
%   of T per image; the summary gives the mean
%   MSE, the mean PSNR (peak 1) and the mean of the per-image differences
%   in dB.
%
%   TrainingData (default [], the wave training frames 2-150) gives the
%   images from which the fixed DCT coefficients and the mean learned
%   angles are computed; pass the training images of the networks, e.g.
%   salsun2d_natural_data of the BSDS500 training folder for networks
%   trained on natural images (train_salsun2d_natural).
%
%   T has one row per method with the MSE of each data set and the ratio
%   to the fixed-point SA-LSUN; it is also saved to OutputFile if given.
%
%   Results (estimators of the U250 kernel, LPPUFB trained for 400 epochs):
%   wave data (Step 10, 15 frames per set), MSE x 1e-6 for frames
%   551-700 / A / B: DCT fixed 417 / 748 / 472; DCT best per block 219 /
%   458 / 245; LPPUFB zero angles 417 / 748 / 472; LPPUFB mean angles 565 / 979
%   / 628; LPPUFB learned shared angles 270 / 523 / 317; SA-LSUN float 4.16 /
%   10.3 / 5.18; SA-LSUN fixed-point 4.19 / 10.3 / 5.21. Natural images
%   (the 16 default images), mean PSNR: DCT fixed 28.3 dB, DCT best per
%   block 31.0 dB, LPPUFB mean angles 26.6 dB, LPPUFB learned shared angles
%   30.9 dB, SA-LSUN float 43.5 dB, fixed-point 43.4 dB.
%
%   Results with 'Termination' (all methods trained again with validation
%   frames, see README.md): trained on wave data, wave data as above: LPPUFB
%   learned shared angles 270 / 525 / 318; LSUN 298 / 610 / 352; SA-LSUN
%   float 5.26 / 12.0 / 6.20; fixed-point 5.29 / 12.1 / 6.23. Trained on
%   BSDS500, its 200 test images (NaturalCrop [300 300]), mean PSNR: DCT
%   fixed 24.74 dB, LPPUFB learned shared angles 26.42 dB, LSUN 26.42 dB (no
%   epoch improved on its initial angles, those of the LPPUFB), SA-LSUN
%   float 46.88 dB, fixed-point 46.09 dB, or 46.83 dB with InputScaleBits=4
%   and WeightFractionBits=15.
%
% Requirements: MATLAB R2026b, Image Processing Toolbox (Data 'natural')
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
    options.ParamsFile = fullfile(fileparts(mfilename('fullpath')),'results', ...
        'c_tanh_asin_r3w033_tR4_1600ep_seed0.mat')
    options.LsunFile = fullfile(fileparts(mfilename('fullpath')),'results', ...
        'lsun_invariant_400ep','none.mat')
    options.LsunPositionFile = fullfile(fileparts(mfilename('fullpath')),'results', ...
        'lsun_position_400ep','none.mat')
    options.Data {mustBeMember(options.Data,{'wave','natural'})} = 'wave'
    options.Step (1,1) double {mustBeInteger,mustBePositive} = 10
    options.NaturalImages cell = {'cameraman.tif','peppers.png','rice.png','office_1.jpg', ...
        'kobi.png','lighthouse.png','yellowlily.jpg','flamingos.jpg','parkavenue.jpg', ...
        'sherlock.jpg','fabric.png','liftingbody.png','westconcordaerial.png', ...
        'street1.jpg','wagon.jpg','pears.png'}
    options.NaturalFolder {mustBeTextScalar} = ''
    options.NaturalCrop double = []
    options.Offset (1,1) double = 0.5
    options.TrainingData {mustBeNumeric} = []
    options.AngleBits (1,1) double {mustBeInteger,mustBePositive} = 10
    options.InputScaleBits (1,1) double {mustBeInteger} = 6
    options.WeightFractionBits (1,1) double {mustBeInteger} = 16
    options.OutputFile = ''
end
here = fileparts(mfilename('fullpath'));
addpath(here,fullfile(here,'..','..'),fullfile(here,'..','salsun'));
R = load(options.ParamsFile,'params');
P = R.params;
dec = [4 4];
Cvh = double(P.Cvh);
nKeep = nnz(P.Mask);

%% Data: one cell per set (frames along the third dimension)
if isempty(options.TrainingData)
    uTr = single(salsun2d_wave_data());
    uTr = uTr(:,:,2:150);
else
    uTr = single(options.TrainingData);
end
if strcmp(options.Data,'wave')
    step = options.Step;
    uHo = single(salsun2d_wave_data(Frames=[551 700]));
    uA = single(salsun2d_wave_data(Epicenters=[0.9 2.0; 2.1 1.1],Amplitudes=[10; 7]));
    uB = single(salsun2d_wave_data(Epicenters=[1.0 1.8]));
    sets = {uHo(:,:,1:step:end), uA(:,:,2:step:end), uB(:,:,2:step:end)};
    setNames = ["HeldOut","SimA","SimB"];
else
    images = options.NaturalImages;
    if ~isempty(options.NaturalFolder)
        files = [dir(fullfile(options.NaturalFolder,'*.jpg')); ...
            dir(fullfile(options.NaturalFolder,'*.png')); dir(fullfile(options.NaturalFolder,'*.tif'))];
        images = sort(fullfile({files.folder},{files.name}));
    end
    sets = cellfun(@(f) naturalImage(f,options.Offset),images,'UniformOutput',false);
    if ~isempty(options.NaturalCrop)
        n = options.NaturalCrop;
        fits = cellfun(@(u) all(size(u,[1 2]) >= n),sets);
        if any(~fits)
            fprintf('Left out (smaller than %d x %d): %s\n',n(1),n(2),strjoin(string(images(~fits)),', '));
        end
        images = images(fits);
        sets = cellfun(@(u) centerCrop(u,n),sets(fits),'UniformOutput',false);
    end
    [~,base] = cellfun(@fileparts,images,'UniformOutput',false);
    setNames = string(matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(base)));
end
fprintf('%s data: %d sets, %d of %d coefficients kept\n',options.Data,numel(sets),nKeep,prod(dec));

%% Block DCT with fixed coefficients (largest mean energy on the training images)
E = zeros(prod(dec),1);
for t = 1:size(uTr,3)
    Y = blockDct(double(uTr(:,:,t)),Cvh,dec);
    E = E + sum(reshape(Y,prod(dec),[]).^2,2);
end
[~,order] = sort(E,'descend');
zone = zeros(prod(dec),1);
zone(order(1:nKeep)) = 1;
fprintf('DCT keeps rows %s of Cvh; the SA-LSUN mask keeps channels %s\n', ...
    mat2str(find(zone)'),mat2str(find(P.Mask(:))'));

%% LPPUFB (angles shared by every block): zero, and the circular mean of the learned angles
acc = {};
for t = 1:10:size(uTr,3)
    [~,~,theta] = salsun2d_infer(uTr(:,:,t),P);
    if isempty(acc)
        acc = cellfun(@(a) zeros(size(a,1),1),theta,'UniformOutput',false);
    end
    for k = 1:numel(theta)
        th = double(theta{k});
        if k > 1 && isfield(P.Stages,'Termination') && ~isempty(P.Stages(k-1).Termination)
            % the angles of the terminated blocks are fixed to zero
            th = th(:,~terminatedBlocks(size(uTr,[1 2])./dec,P.Stages(k-1).Termination));
        end
        acc{k} = acc{k} + sum(exp(1i*th),2);
    end
end
Pmean = sharedAngles(P,cellfun(@(a) single(angle(a)),acc,'UniformOutput',false));
Pzero = sharedAngles(P,cellfun(@(a) zeros(size(a,1),1,'single'),acc,'UniformOutput',false));
[pQ,q] = salsun2d_band_fixed_model(P,AngleBits=options.AngleBits, ...
    InputScaleBits=options.InputScaleBits,WeightFractionBits=options.WeightFractionBits);

%% Methods
methods = {
    "DCT, 2 fixed coefficients",            @(x) blockIdct(blockDct(double(x),Cvh,dec).*zone,Cvh,dec)
    "DCT, 2 largest per block (reference)", @(x) dctLargest(double(x),Cvh,dec,nKeep)
    "LPPUFB, zero angles",                  @(x) salsun2d_infer(x,Pzero)
    "LPPUFB, mean learned angles",          @(x) salsun2d_infer(x,Pmean)
    "LPPUFB, learned shared angles",        []
    "LSUN, learned angles per position",    []
    "SA-LSUN, float",                       @(x) salsun2d_infer(x,P)
    "SA-LSUN, FPGA fixed-point",            @(x) salsun2d_infer(x,pQ,Quantizer=q,EstimatorTags=true)
    };
if ~isempty(options.LsunFile) && isfile(options.LsunFile)
    L = load(options.LsunFile,'params');
    if strcmp(boundary(L.params),boundary(P))
        methods{5,2} = @(x) salsun2d_infer(x,L.params);
    else
        fprintf('Trained LPPUFB left out: its boundary operation is %s, that of the SA-LSUN %s\n', ...
            boundary(L.params),boundary(P));
    end
else
    fprintf('No trained LPPUFB (%s): train it with train_salsun2d_lsun\n',options.LsunFile);
end
if ~isempty(options.LsunPositionFile) && isfile(options.LsunPositionFile)
    LP = load(options.LsunPositionFile,'params');
    nTrained = size(LP.params.V0.Estimator.Angles,2);
    nData = cellfun(@(u) size(u,1)*size(u,2)/prod(dec),sets);
    if ~strcmp(boundary(LP.params),boundary(P))
        fprintf('LSUN with angles per position left out: its boundary operation is %s, that of the SA-LSUN %s\n', ...
            boundary(LP.params),boundary(P));
    elseif all(nData == nTrained)
        methods{6,2} = @(x) salsun2d_infer(x,LP.params);
    else
        fprintf('LSUN with angles per position left out: trained for %d blocks, the data have %s\n', ...
            nTrained,mat2str(unique(nData)));
    end
else
    fprintf('No trained LSUN (%s): train it with train_salsun2d_lsun(Angles=''position'')\n', ...
        options.LsunPositionFile);
end
methods(cellfun(@isempty,methods(:,2)),:) = [];

M = zeros(size(methods,1),numel(sets));
for j = 1:numel(sets)
    u = sets{j};
    for i = 1:size(methods,1)
        f = methods{i,2};
        M(i,j) = mean(arrayfun(@(t) mean((double(u(:,:,t)) - double(f(u(:,:,t)))).^2,'all'), ...
            1:size(u,3)));
    end
end
T = array2table([M, M./M(end,:)],'RowNames',[methods{:,1}], ...
    'VariableNames',[setNames, "Ratio" + setNames]);
dB = 10*log10(M./M(end,:));
if strcmp(options.Data,'wave')
    fprintf('\nMSE x 1e-6 (difference to the fixed-point SA-LSUN)\n');
    for i = 1:size(methods,1)
        fprintf('%-38s',methods{i,1});
        fprintf(' | %8.3f (%+5.1f dB)',[M(i,:)*1e6; dB(i,:)]);
        fprintf('\n');
    end
else
    fprintf('\n%d images: mean MSE x 1e-4, mean PSNR, mean difference to the fixed-point SA-LSUN (range)\n', ...
        numel(sets));
    for i = 1:size(methods,1)
        fprintf('%-38s %8.3f %7.2f dB %+6.2f dB (%+.1f .. %+.1f)\n',methods{i,1},mean(M(i,:))*1e4, ...
            mean(10*log10(1./M(i,:))),mean(dB(i,:)),min(dB(i,:)),max(dB(i,:)));
    end
end
if ~isempty(options.OutputFile)
    options.TrainingData = size(options.TrainingData);   % the size only
    save(options.OutputFile,'T','zone','options');
end
end

function u = naturalImage(name,offset)
u = im2double(imread(name));
if size(u,3) == 3
    u = rgb2gray(u);
end
s = min(size(u));
if s >= 512
    u = min(max(imresize(u,512/s,'bicubic','Antialiasing',true),0),1);
    n = [512 512];
else
    n = floor(size(u)/4)*4;
end
r0 = floor((size(u,1)-n(1))/2);
c0 = floor((size(u,2)-n(2))/2);
u = single(u(r0+(1:n(1)),c0+(1:n(2))) - offset);
end

function u = centerCrop(u,n)
r0 = floor((size(u,1)-n(1))/2);
c0 = floor((size(u,2)-n(2))/2);
u = u(r0+(1:n(1)),c0+(1:n(2)),:);
end

function b = boundary(P)
b = 'Circular';
if isfield(P,'BoundaryOperation')
    b = char(P.BoundaryOperation);
end
end

function tf = terminatedBlocks(nBlk,direction)
% blocks that receive the coefficients of the opposite boundary (as in
% salsun2d_infer), in column-major order
tf = false(nBlk);
switch direction
    case 'Right', tf(:,1) = true;
    case 'Left',  tf(:,end) = true;
    case 'Down',  tf(1,:) = true;
    case 'Up',    tf(end,:) = true;
end
tf = tf(:);
end

function P = sharedAngles(P,angles)
% the same angles for every block, for any image size
P.V0.Estimator = struct('Angles',angles{1},'Function',@repeatAngles);
for iStage = 1:numel(P.Stages)
    P.Stages(iStage).Estimator = struct('Angles',angles{iStage+1},'Function',@repeatAngles);
end
end

function theta = repeatAngles(Y,est,q)
theta = repmat(q(cast(est.Angles,'like',Y),'angles'),1,size(Y,2)*size(Y,3));
end

function y = dctLargest(x,Cvh,dec,n)
Y = blockDct(x,Cvh,dec);
Z = reshape(Y,size(Y,1),[]);
[~,ix] = sort(abs(Z),1,'descend');
keep = false(size(Z));
keep(sub2ind(size(Z),ix(1:n,:),repmat(1:size(Z,2),n,1))) = true;
y = blockIdct(reshape(Z.*keep,size(Y)),Cvh,dec);
end

function Y = blockDct(x,Cvh,dec)
% as in salsun2d_infer: Y(:,r,c) = Cvh * (block (r,c) of x, column-major)
[szy,szx] = size(x);
nRows = szy/dec(1);
nCols = szx/dec(2);
blocks = permute(reshape(x,dec(1),nRows,dec(2),nCols),[1 3 2 4]);
Y = reshape(Cvh*reshape(blocks,prod(dec),[]),prod(dec),nRows,nCols);
end

function x = blockIdct(Y,Cvh,dec)
[nDec,nRows,nCols] = size(Y);
blocks = reshape(Cvh.'*reshape(Y,nDec,[]),dec(1),dec(2),nRows,nCols);
x = reshape(ipermute(blocks,[1 3 2 4]),dec(1)*nRows,dec(2)*nCols);
end

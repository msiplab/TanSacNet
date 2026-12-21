function T = evaluate_salsun2d_baselines(options)
%EVALUATE_SALSUN2D_BASELINES Image quality of SA-LSUN against block DCT and fixed-angle LSUN
%
%   T = evaluate_salsun2d_baselines() compares the reconstruction MSE of
%   the trained SA-LSUN (ParamsFile, default the estimators of the U250
%   kernel) with conventional transforms, all keeping 2 of the 16
%   coefficients of each 4 x 4 block, on held-out wave data: frames
%   551-700 of the training simulation and the independent simulations A
%   and B of evaluate_heldout_sweep (every Step-th frame of each). Methods:
%
%   - block DCT, 2 fixed coefficients: the two with the largest mean energy
%     on the training frames 2-150 (they are the DC and the coefficient of
%     channel 9, the ones the SA-LSUN mask keeps)
%   - block DCT, the 2 largest coefficients of each block (a reference:
%     the positions would have to be sent as side information)
%   - LSUN with zero angles (equal to the fixed-coefficient DCT for this
%     mask)
%   - LSUN with constant angles: the circular mean over the blocks of the
%     angles of the learned estimators on 15 training frames
%   - LSUN with learned angles shared by every block (LsunFile, from
%     train_salsun2d_lsun; skipped if empty or missing)
%   - SA-LSUN, floating point, and its fixed-point model of the FPGA
%     kernel (salsun2d_band_fixed_model, AngleBits)
%
%   T has one row per method with the MSE of each data set and the ratio
%   to the fixed-point SA-LSUN; it is also saved to OutputFile if given.
%
%   Result (Step 10, 15 frames per set, estimators of the U250 kernel,
%   LSUN trained for 400 epochs), MSE x 1e-6 for frames 551-700 / A / B:
%   DCT fixed 417 / 748 / 472; DCT best per block 219 / 458 / 245; LSUN
%   zero angles 417 / 748 / 472; LSUN mean angles 565 / 979 / 628; LSUN
%   learned shared angles 270 / 523 / 317; SA-LSUN float 4.16 / 10.3 /
%   5.18; SA-LSUN fixed-point 4.19 / 10.3 / 5.21.
%
% Requirements: MATLAB R2026b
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
    options.Step (1,1) double {mustBeInteger,mustBePositive} = 10
    options.AngleBits (1,1) double {mustBeInteger,mustBePositive} = 10
    options.OutputFile = ''
end
here = fileparts(mfilename('fullpath'));
addpath(here,fullfile(here,'..','..'),fullfile(here,'..','salsun'));
R = load(options.ParamsFile,'params');
P = R.params;
dec = [4 4];
Cvh = double(P.Cvh);
nKeep = nnz(P.Mask);
step = options.Step;

%% Data
uTr = single(salsun2d_wave_data());
uTr = uTr(:,:,2:150);
uHo = single(salsun2d_wave_data(Frames=[551 700]));
uHo = uHo(:,:,1:step:end);
uA = single(salsun2d_wave_data(Epicenters=[0.9 2.0; 2.1 1.1],Amplitudes=[10; 7]));
uA = uA(:,:,2:step:end);
uB = single(salsun2d_wave_data(Epicenters=[1.0 1.8]));
uB = uB(:,:,2:step:end);
sets = {uHo, uA, uB};
setNames = ["HeldOut","SimA","SimB"];
fprintf('%d / %d / %d frames of %d x %d, %d of %d coefficients kept\n', ...
    size(uHo,3),size(uA,3),size(uB,3),size(uHo,1),size(uHo,2),nKeep,prod(dec));

%% Block DCT with fixed coefficients (largest mean energy on the training frames)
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

%% LSUN with constant angles: zero, and the circular mean of the learned angles
acc = {};
for t = 1:10:size(uTr,3)
    [~,~,theta] = salsun2d_infer(uTr(:,:,t),P);
    if isempty(acc)
        acc = cellfun(@(a) zeros(size(a,1),1),theta,'UniformOutput',false);
    end
    for k = 1:numel(theta)
        acc{k} = acc{k} + sum(exp(1i*double(theta{k})),2);
    end
end
nBlks = size(theta{1},2);
Pmean = constantAngles(P,cellfun(@(a) repmat(single(angle(a)),1,nBlks),acc,'UniformOutput',false));
Pzero = constantAngles(P,cellfun(@(a) zeros(size(a,1),nBlks,'single'),theta,'UniformOutput',false));
[pQ,q] = salsun2d_band_fixed_model(P,AngleBits=options.AngleBits);

%% Methods
methods = {
    "DCT, 2 fixed coefficients",            @(x) blockIdct(blockDct(double(x),Cvh,dec).*zone,Cvh,dec)
    "DCT, 2 largest per block (reference)", @(x) dctLargest(double(x),Cvh,dec,nKeep)
    "LSUN, zero angles",                    @(x) salsun2d_infer(x,Pzero)
    "LSUN, mean learned angles",            @(x) salsun2d_infer(x,Pmean)
    };
if ~isempty(options.LsunFile) && isfile(options.LsunFile)
    L = load(options.LsunFile,'params');
    methods(end+1,:) = {"LSUN, learned shared angles", @(x) salsun2d_infer(x,L.params)};
else
    fprintf('No trained LSUN (%s): train it with train_salsun2d_lsun\n',options.LsunFile);
end
methods(end+1,:) = {"SA-LSUN, float", @(x) salsun2d_infer(x,P)};
methods(end+1,:) = {"SA-LSUN, FPGA fixed-point", ...
    @(x) salsun2d_infer(x,pQ,Quantizer=q,EstimatorTags=true)};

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
fprintf('\nMSE x 1e-6 (ratio to the fixed-point SA-LSUN, in dB)\n');
for i = 1:size(methods,1)
    fprintf('%-38s',methods{i,1});
    fprintf(' | %8.3f (%+5.1f dB)',[M(i,:)*1e6; 10*log10(M(i,:)./M(end,:))]);
    fprintf('\n');
end
if ~isempty(options.OutputFile)
    save(options.OutputFile,'T','zone','step');
end
end

function P = constantAngles(P,angles)
P.V0.Estimator = struct('Type','constant','Angles',angles{1});
for iStage = 1:numel(P.Stages)
    P.Stages(iStage).Estimator = struct('Type','constant','Angles',angles{iStage+1});
end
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

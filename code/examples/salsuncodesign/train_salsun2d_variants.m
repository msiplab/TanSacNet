function results = train_salsun2d_variants(options)
%TRAIN_SALSUN2D_VARIANTS Train SA-LSUN on base-field variants and evaluate streaming options
%
%   results = train_salsun2d_variants() trains the 2-D SA-LSUN of
%   main_salsun2d.m (same settings and loss) on the wave equation data,
%   once per base field variant ('none', 'batch', 'iir'), then evaluates
%   every trained network with the reference implementation:
%
%   - reconstruction error with the standardization statistics of the
%     image (the original model) and with causal statistics
%     ('previous', 'ema', 'fir2'; see salsun2d_infer_sequence)
%   - amplification of a one-block perturbation through the estimators
%     (the leak via the whole-image statistics), with the trained
%     parameters
%
%   The trained parameters are saved to OutputDir/<variant>.mat together
%   with the packed vector w for the FPGA kernel.
%
%   Options: Variants (cell, default {'none','batch','iir'}), Rho (0.9),
%   Scope ('dc'), MaxEpochs (100), MiniBatchSize (64), NumCoefs (2),
%   Crop ([300 300], top-left crop of the frames), NumFrames (149, after
%   the first frame, which the IIR variant leaves at zero), OutputDir,
%   Seed (0), StatsRho (0.9), StatsModes (cell of statistics modes to
%   evaluate, default {'image','previous','ema','fir2'}; the evaluation
%   of each mode runs the reference on every frame, several minutes for
%   300 x 300 frames), NumResidualBlocks (3) and Width (2) of the angle
%   estimators (hidden size round(Width x features)); the packed vector w
%   for the FPGA kernel is saved only for the configuration of
%   salsun2d_hls_layout (3 and 2), NeighborBlocks ([3 3]) of the local
%   state of the estimators, and BottleneckSize (0: none; otherwise the
%   size of a learned projection of the local state, on which the
%   residual blocks operate). StandardizationScope ('image', default;
%   'neighborhood': statistics of every channel over the neighbor blocks
%   of a block; 'layer': layer normalization of the state of a block;
%   'none') and StandardizationEpsilon (1e-8) set the
%   standardization of the local state (salsunStateStandardization2dLayer);
%   ResidualLayerNorm (true) the layer normalization in the residual blocks,
%   Activation ('gelu' or 'tanh') their activation and OutputMapping
%   ('linear' or 'asintanh': theta = asin(tanh(z))) the output layer.
%
%   TrainingData (default [], the wave equation data) trains on the given
%   images instead (H x W x N, e.g. salsun2d_natural_data): all N images
%   are used, cropped to Crop, and NumFrames is ignored.
%
%   BoundaryOperation ('Circular', default, or 'Termination', see
%   fcn_createsalsunlgraph2d) sets the boundary operation of the network.
%   EstimatorFunction (default fcn_createparamestimator2dlgraph) plugs in
%   another estimator, which receives EstimatorOptions (default {}) only
%   (the options of the default estimator above are not passed to it);
%   EstimatorExtractor (see salsun2d_extract_params) extracts its
%   parameters for salsun2d_infer. The default estimator receives
%   EstimatorOptions after the options above.
%
%   Validation: ValidationFrames (default [], none) lists the training
%   frames to hold out, as indices into the training frames (1 is the
%   first of them; the images of TrainingData). The network is not trained
%   on them; its loss on them is measured before the training and after
%   every epoch, and the parameters with the smallest validation loss are
%   kept (early stopping by the best epoch, over the full schedule). The
%   history is saved as validation (Frames, Loss with epoch 0 first,
%   BestEpoch, Mse), and mse is that of the remaining training frames.
%
%   InitialAnglesFile (default '', the default initialization) starts an
%   estimator with one set of angles per block (fcn_createconstestimatorlgraph)
%   from the shared angles of a results .mat trained with
%   salsun2d_invariant_estimator, the same for every block.
%
%   Distillation: TeacherFile (a results .mat with params of a trained
%   network, default '' for none) adds DistillWeight times the mean
%   squared angle difference 4*sin^2((theta - thetaTeacher)/2) of the five
%   estimators to the loss, with the teacher angles computed once by
%   salsun2d_infer on the training frames; the weight decays to zero (half
%   cosine) over the first DistillFraction of the iterations, so that the
%   end of the training optimizes the original loss only.
%
%   Requires a GPU for practical training times; runs on the CPU for
%   small settings, e.g. Crop=[32 32], NumFrames=8, MaxEpochs=2.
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
    options.Variants cell = {'none','batch','iir'}
    options.Rho (1,1) double = 0.9
    options.Scope {mustBeMember(options.Scope,{'dc','full'})} = 'dc'
    options.MaxEpochs (1,1) double = 100
    options.MiniBatchSize (1,1) double = 64
    options.NumCoefs (1,1) double = 2
    options.Crop (1,2) double = [300 300]
    options.NumFrames (1,1) double = 149
    options.OutputDir = fullfile(fileparts(mfilename('fullpath')),'results')
    options.Seed (1,1) double = 0
    options.StatsRho (1,1) double = 0.9
    options.StatsModes cell = {'image','previous','ema','fir2'}
    options.NumResidualBlocks (1,1) double {mustBeInteger,mustBeNonnegative} = 3
    options.Width (1,1) double {mustBePositive} = 2
    options.NeighborBlocks (1,2) double {mustBeInteger,mustBePositive} = [3 3]
    options.BottleneckSize (1,1) double {mustBeInteger,mustBeNonnegative} = 0
    options.TeacherFile {mustBeTextScalar} = ''
    options.DistillWeight (1,1) double {mustBeNonnegative} = 20
    options.DistillFraction (1,1) double {mustBePositive} = 0.7
    options.StandardizationScope {mustBeMember(options.StandardizationScope,{'image','neighborhood','layer','none'})} = 'image'
    options.StandardizationEpsilon (1,1) double {mustBePositive} = 1e-8
    options.ResidualLayerNorm (1,1) logical = true
    options.Activation {mustBeMember(options.Activation,{'gelu','tanh'})} = 'gelu'
    options.OutputMapping {mustBeMember(options.OutputMapping,{'linear','asintanh','atan2'})} = 'linear'
    options.BoundaryOperation {mustBeMember(options.BoundaryOperation,{'Circular','Termination'})} = 'Circular'
    options.EstimatorFunction (1,1) function_handle = @tansacnet.salsun.fcn_createparamestimator2dlgraph
    options.EstimatorOptions cell = {}
    options.EstimatorExtractor = []
    options.TrainingData {mustBeNumeric} = []
    options.ValidationFrames (1,:) double {mustBeInteger,mustBePositive} = []
    options.InitialAnglesFile {mustBeTextScalar} = ''
end
here = fileparts(mfilename('fullpath'));
addpath(here,fullfile(here,'..','..'),fullfile(here,'..','salsun'));
if ~isfolder(options.OutputDir)
    mkdir(options.OutputDir)
end
stride = [4 4];
nChsTotal = prod(stride);
coefMask = reshape([ones(options.NumCoefs,1); zeros(nChsTotal-options.NumCoefs,1)],2,[]).';
coefMask = coefMask(:);
statsModes = options.StatsModes;

%% Data
if isempty(options.TrainingData)
    u = salsun2d_wave_data();
else
    u = options.TrainingData;
end
u = single(u(1:options.Crop(1),1:options.Crop(2),:));
[szy,szx,nTotal] = size(u);
if isempty(options.TrainingData)
    frames = 2:min(1+options.NumFrames,nTotal);   % frame 1 is zero for the IIR variant
else
    frames = 1:nTotal;
    options.TrainingData = size(options.TrainingData);   % saved with the results: the size only
end
fprintf('Data: %d x %d, frames %d..%d, GPU: %d\n',szy,szx,frames(1),frames(end),canUseGPU);
assert(all(options.ValidationFrames <= numel(frames)),'train_salsun2d_variants:validation', ...
    'ValidationFrames must be indices into the %d training frames.',numel(frames))
framesVal = frames(unique(options.ValidationFrames));
framesTrn = setdiff(frames,framesVal);
if ~isempty(framesVal)
    fprintf('Validation on %d of the %d frames, training on %d\n',numel(framesVal),numel(frames),numel(framesTrn));
end

results = struct('Variant',{},'Loss',{},'Mse',{},'MseDlnetwork',{},'MaxDiffDlnetwork',{}, ...
    'Floor',{},'TrainingTime',{},'Validation',{});
for iVariant = 1:numel(options.Variants)
    variant = options.Variants{iVariant};
    fprintf('\n==== variant: base field %s\n',variant);
    [uf,~] = salsun2d_base_field(u,Method=variant,Rho=options.Rho,Scope=options.Scope,Stride=stride);

    %% Training (as in main_salsun2d.m)
    teacher = {};
    if ~isempty(options.TeacherFile)
        teacher = teacherAngles(uf(:,:,framesTrn),options.TeacherFile);
    end
    rng(options.Seed)
    tic
    [trainnet,loss,validation] = trainAnalyzer(uf(:,:,framesTrn),uf(:,:,framesVal),coefMask,options,teacher);
    trainingTime = toc;
    fprintf('training time %.0f s, final loss %.4g\n',trainingTime,loss(end));
    validation.Frames = framesVal;
    if ~isempty(framesVal)
        fprintf('best validation loss %.4g at epoch %d (before the training %.4g, last epoch %.4g)\n', ...
            min(validation.Loss),validation.BestEpoch,validation.Loss(1),validation.Loss(end));
    end

    %% Reconstruction network on the CPU, parameters for the reference and the FPGA
    reconnet = reconstructionNetwork(trainnet,[szy szx],coefMask,options);
    params = salsun2d_extract_params(reconnet,EstimatorExtractor=options.EstimatorExtractor);
    if options.NumResidualBlocks == 3 && options.Width == 2 && isequal(options.NeighborBlocks,[3 3]) ...
            && options.BottleneckSize == 0 && isDefaultEstimator(options) ...
            && strcmp(options.BoundaryOperation,'Circular')
        w = salsun2d_pack_params(params);
    else
        w = [];   % the HLS layout is built for 3 residual blocks of width 2
    end

    %% Evaluation with the reference implementation
    mse = struct();
    for iMode = 1:numel(statsModes)
        mode = statsModes{iMode};
        y = salsun2d_infer_sequence(u,params,BaseField=variant,Rho=options.Rho, ...
            Scope=options.Scope,Statistics=mode,StatsRho=options.StatsRho);
        mse.(mode) = mean((u(:,:,framesTrn) - y(:,:,framesTrn)).^2,'all');
        fprintf('  statistics %-8s  MSE %.4g\n',mode,mse.(mode));
        if ~isempty(framesVal)
            validation.Mse.(mode) = mean((u(:,:,framesVal) - y(:,:,framesVal)).^2,'all');
            fprintf('  statistics %-8s  MSE %.4g on the validation frames\n',mode,validation.Mse.(mode));
        end
    end

    % Sanity check against the dlnetwork itself (image statistics), 3 frames
    ufCheck = uf(:,:,frames(1:3));
    yNet = zeros(size(ufCheck),'single');
    yRef = zeros(size(ufCheck),'single');
    for k = 1:3
        yNet(:,:,k) = extractdata(reconnet.predict(dlarray(ufCheck(:,:,k),'SSCB')));
        yRef(:,:,k) = salsun2d_infer(ufCheck(:,:,k),params);
    end
    maxDiff = max(abs(yNet(:) - yRef(:)));
    mseNet = mean((ufCheck - yNet).^2,'all');
    fprintf('  dlnetwork vs reference (3 frames): max abs diff %.3g, dlnetwork MSE of fluctuation %.4g\n', ...
        maxDiff,mseNet);

    %% Perturbation leak with the trained parameters (double precision)
    iPerturbed = frames(min(10,numel(frames)));
    floorLevels = perturbationFloor(double(uf(:,:,iPerturbed)),salsun2d_cast_params(params,'double'));
    fprintf('  far-field change / perturbed-block change: est1 %.2g est2 %.2g est3 %.2g est4 %.2g est5 %.2g coefs %.2g output %.2g\n', ...
        floorLevels);

    %% Save
    results(iVariant).Variant = variant;
    results(iVariant).Loss = loss;
    results(iVariant).Mse = mse;
    results(iVariant).MseDlnetwork = mseNet;
    results(iVariant).MaxDiffDlnetwork = maxDiff;
    results(iVariant).Floor = floorLevels;
    results(iVariant).TrainingTime = trainingTime;
    results(iVariant).Validation = validation;
    save(fullfile(options.OutputDir,[variant '.mat']),'params','w','loss','mse','validation','floorLevels','options');
end
save(fullfile(options.OutputDir,'results.mat'),'results','options');

%% Summary
fprintf('\n%-8s','variant');
fprintf(' %10s',statsModes{:});
fprintf(' | %8s %8s %8s\n','leak est5','coefs','output');
for iVariant = 1:numel(results)
    r = results(iVariant);
    fprintf('%-8s',r.Variant);
    for iMode = 1:numel(statsModes)
        fprintf(' %10.4g',r.Mse.(statsModes{iMode}));
    end
    fprintf(' | %8.2g %8.2g %8.2g\n',r.Floor(5),r.Floor(6),r.Floor(7));
end
end

%% Training of the analyzer with the coefficient mask (main_salsun2d.m)
function [trainnet,lossHistory,validation] = trainAnalyzer(data,dataVal,coefMask,options,teacher)
import tansacnet.salsun.* tansacnet.lsun.*
[szy,szx,szt] = size(data);
nChsTotal = numel(coefMask);
estArgs = estimatorArgs(options);
analysislgraph = fcn_createsalsunlgraph2d([], ...
    'InputSize',[szy szx],'Stride',[4 4],'OverlappingFactor',[3 3], ...
    estArgs{:},'Mode','Analyzer');
trainlgraph = analysislgraph.replaceLayer('Lv1_AcOut', ...
    maskLayer('Name','Lv1_AcMask','Mask',coefMask(2:end),'NumberOfChannels',nChsTotal-1));
trainlgraph = trainlgraph.addLayers(lsunChannelConcatenation2dLayer('Name','Lv1_Cmp1_Cn'));
trainlgraph = trainlgraph.connectLayers('Lv1_AcMask','Lv1_Cmp1_Cn/ac');
trainlgraph = trainlgraph.connectLayers('Lv1_DcOut','Lv1_Cmp1_Cn/dc');

mbsize = min(options.MiniBatchSize,szt);
% Frames and their indices (for the teacher angles)
ds = combine(arrayDatastore(data,'IterationDimension',3),arrayDatastore((1:szt).'));
mbq = minibatchqueue(ds,2,'MiniBatchSize',mbsize, ...
    'MiniBatchFcn',@(x,i) deal(cat(4,x{:}),cat(1,i{:})), ...
    'MiniBatchFormat',{'SSCB',''},'OutputEnvironment',{'auto','cpu'},'PartialMiniBatch','discard');
dlX0 = next(mbq);
trainnet = dlnetwork(trainlgraph,dlX0);
assert(trainnet.Initialized)
reset(mbq);
if ~isempty(options.InitialAnglesFile)
    trainnet = setSharedAngles(trainnet,options.InitialAnglesFile);
    fprintf('  initial angles from %s\n',options.InitialAnglesFile);
end
distill = ~isempty(teacher);
if distill
    % Angle outputs of the five estimators in the order of the stages
    names = {trainnet.Layers.Name};
    thetaNames = estimatorNames(trainnet);
    % with the boundary operation 'Termination': the angles after the
    % termination, which the rotations take (and salsun2d_infer returns)
    for k = 1:numel(thetaNames)
        trm = [extractBefore(thetaNames{k},strlength(thetaNames{k})-4) 'Trm'];
        if any(strcmp(names,trm))
            thetaNames{k} = trm;
        end
    end
    assert(numel(thetaNames) == numel(teacher))
    outNames = [trainnet.OutputNames, thetaNames];
    if canUseGPU
        teacher = cellfun(@gpuArray,teacher,'UniformOutput',false);
    end
    fprintf('  distillation from %s: weight %g over the first %.0f%% of the iterations\n', ...
        options.TeacherFile,options.DistillWeight,100*options.DistillFraction);
end

numIterationsPerEpoch = floor(szt/mbsize);
numIterations = options.MaxEpochs*numIterationsPerEpoch;
B1 = 0.9; B2 = 0.999; ep = 1e-12;
initialLearnRate = 1e-3; finalLearnRate = 1e-5;
avgGrad = []; avgSqGrad = [];
iteration = 0;
lossHistory = zeros(numIterations,1);
validation = struct('Loss',[],'BestEpoch',[]);
validate = ~isempty(dataVal);
if validate
    validation.Loss = zeros(options.MaxEpochs+1,1);     % epoch 0 first
    validation.Loss(1) = validationLoss(trainnet,dataVal,mbsize);
    validation.BestEpoch = 0;
    bestLearnables = trainnet.Learnables;
end
tEpoch = tic;
for epoch = 1:options.MaxEpochs
    shuffle(mbq);
    while hasdata(mbq)
        iteration = iteration + 1;
        [dlX,idx] = next(mbq);
        if distill
            t = min(iteration/(options.DistillFraction*numIterations),1);
            lambda = options.DistillWeight*(1 + cos(pi*t))/2;
            thT = cellfun(@(T) T(:,:,idx),teacher,'UniformOutput',false);
            [gradients,loss,angleErr] = dlfeval(@modelGradientsDistill,trainnet,dlX,outNames,thT,lambda);
        else
            [gradients,loss] = dlfeval(@modelGradients,trainnet,dlX);
        end
        learnRate = finalLearnRate + (initialLearnRate - finalLearnRate) ...
            *(1 + cos(pi*iteration/numIterations))/2;
        [trainnet,avgGrad,avgSqGrad] = adamupdate(trainnet,gradients, ...
            avgGrad,avgSqGrad,iteration,learnRate,B1,B2,ep);
        lossHistory(iteration) = loss;
    end
    if validate
        validation.Loss(epoch+1) = validationLoss(trainnet,dataVal,mbsize);
        if validation.Loss(epoch+1) < min(validation.Loss(1:epoch))
            validation.BestEpoch = epoch;
            bestLearnables = trainnet.Learnables;
        end
    end
    if epoch == 1 || mod(epoch,10) == 0 || epoch == options.MaxEpochs
        if distill
            fprintf('  epoch %3d/%d  loss %.4g  rms angle difference to the teacher %.3f rad  (%.1f s/epoch)\n', ...
                epoch,options.MaxEpochs,loss,angleErr,toc(tEpoch)/epoch);
        else
            fprintf('  epoch %3d/%d  loss %.4g  (%.1f s/epoch)\n',epoch,options.MaxEpochs,loss,toc(tEpoch)/epoch);
        end
        if validate
            fprintf('             validation loss %.4g, best %.4g at epoch %d\n', ...
                validation.Loss(epoch+1),min(validation.Loss(1:epoch+1)),validation.BestEpoch);
        end
    end
end
if validate
    trainnet.Learnables = bestLearnables;
end
end

function loss = validationLoss(dlnet,data,mbsize)
% Energy compaction loss of modelGradients on all the frames of data
nT = size(data,3);
loss = 0;
for t = 1:mbsize:nT
    X = reshape(data(:,:,t:min(t+mbsize-1,nT)),size(data,1),size(data,2),1,[]);
    if canUseGPU
        X = gpuArray(X);
    end
    Y = extractdata(predict(dlnet,dlarray(X,'SSCB')));
    loss = loss + gather(sum(double(X).^2,'all') - sum(double(Y).^2,'all'));
end
loss = loss/nT;
end

function thetaNames = estimatorNames(dlnet)
% Angle outputs of the five estimators in the order of the stages
names = {dlnet.Layers.Name};
thetaNames = names(endsWith(names,'Theta'));
order = [find(contains(thetaNames,'V0_')), find(contains(thetaNames,'Vh1')), ...
    find(contains(thetaNames,'Vh2')), find(contains(thetaNames,'Vv1')), find(contains(thetaNames,'Vv2'))];
thetaNames = thetaNames(order);
end

function dlnet = setSharedAngles(dlnet,file)
% Angles of every block from the shared angles of a trained LPPUFB
R = load(file,'params');
ests = [{R.params.V0.Estimator}, arrayfun(@(s) s.Estimator,R.params.Stages(:).','UniformOutput',false)];
names = estimatorNames(dlnet);
tbl = dlnet.Learnables;
assert(numel(names) == numel(ests) && height(tbl) == numel(ests) && all(tbl.Parameter == "Angles") ...
    && all(cellfun(@(e) strcmp(e.Type,'invariant'),ests)),'train_salsun2d_variants:initialAngles', ...
    'InitialAnglesFile needs an estimator with angles per block and a file of salsun2d_invariant_estimator.')
for k = 1:numel(ests)
    i = find(tbl.Layer == string(names{k}));
    a = ests{k}.Angles(ests{k}.NumberOfZeroPadAngles+1:end);
    v = tbl.Value{i};
    tbl.Value{i} = dlarray(repmat(cast(a(:),'like',extractdata(v)),1,size(v,2)));
end
dlnet.Learnables = tbl;
end

function [gradients,loss,angleErr] = modelGradientsDistill(dlnet,dlX,outNames,thT,lambda)
% Energy compaction loss plus lambda times the mean squared angle
% difference to the teacher (periodic: 4 sin^2(d/2) ~ d^2); the returned
% loss is the energy compaction loss alone, for comparison
out = cell(1,numel(outNames));
[out{:}] = forward(dlnet,dlX,'Outputs',outNames);
dlY = out{1};
energy = sum(dlX.^2,"all")/size(dlX,4) - sum(dlY.^2,"all")/size(dlY,4);
d = 0;
for k = 2:numel(out)
    th = reshape(out{k},size(thT{k-1}));
    d = d + mean(4*sin((th - thT{k-1})/2).^2,"all");
end
total = energy + lambda*d/(numel(out)-1);
gradients = dlgradient(total,dlnet.Learnables);
loss = double(gather(extractdata(energy)));
angleErr = sqrt(double(gather(extractdata(d)))/(numel(out)-1));   % rms angle difference [rad]
end

function teacher = teacherAngles(frames,teacherFile)
% Angles of the five estimators of the teacher network on every frame,
% nAngles x nBlocks x nFrames each (salsun2d_infer, image statistics)
R = load(teacherFile,'params');
nT = size(frames,3);
teacher = {};
for t = 1:nT
    [~,~,th] = salsun2d_infer(frames(:,:,t),R.params);
    if t == 1
        teacher = cellfun(@(a) zeros(size(a,1),size(a,2),nT,'single'),th.','UniformOutput',false);
    end
    for k = 1:numel(th)
        teacher{k}(:,:,t) = single(th{k});
    end
end
end

function [gradients,loss] = modelGradients(dlnet,dlX)
% Energy compaction loss of main_salsun2d.m: ||x||^2 - ||F(x)||^2 (>= 0)
dlY = forward(dlnet,dlX);
loss = sum(dlX.^2,"all")/size(dlX,4) - sum(dlY.^2,"all")/size(dlY,4);
gradients = dlgradient(loss,dlnet.Learnables);
loss = double(gather(extractdata(loss)));
end

%% Reconstruction network (Whole, Reuse, with the mask) on the CPU
function reconnet = reconstructionNetwork(trainnet,inputSize,coefMask,options)
import tansacnet.salsun.* tansacnet.lsun.*
nChsTotal = numel(coefMask);
estArgs = estimatorArgs(options);
wholelgraph = fcn_createsalsunlgraph2d([], ...
    'InputSize',inputSize,'Stride',[4 4],'OverlappingFactor',[3 3], ...
    estArgs{:},'Mode','Whole','ThetaMode','Reuse', ...
    'Device','cpu');
wholelgraph = wholelgraph.disconnectLayers('Lv1_AcOut','Lv1_AcIn');
wholelgraph = wholelgraph.addLayers(maskLayer('Name','Lv1_AcMask', ...
    'Mask',coefMask(2:end),'NumberOfChannels',nChsTotal-1));
wholelgraph = wholelgraph.connectLayers('Lv1_AcOut','Lv1_AcMask');
wholelgraph = wholelgraph.connectLayers('Lv1_AcMask','Lv1_AcIn');
reconnet = dlnetwork(wholelgraph);

tblDst = reconnet.Learnables;
tblSrc = trainnet.Learnables;
for i = 1:height(tblSrc)
    idx = find(strcmp(tblDst.Layer,tblSrc.Layer{i}) & strcmp(tblDst.Parameter,tblSrc.Parameter{i}));
    if ~isempty(idx)
        tblDst.Value{idx} = gather(tblSrc.Value{i});
    end
end
reconnet.Learnables = tblDst;
end

%% Far-field change caused by a one-block perturbation (see measure_receptive_field)
function floorLevels = perturbationFloor(x,params)
stride = params.Stride;
nBlk = size(x)./stride;
center = floor(nBlk/2) + 1;
xp = x;
rows = (center(1)-1)*stride(1) + (1:stride(1));
cols = (center(2)-1)*stride(2) + (1:stride(2));
rng(1)
xp(rows,cols) = xp(rows,cols) + 0.5*std(x(:))*(rand(stride) - 0.5);
[y0,c0,th0] = salsun2d_infer(x,params);
[y1,c1,th1] = salsun2d_infer(xp,params);
[R,C] = ndgrid(1:nBlk(1),1:nBlk(2));
dr = min(mod(R-center(1),nBlk(1)),mod(center(1)-R,nBlk(1)));
dc = min(mod(C-center(2),nBlk(2)),mod(center(2)-C,nBlk(2)));
dist = max(dr,dc);
far = dist >= max(dist(:)) - 3;
floorLevels = zeros(1,7);
% thetas are nAngles x nBlocks with the blocks in column-major order of
% the nRows x nCols grid, so they reshape to the grid
for k = 1:5
    d = reshape(max(abs(th1{k}-th0{k}),[],1),nBlk);
    floorLevels(k) = median(d(far))/d(center(1),center(2));
end
d = reshape(max(abs(c1-c0),[],1),nBlk);
floorLevels(6) = median(d(far))/d(center(1),center(2));
dy = abs(y1-y0);
d = squeeze(max(max(reshape(dy,stride(1),nBlk(1),stride(2),nBlk(2)),[],1),[],3));
floorLevels(7) = median(d(far))/d(center(1),center(2));
end

%% Options of fcn_createsalsunlgraph2d for the estimators and the boundary
function args = estimatorArgs(options)
args = {'NumberOfVanishingMoments',true,'BoundaryOperation',options.BoundaryOperation, ...
    'EstimatorFunction',options.EstimatorFunction};
if isDefaultEstimator(options)
    args = [args {'NumberOfNeighborBlocks',options.NeighborBlocks, ...
        'NumberOfResidualBlocks',options.NumResidualBlocks,'Width',options.Width, ...
        'BottleneckSize',options.BottleneckSize, ...
        'EstimatorOptions',[{'StandardizationScope',options.StandardizationScope, ...
        'StandardizationEpsilon',options.StandardizationEpsilon, ...
        'ResidualLayerNorm',options.ResidualLayerNorm, ...
        'Activation',options.Activation,'OutputMapping',options.OutputMapping} ...
        options.EstimatorOptions(:).']}];
else
    args = [args {'EstimatorOptions',options.EstimatorOptions}];
end
end

function tf = isDefaultEstimator(options)
tf = endsWith(func2str(options.EstimatorFunction),'fcn_createparamestimator2dlgraph');
end

function [y,sum1,sum2,muUsed,sigmaUsed] = salsun2d_infer_gpu(x,params,mu,sigma)
%SALSUN2D_INFER_GPU SA-LSUN 2-D inference on a GPU (4x4 blocks)
%
%   [y,sum1,sum2,mu,sigma] = salsun2d_infer_gpu(x,params,mu,sigma) computes
%   what salsun2d_infer_fast computes, for a gpuArray frame x and 4x4
%   blocks (salsun2d_infer_fast calls it for gpuArray inputs). The
%   arguments and outputs are those of salsun2d_infer_fast. It differs in
%   how the data are laid out and processed, not in what is computed:
%
%   - The coefficients are stored block by block: one row per block
%     (nB x 16), and the angles likewise (nB x number of angles). The
%     coefficients of a half or the channels of an estimator are then
%     contiguous columns, and neighboring GPU threads, one per block,
%     access neighboring addresses.
%   - All rotations of a block, with the multipliers of its half, run in
%     one GPU kernel (salsun2d_givens_gpu): each block reads its
%     coefficients and angles once and writes the results once.
%   - The features of an estimator (its channels in the neighbor blocks)
%     are gathered in one indexing operation, with the indices of the
%     neighbor blocks computed once per frame size and kept. The features
%     come out ordered by channel then neighbor instead of by neighbor then
%     channel, and the weights of the estimator are reordered to match.
%   - The fully connected layers are products on the right: F*W.'.
%
%   The results agree with salsun2d_infer_fast up to rounding (in double
%   precision to about 1e-12, see Salsun2dInferFastTestCase).
%
%   Unlike salsun2d_infer_fast on the CPU, it also takes parameters with
%   the boundary operation 'Termination' (see fcn_createsalsunlgraph2d
%   and salsun2d_infer), for estimators that use no statistics of the
%   frame (StdScope 'layer' or 'none'): the estimators take zeros for the
%   neighbor blocks beyond the boundary, and in the stages with a
%   termination the blocks that received the coefficients of the opposite
%   boundary are zero for the estimator and have zero angles. The sums
%   are those of the estimator inputs, with these zeros. The results then
%   agree with salsun2d_infer up to rounding.
%
% Requirements: MATLAB R2026b, Parallel Computing Toolbox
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
if isfield(params,'BoundaryOperation') && ~any(strcmp(params.BoundaryOperation,{'Circular','Termination'}))
    error('salsun2d_infer_gpu:boundary','Only the boundary operations ''Circular'' and ''Termination'' are supported (use salsun2d_infer)')
end
dec = double(gather(params.Stride));     % sizes and indices on the host
nDec = size(params.Cvh,1);
if ~isequal(dec,[4 4]) || nDec ~= 16
    error('salsun2d_infer_gpu:blocks','Only 4x4 blocks are supported (use salsun2d_infer_fast on the CPU)')
end
ps = nDec/2;
[szy,szx] = size(x);
nRows = szy/dec(1);
nCols = szx/dec(2);
nEst = 1 + numel(params.Stages);
sum1 = zeros(nDec,nEst,'like',x);
sum2 = zeros(nDec,nEst,'like',x);
measure = isempty(mu);
muUsed = zeros(nDec,nEst,'like',x);
sigmaUsed = ones(nDec,nEst,'like',x);
if ~measure
    muUsed(:) = mu;
    sigmaUsed(:) = sigma;
end

%% Analysis (Y: nB x 16, the transpose of Y in salsun2d_infer_fast)
blocks = reshape(permute(reshape(x,dec(1),nRows,dec(2),nCols),[2 4 1 3]),nRows*nCols,nDec);
Y = blocks*params.Cvh.';
[theta,s1,s2,ch,m,sg] = estimateAngles(Y,params.V0.Estimator,muUsed(:,1),sigmaUsed(:,1),measure,nRows,nCols,0,[]);
sum1(ch,1) = s1; sum2(ch,1) = s2; muUsed(ch,1) = m; sigmaUsed(ch,1) = sg;
Y = salsun2d_givens_gpu(Y,theta,params.V0.MusW(:,1),params.V0.MusU(:,1),'V0',false);
nStages = numel(params.Stages);
nAng = ps*(ps-1)/2;
thetas = cell(1,nStages);
for iStage = 1:nStages
    st = params.Stages(iStage);
    Y = atomExtension(Y,st.Shift,st.Target,nRows,nCols);
    nUsed = nAng;
    if iStage == nStages
        nUsed = ps - 1;             % last stage: only the rotations of channel ps+1 matter
    end
    keep = [];
    if isfield(st,'Termination') && ~isempty(st.Termination)
        keep = terminationKeep(nRows,nCols,st.Termination,Y);
    end
    [thetas{iStage},s1,s2,ch,m,sg] = estimateAngles(Y,st.Estimator,muUsed(:,iStage+1),sigmaUsed(:,iStage+1),measure,nRows,nCols,nUsed,keep);
    sum1(ch,iStage+1) = s1; sum2(ch,iStage+1) = s2; muUsed(ch,iStage+1) = m; sigmaUsed(ch,iStage+1) = sg;
    Y = salsun2d_givens_gpu(Y,thetas{iStage},[],st.Mus(:,1),stageMode(nUsed),false);
end

%% Coefficient mask (the last stage keeps channel ps+1 of the antisymmetric half)
Y = params.Mask(:).'.*Y;

%% Synthesis
for iStage = nStages:-1:1
    st = params.Stages(iStage);
    nUsed = nAng;
    if iStage == nStages
        nUsed = ps - 1;
    end
    Y = salsun2d_givens_gpu(Y,thetas{iStage},[],st.SynMus(:,1),stageMode(nUsed),true);
    Y = atomExtension(Y,st.SynShift,st.SynTarget,nRows,nCols);
end
Y = salsun2d_givens_gpu(Y,theta,params.V0t.MusW(:,1),params.V0t.MusU(:,1),'V0',true);
blocks = reshape(Y*params.Cvh,nRows,nCols,dec(1),dec(2));
y = reshape(ipermute(blocks,[2 4 1 3]),szy,szx);
end

function mode = stageMode(nUsed)
% Mode of salsun2d_givens_gpu for the rotations of a stage
if nUsed == 7
    mode = 'Stage7';
else
    mode = 'Stage28';
end
end

function Y = atomExtension(Y,shift,target,nRows,nCols)
% Y: nB x 16; the halves are contiguous columns and the shift moves whole
% rows of the block grid
ps = size(Y,2)/2;
Ys = Y(:,1:ps) + Y(:,ps+1:end);
Ya = Y(:,1:ps) - Y(:,ps+1:end);
if ischar(target) || isstring(target)
    isDifference = strcmp(target,'Difference');
else
    isDifference = target ~= 0;
end
if isDifference
    Ya = reshape(circshift(reshape(Ya,nRows,nCols,ps),[shift 0]),nRows*nCols,ps);
else
    Ys = reshape(circshift(reshape(Ys,nRows,nCols,ps),[shift 0]),nRows*nCols,ps);
end
Y = [0.5*(Ys+Ya), 0.5*(Ys-Ya)];
end

function keep = terminationKeep(nRows,nCols,direction,like)
% nB x 1, zero for the blocks that receive the coefficients of the
% opposite boundary in an atom extension in direction (terminatedBlocks
% in salsun2d_infer), one elsewhere
keep = ones(nRows,nCols,'like',like);
switch direction
    case 'Right', keep(:,1) = 0;
    case 'Left',  keep(:,end) = 0;
    case 'Down',  keep(1,:) = 0;
    case 'Up',    keep(end,:) = 0;
    otherwise
        error('salsun2d_infer_gpu:termination','Unknown direction %s',direction)
end
keep = keep(:);
end

function [theta,s1,s2,ch,muCh,sgCh] = estimateAngles(Y,est,mu,sigma,measure,nRows,nCols,nUsed,keep)
% Angles of all blocks (nB x number of angles); as estimateAngles in
% salsun2d_infer_fast with the blocks in the rows. keep (nB x 1, or
% empty): zero for the blocks of a terminated stage, whose state is zero
% for the estimator and whose angles are zero
stdScope = 'image';
if isfield(est,'StdScope')
    stdScope = est.StdScope;
end
zeroPad = isfield(est,'Padding') && strcmp(est.Padding,'zero');
if (zeroPad || ~isempty(keep)) && strcmp(stdScope,'image')
    error('salsun2d_infer_gpu:scope',['With the boundary operation ''Termination'' only estimators with layer ' ...
        'standardization (or none) are supported (use salsun2d_infer)'])
end
if ~isfield(est,'ResBlocks') || (isfield(est,'Padding') && ~any(strcmp(est.Padding,{'circular','zero'}))) ...
        || ~any(strcmp(stdScope,{'image','layer','none'})) ...
        || (isfield(est,'Activation') && ~any(strcmp(est.Activation,{'gelu','tanh'}))) ...
        || (isfield(est,'OutputMapping') && ~any(strcmp(est.OutputMapping,{'linear','asintanh'})))
    error('salsun2d_infer_gpu:scope',['Only estimators with circular or zero padding, image or layer ' ...
        'standardization (or none), GELU or tanh and a linear or asin(tanh) output are supported (use salsun2d_infer)'])
end
useTanh = isfield(est,'Activation') && strcmp(est.Activation,'tanh');
asinTanh = isfield(est,'OutputMapping') && strcmp(est.OutputMapping,'asintanh');
ch = double(gather(est.Channels));
nCh = numel(ch);
nv = double(gather(est.Neighbor(1)));
nh = double(gather(est.Neighbor(2)));
Xc = Y(:,ch);                                   % nB x nCh
if ~isempty(keep)
    Xc = keep.*Xc;                              % terminated blocks: zero state
end
s1 = sum(Xc,1).';
s2 = sum(Xc.^2,1).';
if measure
    nBlks = size(Xc,1);
    muCh = s1/nBlks;
    sgCh = sqrt(sum((Xc - muCh.').^2,1).'/(nBlks-1)) + cast(est.Epsilon,'like',Xc);
else
    muCh = mu(ch);
    sgCh = sigma(ch);
end
if strcmp(stdScope,'image')
    Xs = (Xc - muCh.')./sgCh.';                 % standardized channels
else
    Xs = Xc;                                    % 'layer': normalized after extraction
end
% Features: F(b,k+nNbr*(c-1)) = Xs(neighbor k of block b, c), i.e. the
% feature c+nCh*(k-1) of salsun2d_infer_fast is column perm(.) here
nNbr = nv*nh;
if zeroPad
    Xs = [Xs; zeros(1,nCh,'like',Xs)];          % the row of the blocks beyond the boundary
end
F = reshape(Xs(neighborIndex(nRows,nCols,nv,nh,zeroPad),:),nRows*nCols,nNbr*nCh);
[kk,cc] = ndgrid(1:nNbr,1:nCh);
perm = cc(:) + nCh*(kk(:)-1);
if strcmp(stdScope,'layer')
    % layer normalization of the state of every block
    mL = mean(F,2);
    vL = mean((F-mL).^2,2);
    F = est.StdGamma(perm).'.*((F-mL)./sqrt(vL+cast(est.Epsilon,'like',F))) + est.StdBeta(perm).';
end
if isfield(est,'Wp') && ~isempty(est.Wp)
    F = F*est.Wp(:,perm).' + est.Bp.';
    perm = 1:size(est.Wp,1);                    % the projected features keep their order
end
for iRes = 1:numel(est.ResBlocks)
    r = est.ResBlocks(iRes);
    if isempty(r.Gamma)                         % no layer normalization
        ln = F;
    else
        m = mean(F,2);
        v = mean((F-m).^2,2);
        ln = r.Gamma(perm).'.*((F-m)./sqrt(v+1e-5)) + r.Beta(perm).';
    end
    z1 = ln*r.W1(:,perm).' + r.B1.';
    if useTanh
        a = tanh(z1);
    else
        a = 0.5*z1.*(1+tanh(sqrt(2/pi)*(z1+0.044715*z1.^3)));
    end
    F = F + a*r.W2(perm,:).' + r.B2(perm).';
end
nZ = double(gather(est.NumberOfZeroPadAngles));
if nUsed > 0
    th = F*est.Wo(1:nUsed,perm).' + est.Bo(1:nUsed).';
else
    th = F*est.Wo(:,perm).' + est.Bo.';
end
if asinTanh
    th = 2*atan(tanh(th/2));                    % asin(tanh(z))
end
if ~isempty(keep)
    th = keep.*th;                              % terminated blocks: zero angles
end
theta = [zeros(size(F,1),nZ,'like',F), th];
end

function idx = neighborIndex(nRows,nCols,nv,nh,zeroPad)
% Rows of the neighbor blocks (nv*nh*nB x 1 gpuArray): idx(b+nB*(k-1)) is
% the block whose channels circshift(...,[0 vshift hshift]) brings to
% block b, k running over vshift = fix(nv/2):-1:-fix(nv/2) and, inside,
% hshift = fix(nh/2):-1:-fix(nh/2). With zeroPad, the neighbors beyond the
% boundary are row nB+1 instead of the blocks of the opposite boundary.
% Kept for the last frame sizes used.
persistent keys vals
key = [nRows nCols nv nh zeroPad];
for i = 1:numel(keys)
    if isequal(keys{i},key) && existsOnGPU(vals{i})
        idx = vals{i};
        return
    end
end
iv0 = (0:nRows-1).';
ih0 = 0:nCols-1;
idx = zeros(nRows*nCols,nv*nh);
k = 0;
for vshift = fix(nv/2):-1:-fix(nv/2)
    for hshift = fix(nh/2):-1:-fix(nh/2)
        k = k + 1;
        iv = iv0 - vshift;
        ih = ih0 - hshift;
        src = (mod(iv,nRows) + 1) + nRows*mod(ih,nCols);
        if zeroPad
            src(iv < 0 | iv >= nRows,:) = nRows*nCols + 1;
            src(:,ih < 0 | ih >= nCols) = nRows*nCols + 1;
        end
        idx(:,k) = src(:);
    end
end
idx = gpuArray(uint32(idx(:)));
keys = [{key} keys(1:min(end,3))];
vals = [{idx} vals(1:min(end,3))];
end

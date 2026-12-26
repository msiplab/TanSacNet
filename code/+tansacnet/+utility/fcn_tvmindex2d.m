function [w,phi,lambda,G] = fcn_tvmindex2d(analyzer,varargin)
%FCN_TVMINDEX2D Index of the local trend vanishing moments of a 2-D transform
%
%   [w,phi,lambda,G] = fcn_tvmindex2d(analyzer,'InputSize',[H W],...
%       'Stride',[mv mh],'NumberOfLevels',nLevels,'Margin',margin)
%   examines in which direction a trend surface (an inclined plane) is
%   annihilated by the AC atoms of every block of a trained transform,
%   e.g., an LSUN. No constraint is needed in the training.
%
%   Input
%     analyzer : function handle, C = analyzer(X), of the analysis
%                X : H x W x 1 x nSamples (double)
%                C : 1 x nLevels cell array of the AC coefficients,
%                    C{iLv} : nRows x nCols x nAcs x nSamples with
%                    [nRows nCols] = [H W]./([mv mh].^iLv)
%                    (a numeric array is also accepted for one level)
%                It must be linear. The angles of an SA-LSUN depend on the
%                input, so that they have to be fixed to those of the image
%                of interest beforehand; otherwise an error is thrown.
%
%   Output (1 x nLevels cell arrays)
%     w      : nRows x nCols, index in [0,1],
%              max(0,1-lambda1)*min(1,lambda2)
%                 *(lambda2-lambda1)/(lambda1+lambda2).
%              Close to 1 if the trend vanishes in the direction phi only,
%              0 for the block DCT, and close to 0 also if the trend
%              nearly vanishes in every direction (small lambda1 and
%              lambda2, two vanishing moments)
%     phi    : nRows x nCols, direction of the gradient of the trend with
%              the least response in radian, in (-pi/2,pi/2], from the
%              horizontal axis to the (downward) vertical axis. Not
%              reliable for a small w
%     lambda : nRows x nCols x 2, eigenvalues of G, lambda1 <= lambda2
%     G      : 2 x 2 x nRows x nCols, Gram matrix of the AC responses to
%              the planes of unit slope in the horizontal and the vertical
%              direction, normalized so that the mean of the eigenvalues is
%              1 for the block DCT. The energy of the response to the plane
%              of gradient u is proportional to u.'*G*u. G does not change
%              under orthonormal transforms among the AC channels
%
%   'Margin' (default 0) sets the results of this number of blocks at every
%   boundary to NaN. The planes are discontinuous at the boundary of the
%   periodic extension, so that the blocks whose atoms wrap around have to
%   be excluded.
%
% Requirements: MATLAB R2022a
%
% Copyright (c) 2026, Shogo MURAMATSU
%
% All rights reserved.
%
% Contact address: Shogo MURAMATSU,
%                Faculty of Engineering, Niigata University,
%                8050 2-no-cho Ikarashi, Nishi-ku,
%                Niigata, 950-2181, JAPAN
%
% http://msiplab.eng.niigata-u.ac.jp/

p = inputParser;
addParameter(p,'InputSize',[32 32])
addParameter(p,'Stride',[2 2])
addParameter(p,'NumberOfLevels',1)
addParameter(p,'Margin',0)
parse(p,varargin{:})
inputSize = p.Results.InputSize;
stride = p.Results.Stride;
nLevels = p.Results.NumberOfLevels;
margin = p.Results.Margin;
if any(mod(inputSize./(stride.^nLevels),1))
    throw(MException('TvmIndex:InvalidInputSize',...
        '[%d %d] : Input size should be a multiple of stride^%d.',...
        inputSize(1),inputSize(2),nLevels))
end

% Probes: a constant, the horizontal and vertical planes and a mixture of
% them, which is used only to check the linearity
[x,y] = meshgrid((1:inputSize(2))-(inputSize(2)+1)/2,...
    (1:inputSize(1))-(inputSize(1)+1)/2);
c = ones(inputSize);
C = analyzer(cat(4,c,x,y,c+x-2*y));
if ~iscell(C)
    C = {C};
end

w = cell(1,nLevels);
phi = cell(1,nLevels);
lambda = cell(1,nLevels);
G = cell(1,nLevels);
for iLv = 1:nLevels
    nBlocks = inputSize./(stride.^iLv);
    Z = double(gather(extractdataif(C{iLv})));
    if ~isequal([size(Z,1) size(Z,2) size(Z,4)],[nBlocks 4])
        throw(MException('TvmIndex:InvalidCoefficientSize',...
            'Level %d : AC coefficients should be %d x %d x nAcs x nSamples.',...
            iLv,nBlocks(1),nBlocks(2)))
    end
    t1 = Z(:,:,:,1);
    tx = Z(:,:,:,2);
    ty = Z(:,:,:,3);
    if norm(Z(:,:,:,4)-(t1+tx-2*ty),'fro') > 1e-3*norm(Z(:),2)
        throw(MException('TvmIndex:NonlinearAnalyzer',...
            ['The analyzer is not linear. Fix the angles before the '...
            'diagnosis if they depend on the input.']))
    end

    % Move the origin of the planes to the center of every block
    % (no effect without DC leakage)
    [cx,cy] = meshgrid(...
        ((1:nBlocks(2))-(nBlocks(2)+1)/2)*stride(2)^iLv,...
        ((1:nBlocks(1))-(nBlocks(1)+1)/2)*stride(1)^iLv);
    tx = tx - cx.*t1;
    ty = ty - cy.*t1;

    % Mean AC energy of the block DCT for the planes of unit slope
    ref = prod(stride)^iLv*mean((stride.^2-1).*stride.^(2*(iLv-1)))/12;
    a = sum(tx.^2,3)/ref;
    b = sum(tx.*ty,3)/ref;
    d = sum(ty.^2,3)/ref;

    % Eigenvalue decomposition of [a b; b d]
    s = hypot((a-d)/2,b);
    l1 = max((a+d)/2-s,0);
    l2 = (a+d)/2+s;
    ph = atan2(2*b,a-d)/2 + pi/2; % (0,pi]
    ph(ph>pi/2) = ph(ph>pi/2) - pi;
    dr = 2*s./max(l1+l2,eps);

    isOut = true(nBlocks);
    isOut(margin+1:end-margin,margin+1:end-margin) = false;
    % min(l2,1): the ratio dr has no meaning if the response is small in
    % every direction
    w{iLv} = setnan(max(1-l1,0).*min(l2,1).*dr,isOut);
    phi{iLv} = setnan(ph,isOut);
    lambda{iLv} = cat(3,setnan(l1,isOut),setnan(l2,isOut));
    g = cat(3,setnan(a,isOut),setnan(b,isOut),setnan(b,isOut),setnan(d,isOut));
    G{iLv} = reshape(permute(g,[3 1 2]),[2 2 nBlocks]);
end

end

function X = setnan(X,isOut)
X(isOut) = NaN;
end

function X = extractdataif(X)
if isdlarray(X)
    X = extractdata(X);
end
end

function lgraph = salsun2d_invariant_estimator(lgraph,varargin)
%SALSUN2D_INVARIANT_ESTIMATOR Estimator of angles shared by every block (LPPUFB)
%
%   lgraph = salsun2d_invariant_estimator(lgraph,...) is an estimator for
%   EstimatorFunction of tansacnet.salsun.fcn_createsalsunlgraph2d (and
%   train_salsun2d_variants) with the interface of
%   tansacnet.salsun.fcn_createconstestimatorlgraph, but one set of
%   learnable angles for all blocks (salsunInvariantAngleLayer): the
%   network with this estimator is a 2-D nonseparable linear-phase
%   paraunitary filter bank (LPPUFB, type-I NSOLT) with learned angles,
%   not an LSUN (an LSUN can change its angles with the position).
%   Extract its parameters with EstimatorExtractor=@salsun2d_extract_invariant.
%   See train_salsun2d_lsun.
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
if isempty(lgraph)
    lgraph = layerGraph;
end
import tansacnet.lsun.*
import tansacnet.salsun.*
p = inputParser;
addParameter(p,'Prefix','')
addParameter(p,'TargetType','Initial')
addParameter(p,'NumberOfChannels',[])
addParameter(p,'NoDcLeakage',false)
addParameter(p,'NumberOfBlocks',[])
addParameter(p,'Stride',[])
addParameter(p,'Side','Analysis')
addParameter(p,'StageName','')
parse(p,varargin{:})

prefix = p.Results.Prefix;
[nAnglesFull,nZeroPad] = fcn_salsunanglecounts(p.Results.TargetType,...
    p.Results.NumberOfChannels,p.Results.NoDcLeakage);
layers = [
    lsunIdentityLayer('Name',[prefix 'Ext'])
    salsunInvariantAngleLayer('Name',[prefix 'Theta'],...
        'NumberOfBlocks',p.Results.NumberOfBlocks,...
        'NumberOfAngles',nAnglesFull-nZeroPad,...
        'NumberOfZeroPadAngles',nZeroPad)
    ];
lgraph = lgraph.addLayers(layers);
end

function est = salsun2d_extract_invariant(getLayer,prefix)
%SALSUN2D_EXTRACT_INVARIANT Parameters of salsun2d_invariant_estimator
%
%   est = salsun2d_extract_invariant(getLayer,prefix) is the
%   EstimatorExtractor of salsun2d_extract_params for the estimator of
%   salsun2d_invariant_estimator: est.Angles holds the angles shared by
%   every block (with the zero-padded leading angles) and est.Function
%   repeats them for every block in salsun2d_infer.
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
outl = getLayer([prefix 'Theta']);
assert(isa(outl,'salsunInvariantAngleLayer'), ...
    'salsun2d_extract_invariant:layer','%sTheta is not a salsunInvariantAngleLayer.',prefix)
angles = outl.Angles;
if isa(angles,'dlarray')
    angles = extractdata(angles);
end
est.Type = 'invariant';
est.NumberOfZeroPadAngles = double(outl.NumberOfZeroPadAngles);
est.Angles = [zeros(est.NumberOfZeroPadAngles,1,'single'); single(gather(angles))];
est.Function = @invariantAngles;
end

function theta = invariantAngles(Y,est,q)
theta = repmat(q(cast(est.Angles,'like',Y),'angles'),1,size(Y,2)*size(Y,3));
end

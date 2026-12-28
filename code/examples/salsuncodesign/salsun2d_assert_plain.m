function salsun2d_assert_plain(params,caller,boundary)
%SALSUN2D_ASSERT_PLAIN Check that the parameters need no plug-in support
%
%   salsun2d_assert_plain(params,caller) throws an error if params (from
%   salsun2d_extract_params) has the boundary operation 'Termination' or
%   an estimator other than the default one (constant angles, plug-in
%   estimators). caller names the function that implements the transform
%   itself (the fast MEX inference, the band and FPGA designs) and
%   supports only circular boundaries and the default estimator;
%   salsun2d_infer supports all of them.
%
%   salsun2d_assert_plain(params,caller,'Termination') checks for a caller
%   that supports boundary termination only (the U250 kernel built with
%   TERMINATION=1): params must have that boundary operation in the
%   directions of the kernel, and default estimators with zeros beyond the
%   boundary.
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
if nargin < 3, boundary = 'Circular'; end
given = 'Circular';
if isfield(params,'BoundaryOperation'), given = params.BoundaryOperation; end
if ~strcmp(given,boundary)
    error('salsun2d:unsupported', ...
        '%s supports the boundary operation ''%s'' only here, not ''%s'' (use salsun2d_infer).',caller,boundary,given)
end
padding = 'circular';
if strcmp(boundary,'Termination')
    padding = 'zero';
    if ~isequal({params.Stages.Termination},{'Right','','Down',''})
        error('salsun2d:unsupported','%s: unexpected directions of the boundary termination.',caller)
    end
end
ests = [{params.V0.Estimator}, arrayfun(@(s) s.Estimator,params.Stages(:).','UniformOutput',false)];
for k = 1:numel(ests)
    e = ests{k};
    if isfield(e,'Function') || (isfield(e,'Type') && ~strcmp(e.Type,'param')) ...
            || (isfield(e,'Padding') && ~strcmp(e.Padding,padding)) ...
            || (~isfield(e,'Padding') && ~strcmp(padding,'circular'))
        error('salsun2d:unsupported', ...
            '%s supports the default estimator with %s neighbors only (use salsun2d_infer).',caller,padding)
    end
end
end

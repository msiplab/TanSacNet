%SETPATH Path setup for *TanSacNet Package*
%
% Requirements: MATLAB R2022a
%
% Copyright (c) 2022, Shogo MURAMATSU
%
% All rights reserved.
%
% Contact address: Shogo MURAMATSU,
%    Faculty of Engineering, Niigata University,
%    8050 2-no-cho Ikarashi, Nishi-ku,
%    Niigata, 950-2181, JAPAN
%
% LinedIn: https://www.linkedin.com/in/shogo-muramatsu-627b084b
%
isMexCodesAvailable = true;

% The folder of this file is the root, so that setpath works from any
% current folder (e.g., when the package is installed as an add-on)
rootdir = fileparts(mfilename('fullpath'));
if  exist(fullfile(rootdir,'+tansacnet'),'dir') == 7
    envname = 'TANSACNET_ROOT';
    if strcmp(getenv(envname),'')
        setenv(envname,rootdir)
    end
    addpath(getenv(envname))
    %
    sdirmexcodes = fullfile(getenv(envname),'mexcodes');
    if isMexCodesAvailable && exist(sdirmexcodes,"dir")
        addpath(sdirmexcodes)
    elseif strfind(path,sdirmexcodes)  %#ok
        rmpath(sdirmexcodes)
    end
else
    error(['The folder +tansacnet is not found in ' rootdir '.']);
end

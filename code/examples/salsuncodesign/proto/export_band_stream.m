function export_band_stream(outDir,u,params,yref,options)
%EXPORT_BAND_STREAM Frames and parameters for host_stream.cpp
%
%   export_band_stream(outDir,u,params) writes the frames u (szy x szx x n,
%   single) line by line (frames.bin, size.txt) and the parameters of the
%   kernel salsun2d_band_df (prm.bin, wmem.bin, bmem.bin, ln.bin) from
%   params (salsun2d_extract_params), as salsun2d_band_df_u250 passes them.
%
%   export_band_stream(outDir,u,params,yref) also writes the expected
%   output yref (as u, e.g. of salsun2d_band_df_u250) to yref.bin.
%
%   WeightFractionBits (default 15) is 18 - EST_WGT_I of the kernel
%   (est_df.h).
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
    outDir {mustBeTextScalar}
    u (:,:,:) single
    params (1,1) struct
    yref (:,:,:) single = []
    options.WeightFractionBits (1,1) double {mustBeInteger} = 15
end
% The bands of host_stream.cpp start before the bottom of the frame has
% arrived, which only boundary termination allows
salsun2d_assert_plain(params,'export_band_stream','Termination');
assert(isempty(yref) || isequal(size(yref),size(u)),'yref must have the size of u')
if ~isfolder(outDir), mkdir(outDir); end
prm = [params.Cvh(:); params.Mask(:); params.V0.MusW(:,1); params.V0.MusU(:,1); ...
    params.V0t.MusW(:,1); params.V0t.MusU(:,1)];
for s = 1:numel(params.Stages), prm = [prm; params.Stages(s).Mus(:,1)]; end %#ok<AGROW>
for s = 1:numel(params.Stages), prm = [prm; params.Stages(s).SynMus(:,1)]; end %#ok<AGROW>
assert(numel(prm) == 368)
[w,b,ln] = pack_est_df(params,WeightFractionBits=options.WeightFractionBits);
writeBin('prm.bin',prm,'single');
writeBin('wmem.bin',w.'*2^options.WeightFractionBits,'double');   % integers
writeBin('bmem.bin',b,'double');
writeBin('ln.bin',ln.','single');
writeBin('frames.bin',permute(u,[2 1 3]),'single');
if ~isempty(yref), writeBin('yref.bin',permute(yref,[2 1 3]),'single'); end
fid = fopen(fullfile(outDir,'size.txt'),'w');
fprintf(fid,'%d %d %d\n',size(u,1),size(u,2),size(u,3));
fclose(fid);

    function writeBin(name,v,type)
        fid = fopen(fullfile(outDir,name),'w','ieee-le');
        n = fwrite(fid,v,type);
        fclose(fid);
        assert(n == numel(v),'%s not written',name)
    end
end

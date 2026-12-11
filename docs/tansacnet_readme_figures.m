%TANSACNET_README_FIGURES Generate the figures of README.md
%
% This script runs code/quickstart.m and saves the figures used in
% README.md to docs/images. Run it from any folder:
%
%    >> run('<path to TanSacNet>/docs/tansacnet_readme_figures.m')
%
% Requirements: MATLAB R2025a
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
% https://www.eng.niigata-u.ac.jp/~msiplab/
%
rootdir_ = fileparts(fileparts(mfilename('fullpath')));
imgdir_ = fullfile(rootdir_,'docs','images');
if ~exist(imgdir_,'dir')
    mkdir(imgdir_)
end
olddir_ = cd(fullfile(rootdir_,'code'));
cleanup_ = onCleanup(@() cd(olddir_));
run(fullfile(rootdir_,'code','quickstart.m'))

%% Atomic images at the center block and at 3x3 blocks, and boundary operations
hfig = figure('Color','w','Position',[100 100 1200 400]);
tl = tiledlayout(hfig,1,3,'TileSpacing','loose','Padding','compact');

% Atomic images at the center block
tlA = tiledlayout(tl,stride(1),stride(2),'TileSpacing','tight');
tlA.Layout.Tile = 1;
vmax = max(abs(atoms(:)));
for iAtom = 1:nChs
    nexttile(tlA)
    imshow(atoms(:,:,iAtom),[-vmax vmax],'InitialMagnification','fit')
end
title(tlA,sprintf('Atomic images (%d channels)',nChs))

% Atomic images of one channel at 3x3 blocks
tlB = tiledlayout(tl,numel(offsets),numel(offsets),'TileSpacing','tight');
tlB.Layout.Tile = 2;
vmax = max(abs(atomsLoc(:)));
for iAtom = 1:numel(offsets)^2
    nexttile(tlB)
    imshow(atomsLoc(:,:,iAtom),[-vmax vmax],'InitialMagnification','fit')
end
title(tlB,sprintf('Channel %d at 3x3 blocks (locally varying)',iCh))

% Boundary operations
ax = nexttile(tl,3);
bar(ax,colMax.')
xlabel(ax,'Block column (1: input edge)')
ylabel(ax,'Max |coefficient|')
legend(ax,boundaryOperations,'Location','north')
title(ax,'Boundary operation','FontWeight','normal')

exportgraphics(hfig,fullfile(imgdir_,'lsun_atoms.png'),'Resolution',100)

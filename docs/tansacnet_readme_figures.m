%TANSACNET_README_FIGURES Generate the figures of README.md
%
% This script trains an LSUN on an image so that the energy is compacted
% into a few coefficients, and saves the atomic images at two locations
% to docs/images/lsun_atoms.png. Run it from any folder:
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
run(fullfile(rootdir_,'code','setpath.m'))
import tansacnet.lsun.*

%% Parameters
img = im2single(imread('cameraman.tif'));
[szy,szx] = size(img);
stride = [4 4];      % Stride
ovlpFactor = [3 3];  % Overlapping factor
nChs = prod(stride); % Number of channels
nCoefs = 4;          % Number of coefficients kept (DC and nCoefs-1 AC)
nIters = 300;        % Number of iterations
learnRate = 1e-2;    % Learning rate of Adam
blocks = [16 28; 30 22]; % Blocks to show [row col]
args = {'InputSize',[szy szx],'Stride',stride,...
    'OverlappingFactor',ovlpFactor,'NumberOfLevels',1,...
    'NumberOfVanishingMoments',true,'BoundaryOperation','Termination'};

%% Train the analysis LSUN to compact the energy into nCoefs coefficients
analysisnet = dlnetwork(fcn_createlsunlgraph2d([],args{:},'Mode','Analyzer'));
x = dlarray(img,'SSCB');
if canUseGPU
    x = gpuArray(x);
end
avg = [];
avgSq = [];
for iIter = 1:nIters
    [grad,loss] = dlfeval(@modelGradients_,analysisnet,x,nCoefs);
    [analysisnet,avg,avgSq] = adamupdate(analysisnet,grad,avg,avgSq,iIter,learnRate);
end
fprintf('Loss: %g\n',loss)
synthesisnet = dlnetwork(fcn_cpparamsana2syn(...
    fcn_createlsunlgraph2d([],args{:},'Mode','Synthesizer'),...
    layerGraph(analysisnet)));

%% Atomic images at the blocks
s = cell(1,2);
[s{:}] = analysisnet.predict(x); % {AC, DC} coefficients
szAtom = stride.*ovlpFactor;
labels = 'AB';
hfig = figure('Color','w','Position',[100 100 1200 420]);
tl = tiledlayout(hfig,1,1+size(blocks,1),'TileSpacing','compact','Padding','compact');
ax = nexttile(tl);
imshow(img)
hold(ax,'on')
for iBlk = 1:size(blocks,1)
    pos = (blocks(iBlk,:)-(ovlpFactor+1)/2).*stride; % Top-left of the support
    rectangle(ax,'Position',[pos(2)+0.5 pos(1)+0.5 szAtom(2) szAtom(1)],...
        'EdgeColor','r','LineWidth',1.5)
    text(ax,pos(2)+szAtom(2)+3,pos(1)+szAtom(1)/2,labels(iBlk),...
        'Color','r','FontWeight','bold','FontSize',14)
end
title(ax,'Input image','FontWeight','normal')
for iBlk = 1:size(blocks,1)
    by = blocks(iBlk,1);
    bx = blocks(iBlk,2);
    pos = (blocks(iBlk,:)-(ovlpFactor+1)/2).*stride;
    atoms = zeros([szAtom nChs]);
    for iCh = 1:nChs
        coefs = cellfun(@(c) zeros(size(c),'like',c),s,'UniformOutput',false);
        if iCh == 1 % DC channel
            coefs{2}(by,bx,1) = 1;
        else % AC channels
            coefs{1}(by,bx,iCh-1) = 1;
        end
        atom = gather(extractdata(synthesisnet.predict(coefs{:})));
        atoms(:,:,iCh) = atom(pos(1)+(1:szAtom(1)),pos(2)+(1:szAtom(2)));
    end
    vmax = max(abs(atoms(:)));
    tlAtoms = tiledlayout(tl,stride(1),stride(2),'TileSpacing','tight');
    tlAtoms.Layout.Tile = 1+iBlk;
    for iCh = 1:nChs
        nexttile(tlAtoms)
        imshow(atoms(:,:,iCh),[-vmax vmax],'InitialMagnification','fit')
    end
    title(tlAtoms,"Atomic images at " + labels(iBlk))
end
exportgraphics(hfig,fullfile(imgdir_,'lsun_atoms.png'),'Resolution',100)

%% Loss: energy outside the first nCoefs coefficients
function [grad,loss] = modelGradients_(net,x,nCoefs)
[ac,dc] = forward(net,x);
energy = sum(dc.^2,'all') + sum(ac(:,:,1:nCoefs-1,:).^2,'all');
loss = (sum(x.^2,'all') - energy)/numel(x);
grad = dlgradient(loss,net.Learnables);
loss = double(gather(extractdata(loss)));
end

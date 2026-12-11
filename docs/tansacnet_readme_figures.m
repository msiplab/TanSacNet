%TANSACNET_README_FIGURES Generate the figures of README.md
%
% This script simulates the flow past a cylinder by the lattice Boltzmann
% method, trains an LSUN on the vorticity snapshots so that the energy is
% compacted into a few coefficients, and saves the atomic images at two
% locations to docs/images/lsun_atoms.png. It takes about 10 minutes with
% a GPU. Run it from any folder:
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

%% Flow past a cylinder by the D2Q9 lattice Boltzmann method (BGK)
ny = 128; nx = 256;     % Grid size
radius = 8;             % Radius of the cylinder
cy = ny/2+1; cx = 48;   % Center of the cylinder
uin = 0.08;             % Inlet velocity
reynolds = 120;         % Reynolds number
tau = 3*uin*2*radius/reynolds+0.5; % Relaxation time
nSteps = 30000;         % Number of time steps
nStart = 20000;         % Time step to start the snapshots
nSkip = 50;             % Interval of the snapshots
w = single([4/9 1/9 1/9 1/9 1/9 1/36 1/36 1/36 1/36]);
ex = [0 1 0 -1 0 1 -1 -1 1];
ey = [0 0 1 0 -1 1 1 -1 -1];
opp = [1 4 5 2 3 8 9 6 7]; % Opposite directions
[X,Y] = meshgrid(1:nx,1:ny);
solid = (X-cx).^2+(Y-cy).^2 <= radius^2;
f = zeros(ny,nx,9,'single');
if canUseGPU
    f = gpuArray(f);
    solid = gpuArray(solid);
end
feq_ = @(rho,ux,uy,i) w(i)*rho.*(1+3*(ex(i)*ux+ey(i)*uy) ...
    +4.5*(ex(i)*ux+ey(i)*uy).^2-1.5*(ux.^2+uy.^2));
rho = ones(ny,nx,'like',f);
ux = uin*(1+0.01*sin(2*pi*(Y-1)/ny)).*rho; % Small perturbation
uy = zeros(ny,nx,'like',f);
for i = 1:9
    f(:,:,i) = feq_(rho,ux,uy,i);
end
snapshots = zeros(ny,nx,1,0,'single');
for iStep = 1:nSteps
    rho = sum(f,3);
    ux = sum(f.*reshape(ex,1,1,9),3)./rho;
    uy = sum(f.*reshape(ey,1,1,9),3)./rho;
    ux(:,1) = uin; uy(:,1) = 0; rho(:,1) = 1; % Inlet
    fout = f;
    for i = 1:9
        feq = feq_(rho,ux,uy,i);
        fi = f(:,:,i) - (f(:,:,i)-feq)/tau; % Collision
        fi(:,1) = feq(:,1);
        fb = f(:,:,opp(i));
        fi(solid) = fb(solid); % Bounce-back on the cylinder
        fout(:,:,i) = fi;
    end
    for i = 1:9
        f(:,:,i) = circshift(fout(:,:,i),[ey(i) ex(i)]); % Streaming
    end
    f(:,end,:) = f(:,end-1,:); % Outlet
    if iStep > nStart && mod(iStep,nSkip) == 0
        [duydx,~] = gradient(gather(uy));
        [~,duxdy] = gradient(gather(ux));
        vorticity = duydx - duxdy;
        vorticity(gather(solid)) = 0;
        snapshots = cat(4,snapshots,vorticity);
    end
end
snapshots = snapshots/max(abs(snapshots(:)));
nSnapshots = size(snapshots,4);

%% Parameters of LSUN
stride = [4 4];      % Stride
ovlpFactor = [3 3];  % Overlapping factor
nChs = prod(stride); % Number of channels
nCoefs = 4;          % Number of coefficients kept (DC and nCoefs-1 AC)
nEpochs = 100;       % Number of epochs
miniBatchSize = 16;  % Mini-batch size
learnRate = 1000;    % Learning rate of SGDM (the loss is small per pixel)
momentum = 0.9;      % Momentum of SGDM
blocks = [17 20; 17 52]; % Blocks to show [row col]: near and far wake
args = {'InputSize',[ny nx],'Stride',stride,...
    'OverlappingFactor',ovlpFactor,'NumberOfLevels',1,...
    'NumberOfVanishingMoments',true,'BoundaryOperation','Termination'};

%% Train the analysis LSUN to compact the energy into nCoefs coefficients
% The angles start from zero. SGDM is used instead of Adam so that the
% atoms stay smooth in the directions that the loss does not constrain.
rng(0)
analysisnet = dlnetwork(fcn_createlsunlgraph2d([],args{:},'Mode','Analyzer'));
if canUseGPU
    snapshots = gpuArray(snapshots);
end
velocity = [];
for iEpoch = 1:nEpochs
    idx = randperm(nSnapshots);
    for iBatch = 1:miniBatchSize:nSnapshots-miniBatchSize+1
        x = dlarray(snapshots(:,:,:,idx(iBatch:iBatch+miniBatchSize-1)),'SSCB');
        [grad,loss] = dlfeval(@modelGradients_,analysisnet,x,nCoefs);
        [analysisnet,velocity] = sgdmupdate(analysisnet,grad,velocity,learnRate,momentum);
    end
end
fprintf('Loss: %g\n',loss)
synthesisnet = dlnetwork(fcn_cpparamsana2syn(...
    fcn_createlsunlgraph2d([],args{:},'Mode','Synthesizer'),...
    layerGraph(analysisnet)));
img = gather(snapshots(:,:,:,end)); % Snapshot to show

%% Atomic images at the blocks
s = cell(1,2);
[s{:}] = analysisnet.predict(dlarray(img,'SSCB')); % {AC, DC} coefficients
szAtom = stride.*ovlpFactor;
labels = 'AB';
hfig = figure('Color','w','Position',[100 100 1000 760]);
tl = tiledlayout(hfig,2,2,'TileSpacing','compact','Padding','compact');
ax = nexttile(tl,[1 2]);
imagesc(ax,img)
axis(ax,'image','off')
clim(ax,[-1 1]*0.3)
colormap(ax,interp1([0 0.5 1],[0.23 0.30 0.75; 1 1 1; 0.70 0.02 0.15],...
    linspace(0,1,256))) % Blue-white-red
hold(ax,'on')
for iBlk = 1:size(blocks,1)
    pos = (blocks(iBlk,:)-(ovlpFactor+1)/2).*stride; % Top-left of the support
    rectangle(ax,'Position',[pos(2)+0.5 pos(1)+0.5 szAtom(2) szAtom(1)],...
        'EdgeColor','k','LineWidth',1.5)
    text(ax,pos(2)+szAtom(2)/2,pos(1)-6,labels(iBlk),'Color','k',...
        'FontWeight','bold','FontSize',14,'HorizontalAlignment','center')
end
title(ax,'Vorticity of the flow past a cylinder (lattice Boltzmann)',...
    'FontWeight','normal')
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
    tlAtoms.Layout.Tile = 2+iBlk;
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

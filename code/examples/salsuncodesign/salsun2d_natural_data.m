function [u,names] = salsun2d_natural_data(folder,options)
%SALSUN2D_NATURAL_DATA Natural images of a folder as an H x W x N stack
%
%   [u,names] = salsun2d_natural_data(folder) reads every .jpg, .png and
%   .tif image of folder (sorted by name), converts it to gray scale in
%   [0, 1], crops the central Size (default [300 300]) and subtracts Offset
%   (default 0.5, so that the block coefficients stay within the range of
%   the U250 kernel). u is single, Size(1) x Size(2) x N; names lists the
%   files. Images smaller than Size are skipped.
%
%   With the BSDS500 images (481 x 321 or 321 x 481), e.g.
%     u = salsun2d_natural_data('.../BSR/BSDS500/data/images/train');
%   gives the training data of train_salsun2d_variants (TrainingData) and
%   train_salsun2d_lsun, and the test folder gives held-out images for
%   evaluate_salsun2d_baselines.
%
% Requirements: MATLAB R2026b, Image Processing Toolbox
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
    folder {mustBeTextScalar}
    options.Size (1,2) double {mustBeInteger,mustBePositive} = [300 300]
    options.Offset (1,1) double = 0.5
end
files = [dir(fullfile(folder,'*.jpg')); dir(fullfile(folder,'*.png')); dir(fullfile(folder,'*.tif'))];
[~,order] = sort({files.name});
files = files(order);
n = options.Size;
u = zeros(n(1),n(2),numel(files),'single');
keep = false(numel(files),1);
for i = 1:numel(files)
    x = im2double(imread(fullfile(files(i).folder,files(i).name)));
    if size(x,3) == 3
        x = rgb2gray(x);
    end
    if any(size(x,[1 2]) < n)
        continue
    end
    r0 = floor((size(x,1)-n(1))/2);
    c0 = floor((size(x,2)-n(2))/2);
    u(:,:,i) = single(x(r0+(1:n(1)),c0+(1:n(2))) - options.Offset);
    keep(i) = true;
end
u = u(:,:,keep);
names = {files(keep).name};
assert(~isempty(names),'salsun2d_natural_data:empty','No image of at least %d x %d in %s.',n(1),n(2),folder)
end

classdef salsunInvariantAngleLayer < tansacnet.salsun.salsunConstantAngleLayer
    %SALSUNINVARIANTANGLELAYER Learnable angles shared by every block (LPPUFB)
    %
    %   The constant angle layer of fcn_createconstestimatorlgraph with one
    %   set of learnable angles for all blocks instead of one per block, so
    %   that the network with this estimator is a 2-D nonseparable
    %   linear-phase paraunitary filter bank (LPPUFB, type-I NSOLT) with
    %   learned angles (the shared-angle baseline of
    %   evaluate_salsun2d_baselines), not an LSUN. Used by salsun2d_invariant_estimator.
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
    methods
        function layer = salsunInvariantAngleLayer(varargin)
            layer = layer@tansacnet.salsun.salsunConstantAngleLayer(varargin{:});
            layer.Angles = zeros(layer.NumberOfAngles,1);
            layer.Description = "Angles shared by every block (LPPUFB) #angles = " ...
                + (layer.NumberOfAngles+layer.NumberOfZeroPadAngles) ...
                + " (learnable " + layer.NumberOfAngles ...
                + ", zero-padded " + layer.NumberOfZeroPadAngles + ")";
        end

        function Theta = predict(layer, X)
            nBlocks = prod(layer.NumberOfBlocks);
            nSamples = numel(X)/(size(X,1)*nBlocks);
            if nSamples ~= fix(nSamples)
                error('SaLsunLayer:InvalidNumberOfBlocks',...
                    'The input does not have %d blocks per sample.',nBlocks)
            end
            angles = repmat(cast(layer.Angles,'like',X),1,nBlocks,nSamples);
            if layer.NumberOfZeroPadAngles > 0
                padZeros = zeros(layer.NumberOfZeroPadAngles,nBlocks,nSamples,'like',angles);
                Theta = cat(1,padZeros,angles);
            else
                Theta = angles;
            end
        end
    end
end

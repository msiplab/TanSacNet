classdef lsunMask2dLayer < nnet.layer.Layer
    %LSUNMASK2DLAYER Channel-wise mask of LSUN coefficients
    %
    %   Input and output: nRows x nCols x nChs x nSamples (SSCB)
    %
    %   The k-th channel is multiplied by Mask(k). A scalar Mask is
    %   applied to all the NumberOfChannels channels.
    %
    %   Moved from maskLayer in code/examples.
    %
    % Requirements: MATLAB R2022b
    %
    % Copyright (c) 2022, Shogo MURAMATSU
    %
    % All rights reserved.
    %
    % Contact address: Shogo MURAMATSU,
    %                Faculty of Engineering, Niigata University,
    %                8050 2-no-cho Ikarashi, Nishi-ku,
    %                Niigata, 950-2181, JAPAN
    %
    % http://msiplab.eng.niigata-u.ac.jp/

    properties
        NumberOfChannels
        Mask
    end

    methods
        function layer = lsunMask2dLayer(varargin)
            p = inputParser;
            addParameter(p,'Name','')
            addParameter(p,'NumberOfChannels',1)
            addParameter(p,'Mask',0)
            parse(p,varargin{:})

            layer.Name = p.Results.Name;
            layer.NumberOfChannels = p.Results.NumberOfChannels;
            mask_ = p.Results.Mask;
            layer.Mask = permute(mask_(:).*ones(layer.NumberOfChannels,1),[2 3 1]);
            layer.Description = "MASK for " + layer.NumberOfChannels + " channels";
        end

        function Z = predict(layer, X)
            Z = layer.Mask.*X;
        end
    end
end

classdef lsunMask1dLayer < nnet.layer.Layer
    %LSUNMASK1DLAYER Channel-wise mask of LSUN coefficients
    %
    %   Input and output: nChs x 1 x nBlks x nSamples
    %
    %   The k-th channel is multiplied by Mask(k). A scalar Mask is
    %   applied to all the channels.
    %
    %   Moved from mask1dLayer in code/examples.
    %
    % Requirements: MATLAB R2022b
    %
    % Copyright (c) 2023, Shogo MURAMATSU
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
        function layer = lsunMask1dLayer(varargin)
            p = inputParser;
            addParameter(p,'Name','')
            addParameter(p,'NumberOfChannels',1)
            addParameter(p,'Mask',0)
            parse(p,varargin{:})

            layer.Name = p.Results.Name;
            layer.NumberOfChannels = p.Results.NumberOfChannels;
            mask_ = p.Results.Mask;
            layer.Mask = mask_(:);
            layer.Description = "MASK for " + layer.NumberOfChannels + " channels";
        end

        function Z = predict(layer, X)
            Z = layer.Mask.*X;
        end
    end
end

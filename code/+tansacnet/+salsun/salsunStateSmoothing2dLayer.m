classdef salsunStateSmoothing2dLayer < nnet.layer.Layer
    %SALSUNSTATESMOOTHING2DLAYER
    %
    %   Input  'in'  : nFeat x nRows x nCols x nSamples
    %   Output 'out' : nFeat x nRows x nCols x nSamples
    %
    %   Every feature is smoothed over the grid of blocks with a Gaussian
    %   window of standard deviation Sigma (in blocks), separably along
    %   the rows and the columns. At the boundary the window is cut and
    %   normalized again so that its weights sum to one (no values from
    %   the opposite side are used).
    %
    %   Sigma = 0 is the identity and Sigma = Inf the mean over all blocks
    %   of the image, so that Sigma moves the angles estimated from the
    %   smoothed state between per-block (adaptive) and per-image ones.
    %   The layer has no learnable parameters.
    %
    % Requirements: MATLAB R2022a
    %
    % Copyright (c) 2026, Motoyasu SUZUKI and Shogo MURAMATSU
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
        Sigma = 0
    end

    methods
        function layer = salsunStateSmoothing2dLayer(varargin)
            p = inputParser;
            addParameter(p,'Name','')
            addParameter(p,'Sigma',0,@(x) isnumeric(x) && isscalar(x) && x >= 0)
            parse(p,varargin{:})

            layer.Name = p.Results.Name;
            layer.Sigma = double(p.Results.Sigma);
            layer.Description = "SA-LSUN state smoothing (sigma = " + ...
                num2str(layer.Sigma) + " blocks)";
        end

        function Z = predict(layer, X)
            sigma = layer.Sigma;
            if sigma == 0
                Z = X;
                return
            end
            nRows = size(X,2);
            nCols = size(X,3);
            if isinf(sigma)
                Z = repmat(mean(X,[2 3]),1,nRows,nCols);
                return
            end
            % Rows: Z(:,r,c,n) = sum_r' Hr(r,r') X(:,r',c,n)
            sz = size(X,1:4);
            proto = zeros(1,1,'like',X);
            Hr = layer.window(nRows) + proto;
            Hc = layer.window(nCols) + proto;
            Y = reshape(permute(X,[2 1 3 4]),nRows,[]);
            Y = permute(reshape(Hr*Y,sz([2 1 3 4])),[2 1 3 4]);
            % Columns
            Y = reshape(permute(Y,[3 1 2 4]),nCols,[]);
            Z = permute(reshape(Hc*Y,sz([3 1 2 4])),[2 3 1 4]);
        end

        function H = window(layer,n)
            % n x n matrix of the Gaussian window cut at the boundary,
            % every row normalized to sum to one
            d = (1:n).' - (1:n);
            H = exp(-d.^2/(2*layer.Sigma^2));
            H = H./sum(H,2);
        end

    end

end

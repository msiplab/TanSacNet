classdef salsunStateSmoothing2dLayerTestCase < matlab.unittest.TestCase
    %SALSUNSTATESMOOTHING2DLAYERTESTCASE
    %
    %   Input  'in'  : nFeat x nRows x nCols x nSamples
    %   Output 'out' : nFeat x nRows x nCols x nSamples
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

    properties (TestParameter)
        sigma = {0.5, 1, 2.5}
    end

    methods (TestClassTeardown)

        function finalCheck(~)
            import tansacnet.salsun.*
            fprintf("\n --- Check layer for 2-D images (SA-LSUN) ---\n");
            layer = salsunStateSmoothing2dLayer('Name','Smooth','Sigma',1.5);
            checkLayer(layer,[5 4 6],'ObservationDimension',4)
        end

    end

    methods (Test)

        function testDefaultConstruction(testCase)
            import tansacnet.salsun.*
            layer = salsunStateSmoothing2dLayer('Name','Smooth');
            testCase.verifyEqual(layer.Name,'Smooth');
            testCase.verifyEqual(layer.Sigma,0);
        end

        function testInvalidSigma(testCase)
            import tansacnet.salsun.*
            testCase.verifyError(@() salsunStateSmoothing2dLayer('Sigma',-1), ...
                'MATLAB:InputParser:ArgumentFailedValidation');
            testCase.verifyError(@() salsunStateSmoothing2dLayer('Sigma',[1 2]), ...
                'MATLAB:InputParser:ArgumentFailedValidation');
        end

        function testSigmaZeroIsIdentity(testCase)
            import tansacnet.salsun.*
            X = randn(5,6,7,3);
            layer = salsunStateSmoothing2dLayer('Sigma',0);
            testCase.verifyEqual(layer.predict(X),X);
        end

        function testSigmaInfIsImageMean(testCase)
            import tansacnet.salsun.*
            X = randn(5,6,7,3);
            layer = salsunStateSmoothing2dLayer('Sigma',Inf);
            Z = layer.predict(X);
            testCase.verifySize(Z,size(X));
            testCase.verifyEqual(Z,repmat(mean(X,[2 3]),1,6,7),'AbsTol',1e-12);
        end

        function testPredictMatchesReference(testCase,sigma)
            import tansacnet.salsun.*
            nFeat = 3;
            nRows = 5;
            nCols = 7;
            nSamples = 2;
            X = randn(nFeat,nRows,nCols,nSamples);
            layer = salsunStateSmoothing2dLayer('Sigma',sigma);
            actualZ = layer.predict(X);

            % 2-D Gaussian window cut at the boundary and normalized again
            expctdZ = zeros(size(X));
            [cc,rr] = meshgrid(1:nCols,1:nRows);
            for r = 1:nRows
                for c = 1:nCols
                    w = exp(-((rr-r).^2+(cc-c).^2)/(2*sigma^2));
                    w = reshape(w/sum(w,'all'),1,nRows,nCols);
                    expctdZ(:,r,c,:) = sum(w.*X,[2 3]);
                end
            end
            testCase.verifyEqual(actualZ,expctdZ,'AbsTol',1e-12);
        end

        function testConstantIsPreserved(testCase,sigma)
            import tansacnet.salsun.*
            X = repmat(randn(4,1,1,2),1,6,5);
            layer = salsunStateSmoothing2dLayer('Sigma',sigma);
            testCase.verifyEqual(layer.predict(X),X,'AbsTol',1e-12);
        end

        function testLargeSigmaApproachesMean(testCase)
            import tansacnet.salsun.*
            X = randn(3,4,5,2);
            layer = salsunStateSmoothing2dLayer('Sigma',1e4);
            testCase.verifyEqual(layer.predict(X),repmat(mean(X,[2 3]),1,4,5), ...
                'AbsTol',1e-6);
        end

        function testSingleDlarray(testCase,sigma)
            import tansacnet.salsun.*
            X = randn(3,4,5,2,'single');
            layer = salsunStateSmoothing2dLayer('Sigma',sigma);
            Z = layer.predict(dlarray(X));
            testCase.verifyClass(extractdata(Z),'single');
            testCase.verifyEqual(extractdata(Z),single(layer.predict(double(X))), ...
                'AbsTol',single(1e-5));
        end

        function testGradientCorrectnessByFiniteDifference(testCase,sigma)
            import tansacnet.salsun.*
            X0 = randn(2,3,4,2);
            layer = salsunStateSmoothing2dLayer('Sigma',sigma);
            dLdX = extractdata(dlfeval(@localModelGradient,layer,dlarray(X0)));
            h = 1e-6;
            numGrad = zeros(size(X0));
            for idx = 1:numel(X0)
                Xp = X0; Xp(idx) = Xp(idx) + h;
                Xm = X0; Xm(idx) = Xm(idx) - h;
                numGrad(idx) = (sum(layer.predict(Xp).^3,'all') - ...
                    sum(layer.predict(Xm).^3,'all'))/(2*h);
            end
            testCase.verifyEqual(dLdX,numGrad,'AbsTol',1e-6);
        end

    end

end

function dLdX = localModelGradient(layer,X)
Z = layer.predict(X);
loss = sum(Z.^3,'all');
dLdX = dlgradient(loss,X);
end

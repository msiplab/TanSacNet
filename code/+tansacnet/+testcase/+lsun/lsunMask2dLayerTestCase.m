classdef lsunMask2dLayerTestCase < matlab.unittest.TestCase
    %LSUNMASK2DLAYERTESTCASE
    %
    %   Input and output: nRows x nCols x nChs x nSamples (SSCB)
    %
    % Requirements: MATLAB R2022b
    %
    % Copyright (c) 2026, Shogo MURAMATSU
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
        nchs = { 1, 3, 15 };
        datatype = { 'single', 'double' };
        height = struct('small', 4,'large', 16);
        width = struct('small', 4,'large', 16);
        batch = { 1, 8 };
    end

    methods (TestClassTeardown)
        function finalCheck(~)
            import tansacnet.lsun.*
            layer = lsunMask2dLayer('NumberOfChannels',15,...
                'Mask',[1 0 1 0 1 0 1 0 1 0 1 0 1 0 1]);
            fprintf("\n --- Check layer for 2-D images ---\n");
            checkLayer(layer,[24 24 15],'ObservationDimension',4)
        end
    end

    methods (Test)

        function testConstructor(testCase)
            % Expected values
            expctdName = 'AcMask';
            expctdDescription = "MASK for 1 channels";
            expctdMask = 0;

            % Instantiation of target class
            import tansacnet.lsun.*
            layer = lsunMask2dLayer('Name',expctdName);

            % Evaluation
            testCase.verifyEqual(layer.Name,expctdName);
            testCase.verifyEqual(layer.Description,expctdDescription);
            testCase.verifyEqual(layer.NumberOfChannels,1);
            testCase.verifyEqual(layer.Mask,expctdMask);
        end

        function testConstructorWithMask(testCase,nchs)
            % Expected values
            mask = double(mod(1:nchs,2));
            expctdMask = reshape(mask,1,1,nchs);
            expctdDescription = "MASK for " + nchs + " channels";

            % Instantiation of target class
            import tansacnet.lsun.*
            layer = lsunMask2dLayer('NumberOfChannels',nchs,'Mask',mask);

            % Evaluation
            testCase.verifyEqual(layer.Mask,expctdMask);
            testCase.verifyEqual(layer.Description,expctdDescription);
        end

        function testPredict(testCase,nchs,height,width,batch,datatype)
            % Parameters
            X = rand(height,width,nchs,batch,datatype);
            mask = double(mod(1:nchs,2));

            % Expected values
            expctdZ = X;
            expctdZ(:,:,mask==0,:) = 0;

            % Instantiation of target class
            import tansacnet.lsun.*
            layer = lsunMask2dLayer('NumberOfChannels',nchs,'Mask',mask);

            % Actual values
            actualZ = layer.predict(X);

            % Evaluation
            testCase.verifyInstanceOf(actualZ,datatype);
            testCase.verifyEqual(actualZ,expctdZ);
        end

        function testPredictScalarMask(testCase,nchs,datatype)
            % Parameters
            X = rand(4,4,nchs,2,datatype);

            % Instantiation of target class
            import tansacnet.lsun.*
            layer0 = lsunMask2dLayer('NumberOfChannels',nchs,'Mask',0);
            layer1 = lsunMask2dLayer('NumberOfChannels',nchs,'Mask',1);

            % Evaluation
            testCase.verifyEqual(layer0.predict(X),zeros(size(X),datatype));
            testCase.verifyEqual(layer1.predict(X),X);
        end

    end
end

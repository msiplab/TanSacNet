classdef Salsun2dInferFastTestCase < matlab.unittest.TestCase
    %SALSUN2DINFERFASTTESTCASE Test case for salsun2d_infer_fast
    %
    % Compares salsun2d_infer_fast on the CPU and on a GPU with the
    % reference implementation salsun2d_infer, for networks with randomly
    % perturbed parameters (see salsun2d_create_test_network), the default
    % angle estimator and the estimator of the FPGA design (layer
    % standardization, no layer normalization in the residual blocks, tanh,
    % asin(tanh) output). In double precision the implementations must
    % agree up to rounding (1e-9), which separates implementation errors
    % from the growth of single-precision rounding errors with the mask.
    % On a GPU, salsun2d_infer_fast runs salsun2d_infer_gpu. Also tests the
    % fused GPU kernel of the rotations, salsun2d_givens_gpu, against
    % explicit rotation matrices. With the boundary operation
    % 'Termination', which only the GPU path takes, the GPU path is
    % compared with salsun2d_infer directly.
    %
    % The GPU tests are skipped (assumption failure) without a supported
    % GPU.
    %
    % Requirements: MATLAB R2026b, Deep Learning Toolbox, Parallel
    % Computing Toolbox (GPU tests)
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

    properties (TestParameter)
        inputSize = {[32 32],[24 40]};
        estimator = struct( ...
            'default',{{}}, ...
            'fpga',{{'StandardizationScope','layer','ResidualLayerNorm',false, ...
            'Activation','tanh','OutputMapping','asintanh'}});
        estimatorTerm = struct( ...
            'layer',{{'StandardizationScope','layer'}}, ...
            'fpga',{{'StandardizationScope','layer','ResidualLayerNorm',false, ...
            'Activation','tanh','OutputMapping','asintanh'}});
        rotMode = {'V0','Stage28','Stage7'};
        transposed = {false,true};
    end

    methods (TestClassSetup)
        function addPaths(testCase)
            import matlab.unittest.fixtures.PathFixture
            here = fileparts(mfilename('fullpath'));
            testCase.applyFixture(PathFixture(fullfile(here,'..','..')));      % +tansacnet
            testCase.applyFixture(PathFixture(fullfile(here,'..','salsun')));  % maskLayer
        end
    end

    methods (Static, Access = private)
        function params = createParams(inputSize,estimator,withMask,seed,boundary)
            if nargin < 5
                boundary = 'Circular';
            end
            rng(seed)
            coefMask = [];
            if withMask
                coefMask = reshape([ones(2,1); zeros(14,1)],2,[]).';
                coefMask = coefMask(:);
            end
            net = salsun2d_create_test_network(inputSize,coefMask, ...
                BoundaryOperation=boundary,EstimatorOptions=estimator);
            params = salsun2d_extract_params(net);
        end

        function s = toGpu(s)
            % Move the numeric arrays of a parameter structure to the GPU
            if isstruct(s)
                for k = 1:numel(s)
                    f = fieldnames(s);
                    for j = 1:numel(f)
                        s(k).(f{j}) = Salsun2dInferFastTestCase.toGpu(s(k).(f{j}));
                    end
                end
            elseif isfloat(s) && numel(s) > 1
                s = gpuArray(s);
            end
        end

        function Y = rotateByMatrices(Y,theta,musW,musU,mode,transposed)
            % Reference of salsun2d_givens_gpu with explicit 8 x 8 matrices
            pairs = nchoosek(1:8,2);            % (1,2),(1,3),...,(7,8)
            switch mode
                case 'V0'
                    halves = {1:8, 9:16};
                    angles = {1:28, 29:56};
                    mus = {musW, musU};
                case 'Stage28'
                    halves = {9:16}; angles = {1:28}; mus = {musU};
                case 'Stage7'
                    halves = {9:16}; angles = {1:7}; mus = {musU};
            end
            for b = 1:size(Y,2)
                for h = 1:numel(halves)
                    G = eye(8);
                    for k = 1:numel(angles{h})
                        t = theta(angles{h}(k),b);
                        R = eye(8);
                        i = pairs(k,1); j = pairs(k,2);
                        R([i j],[i j]) = [cos(t) -sin(t); sin(t) cos(t)];
                        G = R*G;
                    end
                    A = diag(mus{h})*G;
                    if transposed
                        A = A.';
                    end
                    Y(halves{h},b) = A*Y(halves{h},b);
                end
            end
        end
    end

    methods (Test)

        function testCpuMatchesReferenceInDouble(testCase,inputSize,estimator)

            params = salsun2d_cast_params( ...
                testCase.createParams(inputSize,estimator,true,11),'double');
            rng(12)
            x = rand(inputSize);

            % Expected values
            yExpctd = salsun2d_infer(x,params);

            % Actual values
            yActual = salsun2d_infer_fast(x,params,[],[]);

            % Evaluation
            testCase.verifyEqual(yActual,yExpctd,'AbsTol',1e-9);
        end

        function testGpuMatchesCpuInDouble(testCase,inputSize,estimator)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            params = salsun2d_cast_params( ...
                testCase.createParams(inputSize,estimator,true,21),'double');
            paramsGpu = testCase.toGpu(params);
            rng(22)
            x = rand(inputSize);

            % Statistics measured on the frame itself
            [yExpctd,s1Expctd,s2Expctd,muExpctd,sgExpctd] = ...
                salsun2d_infer_fast(x,params,[],[]);
            [yActual,s1Actual,s2Actual,muActual,sgActual] = ...
                salsun2d_infer_fast(gpuArray(x),paramsGpu,[],[]);
            testCase.verifyClass(yActual,'gpuArray');
            testCase.verifyEqual(gather(yActual),yExpctd,'AbsTol',1e-9);
            testCase.verifyEqual(gather(s1Actual),s1Expctd,'AbsTol',1e-9);
            testCase.verifyEqual(gather(s2Actual),s2Expctd,'AbsTol',1e-9);
            testCase.verifyEqual(gather(muActual),muExpctd,'AbsTol',1e-9);
            testCase.verifyEqual(gather(sgActual),sgExpctd,'AbsTol',1e-9);

            % Given statistics (as in a stream)
            mu = muExpctd + 0.01*randn(size(muExpctd));
            sigma = sgExpctd.*(1 + 0.1*rand(size(sgExpctd)));
            yExpctd = salsun2d_infer_fast(x,params,mu,sigma);
            yActual = salsun2d_infer_fast(gpuArray(x),paramsGpu,gpuArray(mu),gpuArray(sigma));
            testCase.verifyEqual(gather(yActual),yExpctd,'AbsTol',1e-9);
        end

        function testGpuFrameSizesInTurn(testCase,estimator)
            % The neighbor indices kept per frame size must not leak
            % from one size to another

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            sizes = {[32 32],[24 40],[32 32],[40 24],[24 40]};
            for k = 1:numel(sizes)
                params = salsun2d_cast_params( ...
                    testCase.createParams(sizes{k},estimator,true,70+k),'double');
                rng(80+k)
                x = rand(sizes{k});
                yExpctd = salsun2d_infer_fast(x,params,[],[]);
                yActual = salsun2d_infer_fast(gpuArray(x),testCase.toGpu(params),[],[]);
                testCase.verifyEqual(gather(yActual),yExpctd,'AbsTol',1e-9, ...
                    sprintf('Frame %d (%d x %d)',k,sizes{k}));
            end
        end

        function testGpuSingleCloseToDouble(testCase,inputSize,estimator)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            params = testCase.createParams(inputSize,estimator,true,31);
            rng(32)
            x = rand(inputSize,'single');

            % Expected values
            yDouble = salsun2d_infer(double(x),salsun2d_cast_params(params,'double'));
            yCpu = salsun2d_infer_fast(x,params,[],[]);

            % Actual values
            yGpu = gather(salsun2d_infer_fast(gpuArray(x),testCase.toGpu(params),[],[]));

            % Evaluation
            testCase.verifyClass(yGpu,'single');
            errCpu = max(abs(double(yCpu(:)) - yDouble(:)));
            errGpu = max(abs(double(yGpu(:)) - yDouble(:)));
            testCase.verifyLessThanOrEqual(errGpu,2*errCpu + 1e-6, ...
                sprintf('Error from double: GPU %g, CPU %g',errGpu,errCpu));
        end

        function testGpuPerfectReconstruction(testCase,inputSize,estimator)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            params = testCase.createParams(inputSize,estimator,false,41);
            rng(42)
            x = rand(inputSize,'single');

            % Actual values
            y = gather(salsun2d_infer_fast(gpuArray(x),testCase.toGpu(params),[],[]));

            % Evaluation
            testCase.verifyEqual(y,x,'AbsTol',single(1e-4), ...
                'The unmasked transform must reconstruct its input.');
        end

        function testGpuTerminationMatchesReferenceInDouble(testCase,inputSize,estimatorTerm)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            params = salsun2d_cast_params( ...
                testCase.createParams(inputSize,estimatorTerm,true,51,'Termination'),'double');
            testCase.assertEqual(params.BoundaryOperation,'Termination');
            rng(52)
            x = rand(inputSize);

            % Expected values: the reconstruction and the sums of the
            % estimator inputs (zero at the terminated blocks)
            [yExpctd,~,~,stageInputs] = salsun2d_infer(x,params);
            ests = [{params.V0.Estimator}, arrayfun(@(s) s.Estimator,params.Stages(:).','UniformOutput',false)];
            s1Expctd = zeros(16,numel(ests));
            s2Expctd = zeros(16,numel(ests));
            for k = 1:numel(ests)
                ch = ests{k}.Channels;
                s1Expctd(ch,k) = sum(stageInputs{k}(ch,:),2);
                s2Expctd(ch,k) = sum(stageInputs{k}(ch,:).^2,2);
            end

            % Actual values
            [yActual,s1Actual,s2Actual] = ...
                salsun2d_infer_fast(gpuArray(x),testCase.toGpu(params),[],[]);

            % Evaluation
            testCase.verifyClass(yActual,'gpuArray');
            testCase.verifyEqual(gather(yActual),yExpctd,'AbsTol',1e-9);
            testCase.verifyEqual(gather(s1Actual),s1Expctd,'AbsTol',1e-9);
            testCase.verifyEqual(gather(s2Actual),s2Expctd,'AbsTol',1e-9);
        end

        function testGpuTerminationDiffersFromCircular(testCase)
            % The same parameters with circular boundaries give another
            % result: the termination is not ignored

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            est = {'StandardizationScope','layer'};
            params = salsun2d_cast_params( ...
                testCase.createParams([32 32],est,true,53,'Termination'),'double');
            paramsC = salsun2d_cast_params( ...
                testCase.createParams([32 32],est,true,53,'Circular'),'double');
            rng(54)
            x = rand(32);

            % Actual values
            y = gather(salsun2d_infer_fast(gpuArray(x),testCase.toGpu(params),[],[]));
            yC = gather(salsun2d_infer_fast(gpuArray(x),testCase.toGpu(paramsC),[],[]));

            % Evaluation
            testCase.verifyGreaterThan(max(abs(y(:)-yC(:))),1e-3);
        end

        function testGpuTerminationSingleCloseToDouble(testCase,inputSize,estimatorTerm)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            params = testCase.createParams(inputSize,estimatorTerm,true,55,'Termination');
            rng(56)
            x = rand(inputSize,'single');

            % Expected values
            yDouble = salsun2d_infer(double(x),salsun2d_cast_params(params,'double'));
            ySingle = salsun2d_infer(x,params);

            % Actual values
            yGpu = gather(salsun2d_infer_fast(gpuArray(x),testCase.toGpu(params),[],[]));

            % Evaluation
            testCase.verifyClass(yGpu,'single');
            errRef = max(abs(double(ySingle(:)) - yDouble(:)));
            errGpu = max(abs(double(yGpu(:)) - yDouble(:)));
            testCase.verifyLessThanOrEqual(errGpu,2*errRef + 1e-6, ...
                sprintf('Error from double: GPU %g, reference %g',errGpu,errRef));
        end

        function testGpuTerminationPerfectReconstruction(testCase,inputSize,estimatorTerm)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            params = testCase.createParams(inputSize,estimatorTerm,false,57,'Termination');
            rng(58)
            x = rand(inputSize,'single');

            % Actual values
            y = gather(salsun2d_infer_fast(gpuArray(x),testCase.toGpu(params),[],[]));

            % Evaluation
            testCase.verifyEqual(y,x,'AbsTol',single(1e-4), ...
                'The unmasked transform must reconstruct its input.');
        end

        function testTerminationRefusedWhereUnsupported(testCase)
            % On the CPU, and on the GPU with statistics of the frame

            params = testCase.createParams([32 32],{'StandardizationScope','layer'},true,59,'Termination');
            x = rand(32,'single');
            testCase.verifyError(@() salsun2d_infer_fast(x,params,[],[]), ...
                'salsun2d_infer_fast:boundary');

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            paramsImage = testCase.createParams([32 32],{},true,60,'Termination');
            testCase.verifyError(@() salsun2d_infer_fast(gpuArray(x),testCase.toGpu(paramsImage),[],[]), ...
                'salsun2d_infer_gpu:scope');
        end

        function testGivensKernelMatchesMatrices(testCase,rotMode,transposed)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            rng(51)
            nB = 37;
            Y = randn(16,nB);
            theta = pi*(2*rand(56,nB) - 1);
            musW = sign(randn(8,1));
            musU = sign(randn(8,1));
            if ~strcmp(rotMode,'V0')
                musW = [];
            end

            % Expected values
            yExpctd = testCase.rotateByMatrices(Y,theta,musW,musU,rotMode,transposed);

            % Actual values (one row per block)
            yActual = salsun2d_givens_gpu(gpuArray(Y.'),gpuArray(theta.'),musW,musU,rotMode,transposed);

            % Evaluation
            testCase.verifyClass(yActual,'gpuArray');
            testCase.verifyEqual(gather(yActual).',yExpctd,'AbsTol',1e-12);
        end

        function testGivensKernelRoundTrip(testCase,rotMode)

            testCase.assumeTrue(canUseGPU,'No supported GPU');
            rng(61)
            nB = 1000;
            Y = gpuArray(randn(nB,16,'single'));
            theta = gpuArray(single(pi*(2*rand(nB,56) - 1)));
            musW = single(sign(randn(8,1)));
            musU = single(sign(randn(8,1)));

            % Actual values
            Z = salsun2d_givens_gpu(Y,theta,musW,musU,rotMode,false);
            yActual = salsun2d_givens_gpu(Z,theta,musW,musU,rotMode,true);

            % Evaluation
            testCase.verifyEqual(gather(yActual),gather(Y),'AbsTol',single(1e-5));
            testCase.verifyEqual(gather(vecnorm(Z,2,2)),gather(vecnorm(Y,2,2)),'RelTol',single(1e-5), ...
                'The rotations must preserve the norm of every block.');
        end

    end

end

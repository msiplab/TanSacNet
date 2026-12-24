classdef Salsun2dTrainTestCase < matlab.unittest.TestCase
    %SALSUN2DTRAINTESTCASE Test case for the options of train_salsun2d_lsun and train_salsun2d_variants
    %
    % Trains the baselines and a small SA-LSUN for a few epochs on small
    % synthetic images and checks the boundary operation of the trained
    % parameters, the validation (the parameters of the best epoch are
    % kept, the validation frames are not trained on) and the start of the
    % LSUN with angles per position from the shared angles of an LPPUFB.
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

    properties (Constant)
        ValidationFrames = [3 11 19]
    end

    properties
        Data
        Folder
    end

    properties (TestParameter)
        boundary = {'Circular','Termination'};
        angles = {'shared','position'};
    end

    methods (TestClassSetup)
        function setup(testCase)
            here = fileparts(mfilename('fullpath'));
            import matlab.unittest.fixtures.*
            testCase.applyFixture(PathFixture(here));
            testCase.applyFixture(PathFixture(fullfile(here,'..','..')));
            testCase.applyFixture(PathFixture(fullfile(here,'..','salsun')));
            testCase.Folder = testCase.applyFixture(TemporaryFolderFixture).Folder;
            rng(1)
            [h,v] = meshgrid(0:299);
            u = zeros(300,300,20,'single');
            for t = 1:20
                u(:,:,t) = 0.3*cos(2*pi*(h*rand/8 + v*rand/8) + 2*pi*rand);
            end
            testCase.Data = u;
        end
    end

    methods (Test)
        function testBoundaryAndBestEpoch(testCase,angles,boundary)

            out = fullfile(testCase.Folder,[angles boundary]);
            r = train_salsun2d_lsun(Angles=angles,MaxEpochs=2,TrainingData=testCase.Data, ...
                BoundaryOperation=boundary,ValidationFrames=testCase.ValidationFrames,OutputDir=out);
            R = load(fullfile(out,'none.mat'));

            testCase.verifyEqual(R.params.BoundaryOperation,boundary);
            testCase.verifyLessThan(r.MaxDiffDlnetwork,1e-5);
            val = R.validation;
            testCase.verifyEqual(val.Frames,testCase.ValidationFrames);
            testCase.verifyNumElements(val.Loss,3);
            [~,i] = min(val.Loss);
            testCase.verifyEqual(val.BestEpoch,i-1);

            % the saved parameters are those of the best epoch: the loss is
            % the energy lost by the mask, i.e. the squared error
            sse = 0;
            for t = testCase.ValidationFrames
                x = double(testCase.Data(:,:,t));
                sse = sse + sum((x - double(salsun2d_infer(single(x),R.params))).^2,'all');
            end
            testCase.verifyEqual(sse/numel(testCase.ValidationFrames),min(val.Loss),'RelTol',1e-3);
        end

        function testInitialAngles(testCase,boundary)
            % Before the training, the LSUN has the loss of the LPPUFB

            out = fullfile(testCase.Folder,['init' boundary]);
            args = {'MaxEpochs',1,'TrainingData',testCase.Data,'BoundaryOperation',boundary, ...
                'ValidationFrames',testCase.ValidationFrames};
            train_salsun2d_lsun(args{:},'OutputDir',[out 'S']);
            S = load(fullfile([out 'S'],'none.mat'));
            testCase.assertNotEqual(S.validation.BestEpoch,0);
            train_salsun2d_lsun(args{:},'Angles','position','OutputDir',[out 'P'], ...
                'InitialAnglesFile',fullfile([out 'S'],'none.mat'));
            P = load(fullfile([out 'P'],'none.mat'));

            testCase.verifyEqual(P.validation.Loss(1),min(S.validation.Loss),'RelTol',1e-5);
            testCase.verifyLessThanOrEqual(min(P.validation.Loss),min(S.validation.Loss)*(1+1e-5));
        end

        function testValidationFramesAreNotTrainedOn(testCase)
            % Other contents of the validation frames: the same training

            u2 = testCase.Data;
            u2(:,:,testCase.ValidationFrames) = 0.1*randn(300,300,3,'single');
            loss = cell(1,2);
            data = {testCase.Data,u2};
            for i = 1:2
                r = train_salsun2d_lsun(MaxEpochs=1,TrainingData=data{i}, ...
                    ValidationFrames=testCase.ValidationFrames, ...
                    OutputDir=fullfile(testCase.Folder,sprintf('val%d',i)));
                loss{i} = r.Loss;
            end
            testCase.verifyEqual(loss{1},loss{2},'RelTol',1e-6);
        end

        function testInvalidOptions(testCase)
            testCase.verifyError(@() train_salsun2d_lsun(MaxEpochs=1,TrainingData=testCase.Data, ...
                ValidationFrames=21,OutputDir=testCase.Folder),'train_salsun2d_variants:validation');
        end

        function testEstimatorWithDistillation(testCase,boundary)
            % SA-LSUN with validation and a teacher of the same boundary

            args = {'Variants',{'none'},'MaxEpochs',2,'MiniBatchSize',4,'Crop',[32 32], ...
                'TrainingData',testCase.Data(1:32,1:32,:),'NumResidualBlocks',1,'Width',1/3, ...
                'StandardizationScope','layer','ResidualLayerNorm',false,'Activation','tanh', ...
                'OutputMapping','asintanh','StatsModes',{'image'},'BoundaryOperation',boundary, ...
                'ValidationFrames',testCase.ValidationFrames};
            out = fullfile(testCase.Folder,['sa' boundary]);
            train_salsun2d_variants(args{:},'OutputDir',[out 'T']);
            r = train_salsun2d_variants(args{:},'OutputDir',out,'Seed',1, ...
                'TeacherFile',fullfile([out 'T'],'none.mat'));
            R = load(fullfile(out,'none.mat'));
            testCase.verifyEqual(R.params.BoundaryOperation,boundary);
            testCase.verifyLessThan(r.MaxDiffDlnetwork,1e-5);
            testCase.verifyNumElements(R.validation.Loss,3);
        end
    end
end

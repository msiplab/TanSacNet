classdef fcn_tvmindex2dTestCase < matlab.unittest.TestCase
    %FCN_TVMINDEX2DTESTCASE
    %
    % Requirements: MATLAB R2022a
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
        stride = { [2 2], [4 4], [2 4] };
        nLevels = { 1, 2 };
        phideg = { -60, 0, 30, 90 };
    end

    methods (Test)

        function testBlockDct(testCase,stride,nLevels)
            % The default LSUN is the block DCT: no direction, G ~ I
            import tansacnet.utility.*
            sz = 4*stride.^nLevels;
            f = testCase.lsunanalyzer(sz,stride,[1 1],nLevels,0);
            [w,~,lambda,G] = fcn_tvmindex2d(f,'InputSize',sz,...
                'Stride',stride,'NumberOfLevels',nLevels);
            for iLv = 1:nLevels
                testCase.verifySize(w{iLv},4*stride.^(nLevels-iLv))
                testCase.verifyEqual(mean(lambda{iLv},3),ones(size(w{iLv})),'AbsTol',1e-3)
                testCase.verifyEqual(G{iLv}(1,2,:),zeros(1,1,numel(w{iLv})),'AbsTol',1e-3)
                if stride(1)==stride(2)
                    testCase.verifyEqual(w{iLv},zeros(size(w{iLv})),'AbsTol',1e-3)
                end
            end
        end

        function testTrendVanishing(testCase,phideg)
            % Block transform with a TVM: a single atom responds to the
            % trend, and only across the direction phi
            import tansacnet.utility.*
            u = [-sind(phideg); cosd(phideg)];
            f = @(X) testCase.slopeanalyzer(X,4,u.',1);
            [w,phi,lambda] = fcn_tvmindex2d(f,'InputSize',[16 24],'Stride',[4 4]);
            testCase.verifyEqual(w{1},ones(4,6),'AbsTol',1e-6)
            testCase.verifyEqual(lambda{1}(:,:,1),zeros(4,6),'AbsTol',1e-6)
            err = mod(phi{1}-deg2rad(phideg)+pi/2,pi)-pi/2;
            testCase.verifyEqual(err,zeros(4,6),'AbsTol',1e-6)
        end

        function testVanishingInEveryDirection(testCase)
            import tansacnet.utility.*
            f = @(X) testCase.slopeanalyzer(X,4,[0 0],1);
            [w,~,lambda] = fcn_tvmindex2d(f,'InputSize',[16 16],'Stride',[4 4]);
            testCase.verifyEqual(w{1},zeros(4))
            testCase.verifyEqual(lambda{1},zeros(4,4,2),'AbsTol',1e-12)
        end

        function testNearlyVanishingInEveryDirection(testCase)
            % The small remaining response of a transform with approximate
            % two vanishing moments is anisotropic, but not a TVM
            import tansacnet.utility.*
            f = @(X) testCase.slopeanalyzer(X,4,diag([.1 .01]),1);
            [w,~,lambda] = fcn_tvmindex2d(f,'InputSize',[16 16],'Stride',[4 4]);
            testCase.verifyEqual(lambda{1}(:,:,2),.01*ones(4),'AbsTol',1e-6)
            testCase.verifyLessThanOrEqual(w{1},.01)
        end

        function testRotationAmongAcChannels(testCase)
            % G must not depend on the orthonormal basis of the AC atoms
            import tansacnet.utility.*
            A = [1 .3; -.2 .5; .4 .4];
            [Q,~] = qr(magic(3));
            [~,~,~,G1] = fcn_tvmindex2d(@(X) testCase.slopeanalyzer(X,4,A,1),...
                'InputSize',[16 16],'Stride',[4 4]);
            [~,~,~,G2] = fcn_tvmindex2d(@(X) testCase.slopeanalyzer(X,4,Q*A,1),...
                'InputSize',[16 16],'Stride',[4 4]);
            testCase.verifyEqual(G2{1},G1{1},'AbsTol',1e-10)
        end

        function testPlaneResponseOfLsun(testCase,stride,nLevels)
            % u.'*G*u must be the AC energy of the plane of gradient u
            % for an overlapping LSUN with random angles in every block
            import tansacnet.utility.*
            sz = 8*stride.^nLevels;
            f = testCase.lsunanalyzer(sz,stride,[3 3],nLevels,.5);
            [~,phi,lambda,G] = fcn_tvmindex2d(f,'InputSize',sz,...
                'Stride',stride,'NumberOfLevels',nLevels,'Margin',2);
            u = [cosd(25); sind(25)];
            [x,y] = meshgrid((1:sz(2))-(sz(2)+1)/2,(1:sz(1))-(sz(1)+1)/2);
            C = f(u(1)*x+u(2)*y);
            for iLv = 1:nLevels
                ref = prod(stride)^iLv*mean((stride.^2-1).*stride.^(2*(iLv-1)))/12;
                E = sum(C{iLv}.^2,3)/ref;
                isIn = ~isnan(phi{iLv});
                testCase.verifyEqual(nnz(isIn),prod(size(E)-4))
                g = reshape(G{iLv},4,[]);
                q = kron(u,u).'*g(:,isIn);
                testCase.verifyEqual(q(:),E(isIn),'AbsTol',1e-2,'RelTol',1e-2)
                % The response is the least in the direction phi
                l = lambda{iLv}(:,:,1);
                v = [cos(phi{iLv}(isIn)) sin(phi{iLv}(isIn))].';
                r = v(1,:).^2.*g(1,isIn)+2*v(1,:).*v(2,:).*g(2,isIn)+v(2,:).^2.*g(4,isIn);
                testCase.verifyEqual(r(:),l(isIn),'AbsTol',1e-6)
            end
        end

        function testNonlinearAnalyzer(testCase)
            import tansacnet.utility.*
            f = @(X) testCase.slopeanalyzer(X,4,eye(2),1).^3;
            testCase.verifyError(@() fcn_tvmindex2d(f,'InputSize',[16 16],...
                'Stride',[4 4]),'TvmIndex:NonlinearAnalyzer')
        end

        function testInvalidInputSize(testCase)
            import tansacnet.utility.*
            testCase.verifyError(@() fcn_tvmindex2d(@(X) X,'InputSize',[10 16],...
                'Stride',[4 4]),'TvmIndex:InvalidInputSize')
        end
    end

    methods (Static, Access = private)

        function C = slopeanalyzer(X,m,A,gain)
            % AC coefficients gain*A*(slopes of the plane fit of the block),
            % scaled as those of the block DCT
            t = (1:m)-(m+1)/2;
            nr = size(X,1)/m; nc = size(X,2)/m; ns = size(X,4);
            B = reshape(X,m,nr,m,nc,ns);
            s = m*sum(t.^2);
            gx = reshape(sum(sum(B.*reshape(t,1,1,m),1),3),nr,nc,1,ns)/s;
            gy = reshape(sum(sum(B.*reshape(t,m,1),1),3),nr,nc,1,ns)/s;
            C = zeros(nr,nc,size(A,1),ns);
            for k = 1:size(A,1)
                C(:,:,k,:) = gain*sqrt(s)*(A(k,1)*gx+A(k,2)*gy);
            end
        end

        function f = lsunanalyzer(sz,stride,ovlp,nLevels,sgm)
            import tansacnet.lsun.*
            rng(0)
            lg = fcn_createlsunlgraph2d([],'InputSize',sz,'Stride',stride,...
                'OverlappingFactor',ovlp,'NumberOfLevels',nLevels,...
                'NumberOfVanishingMoments',1,'Mode','Analyzer',...
                'Device','cpu','DType','double');
            for iLayer = 1:numel(lg.Layers)
                layer = lg.Layers(iLayer);
                if isprop(layer,'Angles') && sgm > 0
                    layer.Angles = layer.Angles + sgm*randn(size(layer.Angles));
                    lg = lg.replaceLayer(layer.Name,layer);
                end
            end
            net = dlnetwork(lg);
            names = compose('Lv%d_AcOut',1:nLevels);
            f = @analyze;
            function C = analyze(X)
                C = cell(1,nLevels);
                [C{:}] = predict(net,dlarray(X,'SSCB'),'Outputs',names);
                C = cellfun(@(c) double(extractdata(c)),C,'UniformOutput',false);
            end
        end
    end
end

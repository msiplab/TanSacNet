function Y = salsun2d_givens_gpu(Y,theta,musW,musU,mode,transposed)
%SALSUN2D_GIVENS_GPU Rotations of SA-LSUN for all blocks in one GPU kernel
%
%   Y = salsun2d_givens_gpu(Y,theta,musW,musU,mode,transposed) applies the
%   orthogonal transforms of one level of SA-LSUN with 4x4 blocks to the
%   coefficients Y (nB x 16 gpuArray, one row per block, the symmetric
%   half in columns 1-8 and the antisymmetric half in columns 9-16). The
%   Givens rotations G_1..G_n (pairs (1,2),(1,3),...,(7,8)) use the angles
%   of each block in the rows of theta (nB x n), and the multipliers musW and musU
%   (8 x 1, +1 or -1) scale the halves:
%
%     mode 'V0'      both halves: W = diag(musW)*G(theta(:,1:28)) and
%                    U = diag(musU)*G(theta(:,29:56)) (initial rotation)
%     mode 'Stage28' antisymmetric half only: U = diag(musU)*G(theta(:,1:28))
%     mode 'Stage7'  as 'Stage28' with the first 7 rotations only (the last
%                    stage, whose other angles are zero)
%
%   With transposed, the transposes are applied instead (synthesis): the
%   multipliers first, then the transposed rotations in reverse order.
%   The transforms act on the rows of Y: Y(b,:).' -> A*Y(b,:).'. One GPU
%   thread per block reads its 16 coefficients and its angles once and
%   writes the 16 results once (with one row per block, neighboring
%   threads access neighboring addresses); the columns untouched by the
%   mode pass through. Used by salsun2d_infer_gpu.
%
%   The rotations are unrolled by a script outside this repository; when
%   editing, keep the forward and inverse functions consistent
%   (Salsun2dInferFastTestCase checks them against explicit matrices).
%
% Requirements: MATLAB R2026b, Parallel Computing Toolbox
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
if size(Y,2) ~= 16
    error('salsun2d_givens_gpu:size','Y must have 16 columns (4x4 blocks)')
end
if isempty(musW)
    musW = ones(8,1,'like',Y);
end
idx = gpuArray.colon(1,size(Y,1)).';
switch [mode '_' char('0'+transposed)]
    case 'V0_0'
        [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = arrayfun(@fwdV0,idx);
    case 'V0_1'
        [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = arrayfun(@invV0,idx);
    case 'Stage28_0'
        [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = arrayfun(@fwdStage28,idx);
    case 'Stage28_1'
        [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = arrayfun(@invStage28,idx);
    case 'Stage7_0'
        [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = arrayfun(@fwdStage7,idx);
    case 'Stage7_1'
        [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = arrayfun(@invStage7,idx);
    otherwise
        error('salsun2d_givens_gpu:mode','mode must be ''V0'', ''Stage28'' or ''Stage7''')
end
Y = [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8];

    function [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = fwdV0(b)
        w1 = Y(b,1);
        w2 = Y(b,2);
        w3 = Y(b,3);
        w4 = Y(b,4);
        w5 = Y(b,5);
        w6 = Y(b,6);
        w7 = Y(b,7);
        w8 = Y(b,8);
        u1 = Y(b,9);
        u2 = Y(b,10);
        u3 = Y(b,11);
        u4 = Y(b,12);
        u5 = Y(b,13);
        u6 = Y(b,14);
        u7 = Y(b,15);
        u8 = Y(b,16);
        t = theta(b,1); c = cos(t); s = sin(t);
        r = c*w1 - s*w2; w2 = s*w1 + c*w2; w1 = r;
        t = theta(b,2); c = cos(t); s = sin(t);
        r = c*w1 - s*w3; w3 = s*w1 + c*w3; w1 = r;
        t = theta(b,3); c = cos(t); s = sin(t);
        r = c*w1 - s*w4; w4 = s*w1 + c*w4; w1 = r;
        t = theta(b,4); c = cos(t); s = sin(t);
        r = c*w1 - s*w5; w5 = s*w1 + c*w5; w1 = r;
        t = theta(b,5); c = cos(t); s = sin(t);
        r = c*w1 - s*w6; w6 = s*w1 + c*w6; w1 = r;
        t = theta(b,6); c = cos(t); s = sin(t);
        r = c*w1 - s*w7; w7 = s*w1 + c*w7; w1 = r;
        t = theta(b,7); c = cos(t); s = sin(t);
        r = c*w1 - s*w8; w8 = s*w1 + c*w8; w1 = r;
        t = theta(b,8); c = cos(t); s = sin(t);
        r = c*w2 - s*w3; w3 = s*w2 + c*w3; w2 = r;
        t = theta(b,9); c = cos(t); s = sin(t);
        r = c*w2 - s*w4; w4 = s*w2 + c*w4; w2 = r;
        t = theta(b,10); c = cos(t); s = sin(t);
        r = c*w2 - s*w5; w5 = s*w2 + c*w5; w2 = r;
        t = theta(b,11); c = cos(t); s = sin(t);
        r = c*w2 - s*w6; w6 = s*w2 + c*w6; w2 = r;
        t = theta(b,12); c = cos(t); s = sin(t);
        r = c*w2 - s*w7; w7 = s*w2 + c*w7; w2 = r;
        t = theta(b,13); c = cos(t); s = sin(t);
        r = c*w2 - s*w8; w8 = s*w2 + c*w8; w2 = r;
        t = theta(b,14); c = cos(t); s = sin(t);
        r = c*w3 - s*w4; w4 = s*w3 + c*w4; w3 = r;
        t = theta(b,15); c = cos(t); s = sin(t);
        r = c*w3 - s*w5; w5 = s*w3 + c*w5; w3 = r;
        t = theta(b,16); c = cos(t); s = sin(t);
        r = c*w3 - s*w6; w6 = s*w3 + c*w6; w3 = r;
        t = theta(b,17); c = cos(t); s = sin(t);
        r = c*w3 - s*w7; w7 = s*w3 + c*w7; w3 = r;
        t = theta(b,18); c = cos(t); s = sin(t);
        r = c*w3 - s*w8; w8 = s*w3 + c*w8; w3 = r;
        t = theta(b,19); c = cos(t); s = sin(t);
        r = c*w4 - s*w5; w5 = s*w4 + c*w5; w4 = r;
        t = theta(b,20); c = cos(t); s = sin(t);
        r = c*w4 - s*w6; w6 = s*w4 + c*w6; w4 = r;
        t = theta(b,21); c = cos(t); s = sin(t);
        r = c*w4 - s*w7; w7 = s*w4 + c*w7; w4 = r;
        t = theta(b,22); c = cos(t); s = sin(t);
        r = c*w4 - s*w8; w8 = s*w4 + c*w8; w4 = r;
        t = theta(b,23); c = cos(t); s = sin(t);
        r = c*w5 - s*w6; w6 = s*w5 + c*w6; w5 = r;
        t = theta(b,24); c = cos(t); s = sin(t);
        r = c*w5 - s*w7; w7 = s*w5 + c*w7; w5 = r;
        t = theta(b,25); c = cos(t); s = sin(t);
        r = c*w5 - s*w8; w8 = s*w5 + c*w8; w5 = r;
        t = theta(b,26); c = cos(t); s = sin(t);
        r = c*w6 - s*w7; w7 = s*w6 + c*w7; w6 = r;
        t = theta(b,27); c = cos(t); s = sin(t);
        r = c*w6 - s*w8; w8 = s*w6 + c*w8; w6 = r;
        t = theta(b,28); c = cos(t); s = sin(t);
        r = c*w7 - s*w8; w8 = s*w7 + c*w8; w7 = r;
        t = theta(b,29); c = cos(t); s = sin(t);
        r = c*u1 - s*u2; u2 = s*u1 + c*u2; u1 = r;
        t = theta(b,30); c = cos(t); s = sin(t);
        r = c*u1 - s*u3; u3 = s*u1 + c*u3; u1 = r;
        t = theta(b,31); c = cos(t); s = sin(t);
        r = c*u1 - s*u4; u4 = s*u1 + c*u4; u1 = r;
        t = theta(b,32); c = cos(t); s = sin(t);
        r = c*u1 - s*u5; u5 = s*u1 + c*u5; u1 = r;
        t = theta(b,33); c = cos(t); s = sin(t);
        r = c*u1 - s*u6; u6 = s*u1 + c*u6; u1 = r;
        t = theta(b,34); c = cos(t); s = sin(t);
        r = c*u1 - s*u7; u7 = s*u1 + c*u7; u1 = r;
        t = theta(b,35); c = cos(t); s = sin(t);
        r = c*u1 - s*u8; u8 = s*u1 + c*u8; u1 = r;
        t = theta(b,36); c = cos(t); s = sin(t);
        r = c*u2 - s*u3; u3 = s*u2 + c*u3; u2 = r;
        t = theta(b,37); c = cos(t); s = sin(t);
        r = c*u2 - s*u4; u4 = s*u2 + c*u4; u2 = r;
        t = theta(b,38); c = cos(t); s = sin(t);
        r = c*u2 - s*u5; u5 = s*u2 + c*u5; u2 = r;
        t = theta(b,39); c = cos(t); s = sin(t);
        r = c*u2 - s*u6; u6 = s*u2 + c*u6; u2 = r;
        t = theta(b,40); c = cos(t); s = sin(t);
        r = c*u2 - s*u7; u7 = s*u2 + c*u7; u2 = r;
        t = theta(b,41); c = cos(t); s = sin(t);
        r = c*u2 - s*u8; u8 = s*u2 + c*u8; u2 = r;
        t = theta(b,42); c = cos(t); s = sin(t);
        r = c*u3 - s*u4; u4 = s*u3 + c*u4; u3 = r;
        t = theta(b,43); c = cos(t); s = sin(t);
        r = c*u3 - s*u5; u5 = s*u3 + c*u5; u3 = r;
        t = theta(b,44); c = cos(t); s = sin(t);
        r = c*u3 - s*u6; u6 = s*u3 + c*u6; u3 = r;
        t = theta(b,45); c = cos(t); s = sin(t);
        r = c*u3 - s*u7; u7 = s*u3 + c*u7; u3 = r;
        t = theta(b,46); c = cos(t); s = sin(t);
        r = c*u3 - s*u8; u8 = s*u3 + c*u8; u3 = r;
        t = theta(b,47); c = cos(t); s = sin(t);
        r = c*u4 - s*u5; u5 = s*u4 + c*u5; u4 = r;
        t = theta(b,48); c = cos(t); s = sin(t);
        r = c*u4 - s*u6; u6 = s*u4 + c*u6; u4 = r;
        t = theta(b,49); c = cos(t); s = sin(t);
        r = c*u4 - s*u7; u7 = s*u4 + c*u7; u4 = r;
        t = theta(b,50); c = cos(t); s = sin(t);
        r = c*u4 - s*u8; u8 = s*u4 + c*u8; u4 = r;
        t = theta(b,51); c = cos(t); s = sin(t);
        r = c*u5 - s*u6; u6 = s*u5 + c*u6; u5 = r;
        t = theta(b,52); c = cos(t); s = sin(t);
        r = c*u5 - s*u7; u7 = s*u5 + c*u7; u5 = r;
        t = theta(b,53); c = cos(t); s = sin(t);
        r = c*u5 - s*u8; u8 = s*u5 + c*u8; u5 = r;
        t = theta(b,54); c = cos(t); s = sin(t);
        r = c*u6 - s*u7; u7 = s*u6 + c*u7; u6 = r;
        t = theta(b,55); c = cos(t); s = sin(t);
        r = c*u6 - s*u8; u8 = s*u6 + c*u8; u6 = r;
        t = theta(b,56); c = cos(t); s = sin(t);
        r = c*u7 - s*u8; u8 = s*u7 + c*u8; u7 = r;
        w1 = musW(1)*w1;
        w2 = musW(2)*w2;
        w3 = musW(3)*w3;
        w4 = musW(4)*w4;
        w5 = musW(5)*w5;
        w6 = musW(6)*w6;
        w7 = musW(7)*w7;
        w8 = musW(8)*w8;
        u1 = musU(1)*u1;
        u2 = musU(2)*u2;
        u3 = musU(3)*u3;
        u4 = musU(4)*u4;
        u5 = musU(5)*u5;
        u6 = musU(6)*u6;
        u7 = musU(7)*u7;
        u8 = musU(8)*u8;
    end

    function [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = invV0(b)
        w1 = Y(b,1);
        w2 = Y(b,2);
        w3 = Y(b,3);
        w4 = Y(b,4);
        w5 = Y(b,5);
        w6 = Y(b,6);
        w7 = Y(b,7);
        w8 = Y(b,8);
        u1 = Y(b,9);
        u2 = Y(b,10);
        u3 = Y(b,11);
        u4 = Y(b,12);
        u5 = Y(b,13);
        u6 = Y(b,14);
        u7 = Y(b,15);
        u8 = Y(b,16);
        w1 = musW(1)*w1;
        w2 = musW(2)*w2;
        w3 = musW(3)*w3;
        w4 = musW(4)*w4;
        w5 = musW(5)*w5;
        w6 = musW(6)*w6;
        w7 = musW(7)*w7;
        w8 = musW(8)*w8;
        u1 = musU(1)*u1;
        u2 = musU(2)*u2;
        u3 = musU(3)*u3;
        u4 = musU(4)*u4;
        u5 = musU(5)*u5;
        u6 = musU(6)*u6;
        u7 = musU(7)*u7;
        u8 = musU(8)*u8;
        t = theta(b,28); c = cos(t); s = sin(t);
        r = c*w7 + s*w8; w8 = c*w8 - s*w7; w7 = r;
        t = theta(b,27); c = cos(t); s = sin(t);
        r = c*w6 + s*w8; w8 = c*w8 - s*w6; w6 = r;
        t = theta(b,26); c = cos(t); s = sin(t);
        r = c*w6 + s*w7; w7 = c*w7 - s*w6; w6 = r;
        t = theta(b,25); c = cos(t); s = sin(t);
        r = c*w5 + s*w8; w8 = c*w8 - s*w5; w5 = r;
        t = theta(b,24); c = cos(t); s = sin(t);
        r = c*w5 + s*w7; w7 = c*w7 - s*w5; w5 = r;
        t = theta(b,23); c = cos(t); s = sin(t);
        r = c*w5 + s*w6; w6 = c*w6 - s*w5; w5 = r;
        t = theta(b,22); c = cos(t); s = sin(t);
        r = c*w4 + s*w8; w8 = c*w8 - s*w4; w4 = r;
        t = theta(b,21); c = cos(t); s = sin(t);
        r = c*w4 + s*w7; w7 = c*w7 - s*w4; w4 = r;
        t = theta(b,20); c = cos(t); s = sin(t);
        r = c*w4 + s*w6; w6 = c*w6 - s*w4; w4 = r;
        t = theta(b,19); c = cos(t); s = sin(t);
        r = c*w4 + s*w5; w5 = c*w5 - s*w4; w4 = r;
        t = theta(b,18); c = cos(t); s = sin(t);
        r = c*w3 + s*w8; w8 = c*w8 - s*w3; w3 = r;
        t = theta(b,17); c = cos(t); s = sin(t);
        r = c*w3 + s*w7; w7 = c*w7 - s*w3; w3 = r;
        t = theta(b,16); c = cos(t); s = sin(t);
        r = c*w3 + s*w6; w6 = c*w6 - s*w3; w3 = r;
        t = theta(b,15); c = cos(t); s = sin(t);
        r = c*w3 + s*w5; w5 = c*w5 - s*w3; w3 = r;
        t = theta(b,14); c = cos(t); s = sin(t);
        r = c*w3 + s*w4; w4 = c*w4 - s*w3; w3 = r;
        t = theta(b,13); c = cos(t); s = sin(t);
        r = c*w2 + s*w8; w8 = c*w8 - s*w2; w2 = r;
        t = theta(b,12); c = cos(t); s = sin(t);
        r = c*w2 + s*w7; w7 = c*w7 - s*w2; w2 = r;
        t = theta(b,11); c = cos(t); s = sin(t);
        r = c*w2 + s*w6; w6 = c*w6 - s*w2; w2 = r;
        t = theta(b,10); c = cos(t); s = sin(t);
        r = c*w2 + s*w5; w5 = c*w5 - s*w2; w2 = r;
        t = theta(b,9); c = cos(t); s = sin(t);
        r = c*w2 + s*w4; w4 = c*w4 - s*w2; w2 = r;
        t = theta(b,8); c = cos(t); s = sin(t);
        r = c*w2 + s*w3; w3 = c*w3 - s*w2; w2 = r;
        t = theta(b,7); c = cos(t); s = sin(t);
        r = c*w1 + s*w8; w8 = c*w8 - s*w1; w1 = r;
        t = theta(b,6); c = cos(t); s = sin(t);
        r = c*w1 + s*w7; w7 = c*w7 - s*w1; w1 = r;
        t = theta(b,5); c = cos(t); s = sin(t);
        r = c*w1 + s*w6; w6 = c*w6 - s*w1; w1 = r;
        t = theta(b,4); c = cos(t); s = sin(t);
        r = c*w1 + s*w5; w5 = c*w5 - s*w1; w1 = r;
        t = theta(b,3); c = cos(t); s = sin(t);
        r = c*w1 + s*w4; w4 = c*w4 - s*w1; w1 = r;
        t = theta(b,2); c = cos(t); s = sin(t);
        r = c*w1 + s*w3; w3 = c*w3 - s*w1; w1 = r;
        t = theta(b,1); c = cos(t); s = sin(t);
        r = c*w1 + s*w2; w2 = c*w2 - s*w1; w1 = r;
        t = theta(b,56); c = cos(t); s = sin(t);
        r = c*u7 + s*u8; u8 = c*u8 - s*u7; u7 = r;
        t = theta(b,55); c = cos(t); s = sin(t);
        r = c*u6 + s*u8; u8 = c*u8 - s*u6; u6 = r;
        t = theta(b,54); c = cos(t); s = sin(t);
        r = c*u6 + s*u7; u7 = c*u7 - s*u6; u6 = r;
        t = theta(b,53); c = cos(t); s = sin(t);
        r = c*u5 + s*u8; u8 = c*u8 - s*u5; u5 = r;
        t = theta(b,52); c = cos(t); s = sin(t);
        r = c*u5 + s*u7; u7 = c*u7 - s*u5; u5 = r;
        t = theta(b,51); c = cos(t); s = sin(t);
        r = c*u5 + s*u6; u6 = c*u6 - s*u5; u5 = r;
        t = theta(b,50); c = cos(t); s = sin(t);
        r = c*u4 + s*u8; u8 = c*u8 - s*u4; u4 = r;
        t = theta(b,49); c = cos(t); s = sin(t);
        r = c*u4 + s*u7; u7 = c*u7 - s*u4; u4 = r;
        t = theta(b,48); c = cos(t); s = sin(t);
        r = c*u4 + s*u6; u6 = c*u6 - s*u4; u4 = r;
        t = theta(b,47); c = cos(t); s = sin(t);
        r = c*u4 + s*u5; u5 = c*u5 - s*u4; u4 = r;
        t = theta(b,46); c = cos(t); s = sin(t);
        r = c*u3 + s*u8; u8 = c*u8 - s*u3; u3 = r;
        t = theta(b,45); c = cos(t); s = sin(t);
        r = c*u3 + s*u7; u7 = c*u7 - s*u3; u3 = r;
        t = theta(b,44); c = cos(t); s = sin(t);
        r = c*u3 + s*u6; u6 = c*u6 - s*u3; u3 = r;
        t = theta(b,43); c = cos(t); s = sin(t);
        r = c*u3 + s*u5; u5 = c*u5 - s*u3; u3 = r;
        t = theta(b,42); c = cos(t); s = sin(t);
        r = c*u3 + s*u4; u4 = c*u4 - s*u3; u3 = r;
        t = theta(b,41); c = cos(t); s = sin(t);
        r = c*u2 + s*u8; u8 = c*u8 - s*u2; u2 = r;
        t = theta(b,40); c = cos(t); s = sin(t);
        r = c*u2 + s*u7; u7 = c*u7 - s*u2; u2 = r;
        t = theta(b,39); c = cos(t); s = sin(t);
        r = c*u2 + s*u6; u6 = c*u6 - s*u2; u2 = r;
        t = theta(b,38); c = cos(t); s = sin(t);
        r = c*u2 + s*u5; u5 = c*u5 - s*u2; u2 = r;
        t = theta(b,37); c = cos(t); s = sin(t);
        r = c*u2 + s*u4; u4 = c*u4 - s*u2; u2 = r;
        t = theta(b,36); c = cos(t); s = sin(t);
        r = c*u2 + s*u3; u3 = c*u3 - s*u2; u2 = r;
        t = theta(b,35); c = cos(t); s = sin(t);
        r = c*u1 + s*u8; u8 = c*u8 - s*u1; u1 = r;
        t = theta(b,34); c = cos(t); s = sin(t);
        r = c*u1 + s*u7; u7 = c*u7 - s*u1; u1 = r;
        t = theta(b,33); c = cos(t); s = sin(t);
        r = c*u1 + s*u6; u6 = c*u6 - s*u1; u1 = r;
        t = theta(b,32); c = cos(t); s = sin(t);
        r = c*u1 + s*u5; u5 = c*u5 - s*u1; u1 = r;
        t = theta(b,31); c = cos(t); s = sin(t);
        r = c*u1 + s*u4; u4 = c*u4 - s*u1; u1 = r;
        t = theta(b,30); c = cos(t); s = sin(t);
        r = c*u1 + s*u3; u3 = c*u3 - s*u1; u1 = r;
        t = theta(b,29); c = cos(t); s = sin(t);
        r = c*u1 + s*u2; u2 = c*u2 - s*u1; u1 = r;
    end

    function [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = fwdStage28(b)
        w1 = Y(b,1);
        w2 = Y(b,2);
        w3 = Y(b,3);
        w4 = Y(b,4);
        w5 = Y(b,5);
        w6 = Y(b,6);
        w7 = Y(b,7);
        w8 = Y(b,8);
        u1 = Y(b,9);
        u2 = Y(b,10);
        u3 = Y(b,11);
        u4 = Y(b,12);
        u5 = Y(b,13);
        u6 = Y(b,14);
        u7 = Y(b,15);
        u8 = Y(b,16);
        t = theta(b,1); c = cos(t); s = sin(t);
        r = c*u1 - s*u2; u2 = s*u1 + c*u2; u1 = r;
        t = theta(b,2); c = cos(t); s = sin(t);
        r = c*u1 - s*u3; u3 = s*u1 + c*u3; u1 = r;
        t = theta(b,3); c = cos(t); s = sin(t);
        r = c*u1 - s*u4; u4 = s*u1 + c*u4; u1 = r;
        t = theta(b,4); c = cos(t); s = sin(t);
        r = c*u1 - s*u5; u5 = s*u1 + c*u5; u1 = r;
        t = theta(b,5); c = cos(t); s = sin(t);
        r = c*u1 - s*u6; u6 = s*u1 + c*u6; u1 = r;
        t = theta(b,6); c = cos(t); s = sin(t);
        r = c*u1 - s*u7; u7 = s*u1 + c*u7; u1 = r;
        t = theta(b,7); c = cos(t); s = sin(t);
        r = c*u1 - s*u8; u8 = s*u1 + c*u8; u1 = r;
        t = theta(b,8); c = cos(t); s = sin(t);
        r = c*u2 - s*u3; u3 = s*u2 + c*u3; u2 = r;
        t = theta(b,9); c = cos(t); s = sin(t);
        r = c*u2 - s*u4; u4 = s*u2 + c*u4; u2 = r;
        t = theta(b,10); c = cos(t); s = sin(t);
        r = c*u2 - s*u5; u5 = s*u2 + c*u5; u2 = r;
        t = theta(b,11); c = cos(t); s = sin(t);
        r = c*u2 - s*u6; u6 = s*u2 + c*u6; u2 = r;
        t = theta(b,12); c = cos(t); s = sin(t);
        r = c*u2 - s*u7; u7 = s*u2 + c*u7; u2 = r;
        t = theta(b,13); c = cos(t); s = sin(t);
        r = c*u2 - s*u8; u8 = s*u2 + c*u8; u2 = r;
        t = theta(b,14); c = cos(t); s = sin(t);
        r = c*u3 - s*u4; u4 = s*u3 + c*u4; u3 = r;
        t = theta(b,15); c = cos(t); s = sin(t);
        r = c*u3 - s*u5; u5 = s*u3 + c*u5; u3 = r;
        t = theta(b,16); c = cos(t); s = sin(t);
        r = c*u3 - s*u6; u6 = s*u3 + c*u6; u3 = r;
        t = theta(b,17); c = cos(t); s = sin(t);
        r = c*u3 - s*u7; u7 = s*u3 + c*u7; u3 = r;
        t = theta(b,18); c = cos(t); s = sin(t);
        r = c*u3 - s*u8; u8 = s*u3 + c*u8; u3 = r;
        t = theta(b,19); c = cos(t); s = sin(t);
        r = c*u4 - s*u5; u5 = s*u4 + c*u5; u4 = r;
        t = theta(b,20); c = cos(t); s = sin(t);
        r = c*u4 - s*u6; u6 = s*u4 + c*u6; u4 = r;
        t = theta(b,21); c = cos(t); s = sin(t);
        r = c*u4 - s*u7; u7 = s*u4 + c*u7; u4 = r;
        t = theta(b,22); c = cos(t); s = sin(t);
        r = c*u4 - s*u8; u8 = s*u4 + c*u8; u4 = r;
        t = theta(b,23); c = cos(t); s = sin(t);
        r = c*u5 - s*u6; u6 = s*u5 + c*u6; u5 = r;
        t = theta(b,24); c = cos(t); s = sin(t);
        r = c*u5 - s*u7; u7 = s*u5 + c*u7; u5 = r;
        t = theta(b,25); c = cos(t); s = sin(t);
        r = c*u5 - s*u8; u8 = s*u5 + c*u8; u5 = r;
        t = theta(b,26); c = cos(t); s = sin(t);
        r = c*u6 - s*u7; u7 = s*u6 + c*u7; u6 = r;
        t = theta(b,27); c = cos(t); s = sin(t);
        r = c*u6 - s*u8; u8 = s*u6 + c*u8; u6 = r;
        t = theta(b,28); c = cos(t); s = sin(t);
        r = c*u7 - s*u8; u8 = s*u7 + c*u8; u7 = r;
        u1 = musU(1)*u1;
        u2 = musU(2)*u2;
        u3 = musU(3)*u3;
        u4 = musU(4)*u4;
        u5 = musU(5)*u5;
        u6 = musU(6)*u6;
        u7 = musU(7)*u7;
        u8 = musU(8)*u8;
    end

    function [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = invStage28(b)
        w1 = Y(b,1);
        w2 = Y(b,2);
        w3 = Y(b,3);
        w4 = Y(b,4);
        w5 = Y(b,5);
        w6 = Y(b,6);
        w7 = Y(b,7);
        w8 = Y(b,8);
        u1 = Y(b,9);
        u2 = Y(b,10);
        u3 = Y(b,11);
        u4 = Y(b,12);
        u5 = Y(b,13);
        u6 = Y(b,14);
        u7 = Y(b,15);
        u8 = Y(b,16);
        u1 = musU(1)*u1;
        u2 = musU(2)*u2;
        u3 = musU(3)*u3;
        u4 = musU(4)*u4;
        u5 = musU(5)*u5;
        u6 = musU(6)*u6;
        u7 = musU(7)*u7;
        u8 = musU(8)*u8;
        t = theta(b,28); c = cos(t); s = sin(t);
        r = c*u7 + s*u8; u8 = c*u8 - s*u7; u7 = r;
        t = theta(b,27); c = cos(t); s = sin(t);
        r = c*u6 + s*u8; u8 = c*u8 - s*u6; u6 = r;
        t = theta(b,26); c = cos(t); s = sin(t);
        r = c*u6 + s*u7; u7 = c*u7 - s*u6; u6 = r;
        t = theta(b,25); c = cos(t); s = sin(t);
        r = c*u5 + s*u8; u8 = c*u8 - s*u5; u5 = r;
        t = theta(b,24); c = cos(t); s = sin(t);
        r = c*u5 + s*u7; u7 = c*u7 - s*u5; u5 = r;
        t = theta(b,23); c = cos(t); s = sin(t);
        r = c*u5 + s*u6; u6 = c*u6 - s*u5; u5 = r;
        t = theta(b,22); c = cos(t); s = sin(t);
        r = c*u4 + s*u8; u8 = c*u8 - s*u4; u4 = r;
        t = theta(b,21); c = cos(t); s = sin(t);
        r = c*u4 + s*u7; u7 = c*u7 - s*u4; u4 = r;
        t = theta(b,20); c = cos(t); s = sin(t);
        r = c*u4 + s*u6; u6 = c*u6 - s*u4; u4 = r;
        t = theta(b,19); c = cos(t); s = sin(t);
        r = c*u4 + s*u5; u5 = c*u5 - s*u4; u4 = r;
        t = theta(b,18); c = cos(t); s = sin(t);
        r = c*u3 + s*u8; u8 = c*u8 - s*u3; u3 = r;
        t = theta(b,17); c = cos(t); s = sin(t);
        r = c*u3 + s*u7; u7 = c*u7 - s*u3; u3 = r;
        t = theta(b,16); c = cos(t); s = sin(t);
        r = c*u3 + s*u6; u6 = c*u6 - s*u3; u3 = r;
        t = theta(b,15); c = cos(t); s = sin(t);
        r = c*u3 + s*u5; u5 = c*u5 - s*u3; u3 = r;
        t = theta(b,14); c = cos(t); s = sin(t);
        r = c*u3 + s*u4; u4 = c*u4 - s*u3; u3 = r;
        t = theta(b,13); c = cos(t); s = sin(t);
        r = c*u2 + s*u8; u8 = c*u8 - s*u2; u2 = r;
        t = theta(b,12); c = cos(t); s = sin(t);
        r = c*u2 + s*u7; u7 = c*u7 - s*u2; u2 = r;
        t = theta(b,11); c = cos(t); s = sin(t);
        r = c*u2 + s*u6; u6 = c*u6 - s*u2; u2 = r;
        t = theta(b,10); c = cos(t); s = sin(t);
        r = c*u2 + s*u5; u5 = c*u5 - s*u2; u2 = r;
        t = theta(b,9); c = cos(t); s = sin(t);
        r = c*u2 + s*u4; u4 = c*u4 - s*u2; u2 = r;
        t = theta(b,8); c = cos(t); s = sin(t);
        r = c*u2 + s*u3; u3 = c*u3 - s*u2; u2 = r;
        t = theta(b,7); c = cos(t); s = sin(t);
        r = c*u1 + s*u8; u8 = c*u8 - s*u1; u1 = r;
        t = theta(b,6); c = cos(t); s = sin(t);
        r = c*u1 + s*u7; u7 = c*u7 - s*u1; u1 = r;
        t = theta(b,5); c = cos(t); s = sin(t);
        r = c*u1 + s*u6; u6 = c*u6 - s*u1; u1 = r;
        t = theta(b,4); c = cos(t); s = sin(t);
        r = c*u1 + s*u5; u5 = c*u5 - s*u1; u1 = r;
        t = theta(b,3); c = cos(t); s = sin(t);
        r = c*u1 + s*u4; u4 = c*u4 - s*u1; u1 = r;
        t = theta(b,2); c = cos(t); s = sin(t);
        r = c*u1 + s*u3; u3 = c*u3 - s*u1; u1 = r;
        t = theta(b,1); c = cos(t); s = sin(t);
        r = c*u1 + s*u2; u2 = c*u2 - s*u1; u1 = r;
    end

    function [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = fwdStage7(b)
        w1 = Y(b,1);
        w2 = Y(b,2);
        w3 = Y(b,3);
        w4 = Y(b,4);
        w5 = Y(b,5);
        w6 = Y(b,6);
        w7 = Y(b,7);
        w8 = Y(b,8);
        u1 = Y(b,9);
        u2 = Y(b,10);
        u3 = Y(b,11);
        u4 = Y(b,12);
        u5 = Y(b,13);
        u6 = Y(b,14);
        u7 = Y(b,15);
        u8 = Y(b,16);
        t = theta(b,1); c = cos(t); s = sin(t);
        r = c*u1 - s*u2; u2 = s*u1 + c*u2; u1 = r;
        t = theta(b,2); c = cos(t); s = sin(t);
        r = c*u1 - s*u3; u3 = s*u1 + c*u3; u1 = r;
        t = theta(b,3); c = cos(t); s = sin(t);
        r = c*u1 - s*u4; u4 = s*u1 + c*u4; u1 = r;
        t = theta(b,4); c = cos(t); s = sin(t);
        r = c*u1 - s*u5; u5 = s*u1 + c*u5; u1 = r;
        t = theta(b,5); c = cos(t); s = sin(t);
        r = c*u1 - s*u6; u6 = s*u1 + c*u6; u1 = r;
        t = theta(b,6); c = cos(t); s = sin(t);
        r = c*u1 - s*u7; u7 = s*u1 + c*u7; u1 = r;
        t = theta(b,7); c = cos(t); s = sin(t);
        r = c*u1 - s*u8; u8 = s*u1 + c*u8; u1 = r;
        u1 = musU(1)*u1;
        u2 = musU(2)*u2;
        u3 = musU(3)*u3;
        u4 = musU(4)*u4;
        u5 = musU(5)*u5;
        u6 = musU(6)*u6;
        u7 = musU(7)*u7;
        u8 = musU(8)*u8;
    end

    function [w1,w2,w3,w4,w5,w6,w7,w8,u1,u2,u3,u4,u5,u6,u7,u8] = invStage7(b)
        w1 = Y(b,1);
        w2 = Y(b,2);
        w3 = Y(b,3);
        w4 = Y(b,4);
        w5 = Y(b,5);
        w6 = Y(b,6);
        w7 = Y(b,7);
        w8 = Y(b,8);
        u1 = Y(b,9);
        u2 = Y(b,10);
        u3 = Y(b,11);
        u4 = Y(b,12);
        u5 = Y(b,13);
        u6 = Y(b,14);
        u7 = Y(b,15);
        u8 = Y(b,16);
        u1 = musU(1)*u1;
        u2 = musU(2)*u2;
        u3 = musU(3)*u3;
        u4 = musU(4)*u4;
        u5 = musU(5)*u5;
        u6 = musU(6)*u6;
        u7 = musU(7)*u7;
        u8 = musU(8)*u8;
        t = theta(b,7); c = cos(t); s = sin(t);
        r = c*u1 + s*u8; u8 = c*u8 - s*u1; u1 = r;
        t = theta(b,6); c = cos(t); s = sin(t);
        r = c*u1 + s*u7; u7 = c*u7 - s*u1; u1 = r;
        t = theta(b,5); c = cos(t); s = sin(t);
        r = c*u1 + s*u6; u6 = c*u6 - s*u1; u1 = r;
        t = theta(b,4); c = cos(t); s = sin(t);
        r = c*u1 + s*u5; u5 = c*u5 - s*u1; u1 = r;
        t = theta(b,3); c = cos(t); s = sin(t);
        r = c*u1 + s*u4; u4 = c*u4 - s*u1; u1 = r;
        t = theta(b,2); c = cos(t); s = sin(t);
        r = c*u1 + s*u3; u3 = c*u3 - s*u1; u1 = r;
        t = theta(b,1); c = cos(t); s = sin(t);
        r = c*u1 + s*u2; u2 = c*u2 - s*u1; u1 = r;
    end
end

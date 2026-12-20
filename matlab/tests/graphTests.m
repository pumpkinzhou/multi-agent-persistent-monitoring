function graphTests()
%GRAPHTESTS  Tests of the graph-limited scenario (lines in the plane, IFAC 2017).
%
%   Run from matlab/ after setup:   setup; graphTests
%
%   The golden values are shared with python/tests/test_graph.py; change them only
%   together.  Errors out if any check fails.

nFail = 0;  nTot = 0;

%% geometry (analytic)
P = paperGraphProblem(100);
sets = arrayfun(@(l) find(P.d(l, :) < P.r), 1:4, 'UniformOutput', false);
chk('target sets of the four lines', isequal(sets, {[1 2 3], [3 4 5], [5 6 7], [1 7 8]}));
chk('projections line 1 and offset of target 1', ...
    norm(P.x(1, 1:3) - [6 10 15]) < 1e-12 && norm(P.d(1, 1:3) - [1 0 0]) < 1e-12);
chk('projections lines 2 and 3', norm(P.x(2, 3:5) - [5 10 14]) < 1e-12 && norm(P.x(3, 5:7) - [4 10 15]) < 1e-12);

%% compositions and default trajectories
chk('compositions count', size(compositions(4, 4), 1) == 1 && size(compositions(6, 4), 1) == 10);
C = compositions(6, 4);
chk('compositions sum and minimum', all(sum(C, 2) == 6) && all(C(:) >= 1));
[th, ~, lo, s0, u0] = defaultTrajectories(P, [2 1 1 1], 20);
chk('second agent starts at the far end', isequal(lo, [1 1 2 3 4]) && s0(2) == 20 && u0(2) == -1 ...
    && th(1, 1) == 6 && th(2, 1) == 15);

%% finite segments and physical limits after the temporary bounds expire
Q = graphProblem([0 0 10 0], [-1 0; 2 0; 11 0; 11 1; 20 0], 10);
[stops, ~, ~, ~, ~, span] = defaultTrajectories(Q, 1, 4);
chk('distinct stops and endpoint sensing', isequal(stops, [0 2 10 2]) && isequal(span, [0 10]) ...
    && Q.x(1, 3) == 11 && Q.segmentDistance(1, 5) > Q.r);
Q = graphProblem([0 0 10 0], [11 0], 11, struct('R0', 10, 'r', 3));
stops = optimizeGraph(9, 4, Q, 1, 0, 1, struct('iter', 1, 'stepTheta', 100, 'bounds', [1 9], 'clampIters', 1));
chk('physical limits after temporary bounds expire', stops == 10);

%% trajectoryPieces
pc = trajectoryPieces([5 10 5 10], [1 1 1 1], 0, 1, 20);
chk('trajectoryPieces cover the horizon', pc.edges(1) == 0 && pc.edges(end) == 20 && all(diff(pc.edges) > 0));
chk('trajectoryPieces move / dwell / move', isequal(pc.u(1:3), [1 0 1]) && all(pc.dtheta(1, :) == 0) && pc.dtheta(2, 1) == 1);
ok = false;
try, trajectoryPieces([6 10], [0.5 0.5], 0, 1, 100); catch err, ok = strcmp(err.identifier, 'trajectoryPieces:shortTrajectory'); end
chk('short trajectory errors', ok);

%% reduction to the 1-D code
L = 45;  T = 150;  tar = 5:5:40;
P1 = struct('L', L, 'T', T, 'r', 3, 'B', 5, 'A', zeros(1, L+1), 'R0', zeros(1, L+1));
P1.A(tar+1) = 0.8;  P1.R0(tar+1) = 1;
Pg = graphProblem([0 0 L 0], [tar', zeros(numel(tar), 1)], T, struct('A', 0.8, 'R0', 1, 'r', 3, 'B', 5));
[ta, wa] = initTrajectory(5, 40, 0.5, 40, 'sweep', tar);
[tb, wb] = initTrajectory(5, 40, 0.5, 40, 'oscillate', tar);
thR = [ta; tb + 0.7];  WR = [wa; wb * 0.8];
[g1T, g1W, J1] = ipaGradient(thR, WR, P1, [0 45], [1 -1]);
[g2T, g2W, J2] = ipaGradientGraph(thR, WR, Pg, [1 1], [0 45], [1 -1]);
chk(sprintf('one line, d = 0 equals the 1-D code (dJ %.1e, dT %.1e, dW %.1e)', abs(J1 - J2), ...
    max(abs(g1T(:) - g2T(:))), max(abs(g1W(:) - g2W(:)))), ...
    abs(J1 - J2) < 1e-9 && max(abs(g1T(:) - g2T(:))) < 1e-9 && max(abs(g1W(:) - g2W(:))) < 1e-9);

%% golden values and finite differences on the paper problem
[P, thG, WG, loG, s0G, u0G] = goldenCase();
[gT, gW, J] = ipaGradientGraph(thG, WG, P, loG, s0G, u0G);
chk(sprintf('golden J = %.12f', J), abs(J - 63.97793192351583) < 1e-9 * 64);
chk(sprintf('golden |gradTheta| = %.10f', norm(gT(:))), abs(norm(gT(:)) - 11.755426963229464) < 1e-8 * 12);
chk(sprintf('golden |gradW| = %.10f', norm(gW(:))), abs(norm(gW(:)) - 7.066129208351153) < 1e-8 * 7);

o = struct('maxDt', 0.1);
[gT, gW] = ipaGradientGraph(thG, WG, P, loG, s0G, u0G, o);
errT = 0;  errW = 0;  h = 1e-5;
for jk = [1 1; 2 3; 3 2; 4 3]'
    j = jk(1);  k = jk(2);
    tp = thG; tm = thG; tp(j, k) = tp(j, k) + h; tm(j, k) = tm(j, k) - h;
    [~, ~, Jp] = ipaGradientGraph(tp, WG, P, loG, s0G, u0G, o);
    [~, ~, Jm] = ipaGradientGraph(tm, WG, P, loG, s0G, u0G, o);
    errT = max(errT, abs((Jp - Jm) / (2*h) - gT(j, k)));
    wp = WG; wm = WG; wp(j, k) = wp(j, k) + h; wm(j, k) = wm(j, k) - h;
    [~, ~, Jp] = ipaGradientGraph(thG, wp, P, loG, s0G, u0G, o);
    [~, ~, Jm] = ipaGradientGraph(thG, wm, P, loG, s0G, u0G, o);
    errW = max(errW, abs((Jp - Jm) / (2*h) - gW(j, k)));
end
chk(sprintf('IPA vs finite differences, shared targets (errT %.1e, errW %.1e)', errT, errW), errT < 2e-5 && errW < 2e-5);

%% crossing lines: target 1 at d = 1 from line 1 and on line 2 (d = 0)
P2 = graphProblem([0 0 30 0; 10 -15 10 15], [5 1; 10 1; 15 1; 10 8; 10 -6], 80, ...
                  struct('A', 1, 'R0', 1, 'r', 2.5, 'B', 5));
kk = 1:30;
[t1, w1] = initTrajectory(5, 15, 0.4, 30, 'sweep', [5 10 15]);
[t2, w2] = initTrajectory(9, 22, 0.4, 30, 'sweep', [9 16 22]);
th2 = [t1 + 0.2*sin(kk); t2 + 0.25*cos(kk)];  W2 = [w1 + 0.1*cos(kk); w2];
[gT, gW] = ipaGradientGraph(th2, W2, P2, [1 2], [0 0], [1 1], o);
errT = 0;  errW = 0;
for jk = [1 1; 1 3; 2 2]'
    j = jk(1);  k = jk(2);
    tp = th2; tm = th2; tp(j, k) = tp(j, k) + h; tm(j, k) = tm(j, k) - h;
    [~, ~, Jp] = ipaGradientGraph(tp, W2, P2, [1 2], [0 0], [1 1], o);
    [~, ~, Jm] = ipaGradientGraph(tm, W2, P2, [1 2], [0 0], [1 1], o);
    errT = max(errT, abs((Jp - Jm) / (2*h) - gT(j, k)));
    wp = W2; wm = W2; wp(j, k) = wp(j, k) + h; wm(j, k) = wm(j, k) - h;
    [~, ~, Jp] = ipaGradientGraph(th2, wp, P2, [1 2], [0 0], [1 1], o);
    [~, ~, Jm] = ipaGradientGraph(th2, wm, P2, [1 2], [0 0], [1 1], o);
    errW = max(errW, abs((Jp - Jm) / (2*h) - gW(j, k)));
end
chk(sprintf('IPA vs finite differences, perpendicular lines (errT %.1e, errW %.1e)', errT, errW), errT < 2e-5 && errW < 2e-5);

%% a target out of reach of every line only grows
Pa = graphProblem([0 0 20 0], [5 0; 12 0; 8 9], 50, struct('r', 2));
Pb = graphProblem([0 0 20 0], [5 0; 12 0], 50, struct('r', 2));
[tt, ww] = initTrajectory(5, 12, 0.5, 30, 'sweep', [5 12]);
[~, ~, Ja] = ipaGradientGraph(tt, ww, Pa, 1, 0, 1);
[~, ~, Jb] = ipaGradientGraph(tt, ww, Pb, 1, 0, 1);
chk('unreachable target adds R0*T + A*T^2/2 (per T)', abs((Ja - Jb) - (50 + 50^2/2) / 50) < 1e-9);

%% time-stepped simulation (animation data) agrees with the exact cost
[thS, WS, loS, s0S, u0S] = defaultTrajectories(P, [1 1 1 1], 40);
res = struct('theta', thS, 'W', WS, 'lineOf', loS, 's0', s0S, 'u0', u0S);
[tS, xyS, RS, JS] = simulateGraph(P, res, 0.02);
[~, ~, Jex] = ipaGradientGraph(thS, WS, P, loS, s0S, u0S);
chk(sprintf('simulation J %.4f vs exact %.4f', JS(end), Jex), abs(JS(end) - Jex) < 5e-3 * Jex);
chk('simulated agents start on their lines and stay on line 1', ...
    norm(squeeze(xyS(1, :, 1)) - [0 5]) < 1e-12 && norm(squeeze(xyS(2, :, 1)) - [15 0]) < 1e-12 ...
    && all(squeeze(xyS(1, 2, :)) == 5) && all(RS(:) >= 0) && size(RS, 1) == numel(tS));

fprintf('\n%d / %d graph tests passed\n', nTot - nFail, nTot);
if nFail > 0, error('graphTests:failed', '%d graph test(s) failed', nFail); end
fprintf('ALL GRAPH TESTS PASSED\n');

    function chk(name, ok)
        nTot = nTot + 1;
        if ok, fprintf('ok:   %s\n', name); else, nFail = nFail + 1; fprintf('FAIL: %s\n', name); end
    end
end

function [P, th, W, lo, s0, u0] = goldenCase()
% Deterministic jittered sweeps on the paper problem (no random numbers).
K = 40;
P = paperGraphProblem(100);
k = 1:K;
th = zeros(4, K);  W = zeros(4, K);
for l = 1:4
    tp = sort(P.x(l, P.d(l, :) < P.r));
    [t, w] = initTrajectory(min(tp), max(tp), 0.5, K, 'sweep', tp);
    th(l, :) = t + 0.3 * sin(k + (l - 1));
    W(l, :) = w + 0.1 * cos(k + 2 * (l - 1));
end
lo = 1:4;  s0 = zeros(1, 4);  u0 = ones(1, 4);
end

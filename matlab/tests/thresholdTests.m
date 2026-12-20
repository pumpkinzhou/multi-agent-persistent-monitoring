function thresholdTests()
%THRESHOLDTESTS  Tests of the threshold-policy scenario (ACC 2019): value, IPA gradient, paper statements.
%
%   Run from matlab/ after setup:   setup; thresholdTests
%
%   The golden values are shared with python/tests/test_graph_threshold_policy.py; change them
%   only together.  Errors out if any check fails.

nFail = 0;  nTot = 0;

%% IPA gradient against central finite differences
for name = {'oneAgentTwoNodeProblem', 'oneAgentThreeNodeProblem', 'oneAgentSquareProblem', 'twoAgentFiveNodeProblem'}
    P = feval(name{1});
    th = detTheta(P.numNodes, P.numAgents);
    r = runThreshold(P, th);
    g = finiteDifference(P, th);
    chk(sprintf('IPA vs finite differences, %s (err %.1e)', name{1}, max(abs(r.grad(:) - g(:)))), ...
        max(abs(r.grad(:) - g(:))) < 1e-6);
end

%% cost against an independent time-stepped simulation
for name = {'oneAgentSquareProblem', 'twoAgentFiveNodeProblem'}
    P = feval(name{1});
    th = detTheta(P.numNodes, P.numAgents);
    Jex = runThreshold(P, th, struct('gradient', false)).J;
    Jts = timeSteppedCost(P, th, 0.002);
    chk(sprintf('exact cost %.4f vs time-stepped %.4f (%s)', Jex, Jts, name{1}), abs(Jex - Jts) < 2e-3 * Jex);
end

%% gradient flag and trace
P = twoAgentFiveNodeProblem();  th = detTheta(5, 2);
chk('gradient flag does not change the cost', runThreshold(P, th).J == runThreshold(P, th, struct('gradient', false)).J);
P = oneAgentSquareProblem();
r = runThreshold(P, detTheta(4, 1), struct('trace', true));
Jtr = sum(diff(r.t) .* (sum(r.R(2:end, :), 2) + sum(r.R(1:end-1, :), 2)) / 2) / P.T;
chk('trace: times cover the horizon, trips take delta, trapezoid cost is exact', ...
    r.t(1) == 0 && r.t(end) == P.T && all(diff(r.t) >= 0) && abs(Jtr - r.J) < 1e-12 * r.J ...
    && all(abs(r.trips(:, 5) - r.trips(:, 4) - arrayfun(@(k) P.delta(r.trips(k, 2), r.trips(k, 3)), 1:size(r.trips, 1))') < 1e-12));

%% Departures are visible even when arrival is at or beyond the horizon.
for horizon = [1 2]
    Q = thresholdProblem(horizon, 1, 3, [0 1], [0 0; 2 0]);
    tr = runThreshold(Q, zeros(2), struct('trace', true, 'gradient', false));
    pos = agentPositions(Q, tr, [0 horizon/2 horizon]);
    chk('last trip retains its scheduled arrival', isequal(tr.trips, [1 1 2 0 2]) ...
        && isequal(pos(1, :, 1), [0 horizon/2 horizon]));
end
chk('demo reports post-update threshold cost', checkDemoCost());

%% Theorem 1 and Remark 5 (one agent)
P = oneAgentTwoNodeProblem(5000);
g = runThreshold(P, diag([3 2])).grad;
chk('paper two-node example: dJ/dtheta_i -> 1 for a long horizon', norm(diag(g)' - [1 1], inf) < 1e-2);
[th, hist] = optimizeThresholds(oneAgentTwoNodeProblem(200), diag([3 2]), struct('iter', 100));
chk('paper two-node example: diagonal driven to 0', norm(diag(th)) < 1e-12 && hist(end) < hist(1));
P = oneAgentThreeNodeProblem(5000);
g = runThreshold(P, diag([3 2 1])).grad;
chk('three nodes: dJ/dtheta_i -> 1 for a long horizon', norm(diag(g)' - [1 1 1], inf) < 1e-2);
[th, ~] = optimizeThresholds(oneAgentThreeNodeProblem(200), diag([3 2 1]), struct('iter', 100));
chk('three nodes: diagonal driven to 0', norm(diag(th)) < 1e-12);

%% the paper's multi-agent counterexample
P = twoAgentFiveNodeProblem();
final = cat(3, [0 2.38 5.18 1.74 0; 5.70 0 18.56 23.76 23.94; 23.76 9.93 7.25 23.82 8.51; ...
                12.05 5.83 4.56 8.06 17.67; 21.70 21.04 20.09 16.07 0.23], ...
               [0.88 22.13 3.33 10.81 22.24; 21.37 19.27 17.45 0.17 25.24; 16.44 1.15 0.02 15.23 2.21; ...
                19.14 1.86 22.08 0.01 0.87; 13.85 6.12 2.27 2.21 0]);
r0 = runThreshold(P, twoAgentFiveNodeInitialThresholds(), struct('gradient', false, 'trace', true));
r1 = runThreshold(P, final, struct('gradient', false, 'trace', true));
seq = @(r) [P.start(1); r.trips(r.trips(:, 1) == 1, 3)]';
s0 = seq(r0);  s1 = seq(r1);
chk('agent 1 visits 1-5-4-2-1-5 under the initial thresholds', isequal(s0(1:6), [1 5 4 2 1 5]));
chk('agent 1 visits 1-5-4-2-1-2 under the final thresholds', isequal(s1(1:6), [1 5 4 2 1 2]));
[th, hist] = optimizeThresholds(P, twoAgentFiveNodeInitialThresholds(), struct('iter', 300, 'step', 2));
chk('two agents: optimised diagonal is not zero, cost decreased', ...
    max([diag(th(:, :, 1)); diag(th(:, :, 2))]) > 1 && min(hist) < hist(1));

%% golden values (shared with Python)
r = runThreshold(twoAgentFiveNodeProblem(), detTheta(5, 2));
chk(sprintf('golden J %.14f', r.J), abs(r.J - 223.69288949548164) < 1e-10 * 223.69);
chk(sprintf('golden gradient norm %.14f', norm(r.grad(:))), abs(norm(r.grad(:)) - 2.7268140324606605) < 1e-9 * 2.73);

%% input checks
ok = false;
adj = logical([0 1 0; 1 0 1; 0 1 0]);
try, thresholdProblem(10, 1, 5, 0, [0 0; 1 0; 2 0], struct('adj', adj, 'priority', {{{[2 3], [1 3], 2}}})); ...
catch err, ok = strcmp(err.identifier, 'thresholdProblem:badPriority'); end
chk('priority over a missing edge is rejected', ok);

fprintf('\n%d / %d threshold-policy tests passed\n', nTot - nFail, nTot);
if nFail > 0, error('thresholdTests:failed', '%d threshold-policy test(s) failed', nFail); end
fprintf('ALL THRESHOLD TESTS PASSED\n');

    function chk(name, ok)
        nTot = nTot + 1;
        if ok, fprintf('ok:   %s\n', name); else, nFail = nFail + 1; fprintf('FAIL: %s\n', name); end
    end
end

function th = detTheta(M, Na)
% Deterministic thresholds, the same formula as in the Python tests (0-based indices there).
th = zeros(M, M, Na);
for a = 1:Na, for i = 1:M, for j = 1:M
    th(i, j, a) = 1.03 + 0.47 * mod(7 * (a - 1) + 3 * (i - 1) + 5 * (j - 1), 11);
end, end, end
end

function g = finiteDifference(P, th, eps)
if nargin < 3, eps = 1e-6; end
g = zeros(size(th));
for k = 1:numel(th)
    e = zeros(size(th));  e(k) = eps;
    g(k) = (runThreshold(P, th + e, struct('gradient', false)).J - runThreshold(P, th - e, struct('gradient', false)).J) / (2 * eps);
end
end

function J = timeSteppedCost(P, theta, dt)
% Naive Euler simulation of equations (1) and (6).
M = P.numNodes;  Na = P.numAgents;
R = P.R0;  node = P.start;  dest = zeros(1, Na);  left = zeros(1, Na);  J = 0;
for k = 1:round(P.T / dt)
    N = zeros(1, M);
    for a = 1:Na, if node(a) > 0, N(node(a)) = N(node(a)) + 1; end, end
    R = max(R + (P.A - P.B .* N) * dt, 0);
    J = J + sum(R) * dt;
    for a = 1:Na
        if node(a) == 0
            left(a) = left(a) - dt;
            if left(a) <= 0, node(a) = dest(a); end
        else
            i = node(a);
            if R(i) <= theta(i, i, a)
                for j = P.priority{a}{i}(:)'
                    if R(j) >= theta(i, j, a)
                        node(a) = 0;  dest(a) = j;  left(a) = P.delta(i, j);  break
                    end
                end
            end
        end
    end
end
J = J / P.T;
end

function ok = checkDemoCost()
numIter = 1; headless = true;
example = 'five';
runThresholdPolicyDemo;
expected = runThreshold(P, theta, struct('gradient', false));
ok = numel(hist) == 2 && hist(end) == expected.J;
end

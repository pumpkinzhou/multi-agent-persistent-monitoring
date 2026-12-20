function unitTests()
%UNITTESTS  Self-contained unit tests locking down the model and IPA results.
%
%   Run from the repository root after setup:
%       setup; unitTests
%
%   Three kinds of checks:
%     * analytic  - closed-form answers (hand-derived),
%     * golden    - values recorded from the current implementation
%                   (change them only on purpose, after verifying the change),
%     * invariant - finite differences, centralised == decentralised.
%   Errors out if any check fails.

nFail = 0;  nTot = 0;

%% ---- model building blocks (analytic) ---------------------------------
% sensingSegment: pieces 1 | 2 | 3 | 4 around x = 10, r = 2
chk('sensingSegment out left',       sensingSegment(10, 2, 7,  1) == 1);
chk('sensingSegment left of target', sensingSegment(10, 2, 9,  1) == 2);
chk('sensingSegment right of target',sensingSegment(10, 2, 11, 1) == 3);
chk('sensingSegment out right',      sensingSegment(10, 2, 13, 1) == 4);
chk('sensingSegment on kink x (u>=0 enters 3)', sensingSegment(10, 2, 10, 1) == 3);
chk('sensingSegment on kink x (u<0 enters 2)',  sensingSegment(10, 2, 10, -1) == 2);
chk('sensingSegment vectorised', isequal(sensingSegment(10, 2, [7 9 11 13], [1 1 1 1]), [1 2 3 4]));

% sensingProfile: p(t) = a + b t
[a, b] = sensingProfile(10, 2, 9, 1, 2);      % 1 away, approaching
chk('sensingProfile seg 2', abs(a - 0.5) < 1e-15 && abs(b - 0.5) < 1e-15);
[a, b] = sensingProfile(10, 2, 11, 1, 3);     % 1 away, receding
chk('sensingProfile seg 3', abs(a - 0.5) < 1e-15 && abs(b + 0.5) < 1e-15);
[a, b] = sensingProfile(10, 2, 0, 1, 1);
chk('sensingProfile out of range', a == 0 && b == 0);

% uncertaintyRate: dR/dt = A - B*P
chk('uncertaintyRate no agent', isequal(uncertaintyRate(1, 5, 2, 10, [], [], []), 1));
rate = uncertaintyRate(1, 5, 2, 10, 10, 0, 3);          % parked on target: p = 1
chk('uncertaintyRate parked on target', abs(polyval(rate, 0) - (1 - 5)) < 1e-14 && numel(rate) <= 2 && ...
    abs(polyval(rate, 7) - (1 - 5)) < 1e-14);
rate = uncertaintyRate(1, 5, 2, 10, [9 11], [0 0], [2 3]);  % two agents, p = 0.5 each: P = 0.75
chk('uncertaintyRate two agents', abs(polyval(rate, 0) - (1 - 5*0.75)) < 1e-14);

% firstPositiveRoot
chk('firstPositiveRoot real roots', abs(firstPositiveRoot([1 -3 2]) - 1) < 1e-12);
chk('firstPositiveRoot linear',     abs(firstPositiveRoot([-2 1]) - 0.5) < 1e-12);
chk('firstPositiveRoot complex',    isinf(firstPositiveRoot([1 0 1])));
chk('firstPositiveRoot constant',   isinf(firstPositiveRoot(3)));
chk('firstPositiveRoot negative roots only', isinf(firstPositiveRoot([1 3 2])));
chk('firstPositiveRoot cubic', abs(firstPositiveRoot(conv([1 -2], conv([1 -3], [1 -4]))) - 2) < 1e-8);

% updateUncertainty
[Rn, aR] = updateUncertainty(0.8, 5, 2, 10, 1, 0, 1, 1, 0, 2);   % nobody in range
chk('updateUncertainty growth only', abs(Rn - 2.6) < 1e-14 && abs(aR - (1*2 + 0.8*2)) < 1e-14);
[Rn, aR] = updateUncertainty(1, 5, 2, 10, 1, 10, 0, 3, 1, 0.1);   % parked on target
chk('updateUncertainty depleting', abs(Rn - (1 - 4*0.1)) < 1e-14 && abs(aR - (0.1 - 4*0.1^2/2)) < 1e-14);
[Rn, aR] = updateUncertainty(1, 5, 2, 10, 0, 10, 0, 3, 1, 3);     % R = 0 stays 0 under saturation
chk('updateUncertainty R=0 clamped', Rn == 0 && aR == 0);

% depletionTime / nextEventTime
t = depletionTime(1, 5, 2, 10, 1, 10, 0, 3, 1);
chk('depletionTime parked', abs(t - 1/4) < 1e-12);
t = depletionTime(1, 5, 2, 10, 1, 0, 1, 1, 0);
chk('depletionTime nobody sensing', isinf(t));
dt = nextEventTime(1, 5, 2, 10, 1, 7, 1, 1, 0);          % crosses x-r = 8 in 1
chk('nextEventTime geometry crossing', abs(dt - 1) < 1e-12);
dt = nextEventTime(1, 5, 2, 10, 1, 10, 0, 3, 1);         % parked: depletion at 1/4
chk('nextEventTime saturation', abs(dt - 0.25) < 1e-12);
dt = nextEventTime(1, 5, 2, 10, 0, 10, 0, 3, 1);         % R = 0 and A <= B*P: nothing happens
chk('nextEventTime saturated, nothing happens', isinf(dt));

%% ---- trajectory helpers ------------------------------------------------
chk('switchTimes', isequal(switchTimes([5 2], [1 1], 0), [5 6 9 10]));
[th, W] = initTrajectory(5, 15, 0.5, 6, 'sweep', [5 10 15]);
chk('initTrajectory sweep', isequal(th, [5 10 15 10 5 10]) && all(W == 0.5));
chk('switchTimes single point, column input', isequal(switchTimes([4]', [2]', 1), [3 5]));
th = initTrajectory(5, 15, 1, 5, 'sweep', [5 15]);
chk('initTrajectory sweep, two targets', isequal(th, [5 15 5 15 5]));
th = initTrajectory(2, 8, 0.5, 5, 'oscillate', []);
chk('initTrajectory oscillate', isequal(th, [8 2 8 2 8]));
chk('initTrajectory fewTargets error', errid(@() initTrajectory(5, 6, 1, 5, 'sweep', [5 10 15]), 'initTrajectory:fewTargets'));
chk('initTrajectory badSize error',    errid(@() initTrajectory(5, 15, 1, 0, 'sweep', [5 10 15]), 'initTrajectory:badSize'));
chk('initTrajectory badPattern error',    errid(@() initTrajectory(5, 15, 1, 5, 'bogus', [5 10 15]), 'initTrajectory:badPattern'));

%% ---- ipaGradient: analytic cases -------------------------------------
Q = problem(20, 60, 10);
[gT, gW, J] = ipaGradient(0, 1e9, Q, 0, 1);             % agent never reaches the target
chk('ipa far agent: J = R0 + A T/2', abs(J - (1 + 60/2)) < 1e-12 && gT == 0 && gW == 0);
[gT, gW, J] = ipaGradient(10, 1e9, Q, 10, 1);           % parked: R hits 0 at 1/4, stays 0
chk('ipa parked agent: J = R0^2/(2(B-A))/T', abs(J - 0.125/60) < 1e-14 && gT == 0 && gW == 0);
chk('ipa shortTrajectory error', errid(@() ipaGradient(10, 1, Q, 10, 1), 'ipaGradient:shortTrajectory'));

%% ---- ipaGradient: golden values (recorded from the current code) ------
P = problem(20, 60, [5 7 9 13 15]);
[th, W] = initTrajectory(5, 15, 0.5, 40, 'sweep', P.tar);
[gT, gW, J] = ipaGradient(th, W, P, 0, 1);
chk('golden 1 agent: J',      abs(J - 52.3606262469) < 1e-8);
chk('golden 1 agent: |gT|',   abs(norm(gT) - 5.65925291044) < 1e-8);
chk('golden 1 agent: |gW|',   abs(norm(gW) - 4.02044793541) < 1e-8);
chk('golden 1 agent: gT(1:4)', maxdiff(gT(1:4), [-0.0663293671048 -0.582291666667 0 -0.942708333333]) < 1e-9);
chk('golden 1 agent: gW(1:4)', maxdiff(gW(1:4), [0.805119328415 1.52230186 -0.317017951786 1.13520287456]) < 1e-9);

[t1, w1] = initTrajectory(5, 10, 0.5, 40, 'sweep', P.tar);
[t2, w2] = initTrajectory(10, 15, 0.5, 40, 'sweep', P.tar);
th2 = [t1; t2];  W2 = [w1; w2];
[gT, gW, J] = ipaGradient(th2, W2, P, [0 0], [1 1]);
chk('golden 2 agents: J',    abs(J - 11.3506378455) < 1e-8);
chk('golden 2 agents: |gT|', abs(norm(gT) - 0.70703757552) < 1e-8);
chk('golden 2 agents: |gW|', abs(norm(gW) - 0.628423282299) < 1e-8);
chk('golden 2 agents: gT(:,1:3)', maxdiff(gT(:,1:3), [-0.0427042643229 -0.0327690972222 0.157810485835; ...
                                                      -0.174379252143 -0.203527213718 -0.40755272224]) < 1e-9);
chk('golden 2 agents: gW(:,1:3)', maxdiff(gW(:,1:3), [-0.0295990668403 0.0724714406271 0.0789052429175; ...
                                                      0.168670068381 -0.101763606859 0.168670068381]) < 1e-9);

%% ---- invariants ----------------------------------------------------
% centralised == decentralised (Theorem 1)
[cT, cW, cJ] = ipaGradient(th2, W2, P, [0 0], [1 1]);
[dT, dW, dJ] = ipaGradient(th2, W2, P, [0 0], [1 1], struct('mode', 'decentralized'));
chk('decentralized == centralized (2 agents)', abs(cJ - dJ) < 1e-12 && maxdiff(cT, dT) < 1e-10 && maxdiff(cW, dW) < 1e-10);

% finite differences of J (central, eps = 1e-5) vs IPA, at a trajectory whose
% switching points are off the targets (on a target the sensing kink makes
% dp/ds ambiguous, see onTargetRule)
thj = th2 + 0.3*sin(1:size(th2, 2)) .* ones(2, 1);
[jT, jW] = ipaGradient(thj, W2, P, [0 0], [1 1]);
epsFD = 1e-5;  errT = 0;  errW = 0;
for n = 1:2
    for k = 1:3
        thp = thj; thm = thj; thp(n,k) = thp(n,k) + epsFD; thm(n,k) = thm(n,k) - epsFD;
        [~, ~, Jp] = ipaGradient(thp, W2, P, [0 0], [1 1]);
        [~, ~, Jm] = ipaGradient(thm, W2, P, [0 0], [1 1]);
        errT = max(errT, abs((Jp - Jm)/(2*epsFD) - jT(n,k)));
        Wp = W2; Wm = W2; Wp(n,k) = Wp(n,k) + epsFD; Wm(n,k) = Wm(n,k) - epsFD;
        [~, ~, Jp] = ipaGradient(thj, Wp, P, [0 0], [1 1]);
        [~, ~, Jm] = ipaGradient(thj, Wm, P, [0 0], [1 1]);
        errW = max(errW, abs((Jp - Jm)/(2*epsFD) - jW(n,k)));
    end
end
chk(sprintf('IPA vs finite differences (2 agents), err theta=%.1e W=%.1e', errT, errW), errT < 1e-5 && errW < 1e-5);

% gradient is zero beyond the switching points the agents actually reach
chk('gradient zero for unreached switching points', all(all(cT(:, end-3:end) == 0)) && all(all(cW(:, end-3:end) == 0)));

%% ---- time-stepped simulation used by the animation ----------------------
Ps = exampleParams();  Ps.T = 60;
[thS, WS] = initTrajectory(5, 40, 0.5, 60, 'sweep', Ps.tar);
[~, ~, ~, Jsim] = simulateLine(Ps, thS, WS, 0, 0.01);
[~, ~, Jex] = ipaGradient(thS, WS, Ps, 0, 1);
chk(sprintf('simulateLine J %.4f vs exact %.4f', Jsim(end), Jex), abs(Jsim(end) - Jex) < 2e-3 * Jex);

chk('decentralized demo reports post-update costs', checkDemoCosts());
fprintf('\n%d / %d unit tests passed\n', nTot - nFail, nTot);
if nFail > 0, error('unitTests:failed', '%d unit test(s) failed', nFail); end
fprintf('ALL UNIT TESTS PASSED\n');

    function chk(name, ok)
        nTot = nTot + 1;
        if ~ok, nFail = nFail + 1; fprintf('FAIL: %s\n', name); else, fprintf('ok:   %s\n', name); end
    end
end

function P = problem(L, T, tar)
% Unit-rate targets (A = R0 = 1) on [0, L], r = 2, B = 5.
P.L = L;  P.T = T;  P.r = 2;  P.B = 5;  P.tar = tar;
P.A = zeros(1, L+1);  P.A(tar+1) = 1;
P.R0 = P.A;
end

function d = maxdiff(a, b)
d = max(abs(a(:) - b(:)));
end

function ok = errid(f, id)
% true if calling f() raises an error with identifier id
ok = false;
try
    f();
catch e
    ok = strcmp(e.identifier, id);
end
end

function ok = checkDemoCosts()
numIter = 1; animate = false;
runDecentralizedDemo;
ok = max(abs(costHistory(:, end) - [33.4617; 33.4617; 33.2269])) < 5e-5;
end

function ellipseTests()
%ELLIPSETESTS  Tests of the elliptical-trajectory scenario: analytic, brute-force, finite-difference, golden.
%
%   Run from matlab/ after setup:   setup; ellipseTests
%
%   The golden values are shared with python/tests/test_plane2d.py; change them only together.
%   Errors out if any check fails.

nFail = 0;  nTot = 0;
parameterShift = [0.13 -0.07 0.11 0.05 0.02; -0.09 0.10 -0.06 0.04 0.03];
theta = ellipseExampleParameters() + parameterShift;

%% targets nobody senses grow linearly: J = sum R0 + A T / 2, gradient 0
P = ellipseProblem(20, [0 0; 1 2], [1 2], 5, [1 3], 1, 0);
result = runEllipseEuler(P, [50 50 2 1 0.3]);
chk(sprintf('unsensed targets: J = %.6f', result.J), abs(result.J - (4 + 3 * 20 / 2)) < 1e-10 && all(result.grad(:) == 0));

for dt = [0.1 0.3 2]
    Q = ellipseProblem(1, [0 0], 1, 5, 1, 1, 0);
    out = runEllipseEuler(Q, [50 50 1 1 0], struct('timeStep', dt, 'trace', true));
    chk(sprintf('exact horizon and cost, dt = %g', dt), out.t(end) == 1 && all(diff(out.t) > 0) ...
        && numel(out.t) == ceil(1/dt) + 1 && abs(out.J - 1.5) < 1e-12 && abs(out.R(end) - 2) < 1e-12 ...
        && norm(reshape(out.s(end, 1, :), 1, 2) - 50 - [cos(1) sin(1)]) < 1e-12);
end

%% cost against an independent time-stepped simulation, converging with the time step
P = ellipseExampleProblem(40);
costBruteForce = bruteForceCost(P, theta, 1e-3);
errorCoarse = abs(runEllipseEuler(P, theta, struct('gradient', false, 'timeStep', 0.1)).J - costBruteForce) / costBruteForce;
errorFine = abs(runEllipseEuler(P, theta, struct('gradient', false, 'timeStep', 0.01)).J - costBruteForce) / costBruteForce;
chk(sprintf('cost vs brute force: relative error %.1e (dt 0.1), %.1e (dt 0.01)', errorCoarse, errorFine), ...
    errorCoarse < 1e-2 && errorFine < 2e-3 && errorFine < errorCoarse);

%% IPA gradient (with the phase dependence on a and b) against central finite differences of the Euler cost
P = ellipseExampleProblem(60);
grad = runEllipseEuler(P, theta).grad;
fdGrad = P.T * finiteDifference(P, theta);
tolerance = 1e-4 * abs(fdGrad(:)) + 1e-2;
chk(sprintf('IPA gradient vs finite differences (max abs err %.1e)', max(abs(grad(:) - fdGrad(:)))), all(abs(grad(:) - fdGrad(:)) < tolerance));

%% decentralized gradient: same cost, different gradient
P = ellipseExampleProblem(30);
twoEllipses = [5.13 4.93 6.61 5.05 0.02; 14.91 15.10 6.44 5.04 pi / 2 + 0.03];
central = runEllipseEuler(P, twoEllipses);  decentral = runEllipseEuler(P, twoEllipses, struct('decentralized', true));
chk('decentralized: same cost, different finite gradient', decentral.J == central.J && all(isfinite(decentral.grad(:))) && max(abs(decentral.grad(:) - central.grad(:))) > 1e-6);

%% flags and trace
P = ellipseExampleProblem(30);
noGradient = runEllipseEuler(P, theta, struct('gradient', false));
chk('gradient flag', ~isfield(noGradient, 'grad') && noGradient.J == runEllipseEuler(P, theta).J);
traced = runEllipseEuler(P, theta, struct('trace', true));
chk('trace: R >= 0 and sizes', all(traced.R(:) >= 0) && size(traced.R, 1) == numel(traced.t) && size(traced.R, 2) == 8 ...
    && isequal(size(traced.s), [numel(traced.t) 2 2]) && traced.t(end) == 30);

%% optimisation decreases the cost
P = ellipseExampleProblem(60);
[thetaOptimised, costHistory] = optimizeEllipses(P, ellipseExampleParameters(), struct('iter', 60, 'step', 1e-3, 'alpha', 1));
chk(sprintf('optimisation: J %.1f -> %.1f', costHistory(1), costHistory(end)), costHistory(end) < 0.6 * costHistory(1) && all(isfinite(thetaOptimised(:))));

chk('demo reports post-update ellipse cost', checkDemoCost());

%% golden values (shared with Python)
golden = runEllipseEuler(ellipseExampleProblem(150), theta);
goldenJ = 565.162241862648;  goldenGradientNorm = 6357.791824061957;
chk(sprintf('golden J %.12f', golden.J), abs(golden.J - goldenJ) < 1e-9 * goldenJ);
chk(sprintf('golden gradient norm %.10f', norm(golden.grad(:))), abs(norm(golden.grad(:)) - goldenGradientNorm) < 1e-9 * goldenGradientNorm);

fprintf('\n%d / %d ellipse tests passed\n', nTot - nFail, nTot);
if nFail > 0, error('ellipseTests:failed', '%d ellipse test(s) failed', nFail); end
disp('ALL ELLIPSE TESTS PASSED');

    function chk(msg, ok)
        nTot = nTot + 1;
        if ok, fprintf('ok:   %s\n', msg); else, fprintf('FAIL: %s\n', msg); nFail = nFail + 1; end
    end
end

function derivative = finiteDifference(P, theta)
derivative = zeros(size(theta));
for index = 1:numel(theta)
    perturbation = zeros(size(theta));  perturbation(index) = 1e-6;
    costUp = runEllipseEuler(P, theta + perturbation, struct('gradient', false)).J;
    costDown = runEllipseEuler(P, theta - perturbation, struct('gradient', false)).J;
    derivative(index) = (costUp - costDown) / 2e-6;
end
end

function cost = bruteForceCost(P, theta, dt)
anomaly = P.rho0;  uncertainty = P.R0;  total = 0;
semiMajor = theta(:, 3)';  semiMinor = theta(:, 4)';
for k = 1:round(P.T / dt)
    arcRate = sqrt(semiMajor .^ 2 .* sin(anomaly) .^ 2 + semiMinor .^ 2 .* cos(anomaly) .^ 2);
    midAnomaly = anomaly + 0.5 * dt ./ arcRate;
    [posX, posY] = ellipsePoints(theta, midAnomaly);
    distance = sqrt((P.x(:, 1) - posX) .^ 2 + (P.x(:, 2) - posY) .^ 2);            % numTargets x numAgents
    detection = 1 - prod(1 - max(0, 1 - distance / P.r), 2);
    newUncertainty = max(0, uncertainty + (P.A' - P.B' .* detection)' * dt);
    total = total + 0.5 * sum(uncertainty + newUncertainty) * dt;
    uncertainty = newUncertainty;
    midArcRate = sqrt(semiMajor .^ 2 .* sin(midAnomaly) .^ 2 + semiMinor .^ 2 .* cos(midAnomaly) .^ 2);
    anomaly = anomaly + dt ./ midArcRate;
end
cost = total / P.T;
end

function ok = checkDemoCost()
numIter = 1; headless = true;
runEllipseDemo;
expected = runEllipseEuler(P, theta, struct('gradient', false));
ok = numel(costHistory) == 2 && costHistory(end) == expected.J;
end

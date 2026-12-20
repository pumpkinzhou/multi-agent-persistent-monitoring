function out = runEllipseEuler(P, theta, opts)
%RUNELLIPSEEULER  Time-stepped (explicit Euler) cost and IPA gradient for elliptical trajectories.
%
%   out = runEllipseEuler(P, theta, opts)
%
%   theta is N x 5, [X Y a b phi] per agent.  opts (all optional): timeStep (0.1), gradient (true),
%   trace (false), decentralized (false: when R_i reaches 0 the derivatives of all agents are reset; true: only those
%   of the agents within the sensing range r of target i).  out: J, grad (N x 5) and with trace = true
%   t ((K+1) x 1), R ((K+1) x M), s ((K+1) x N x 2).
%
%   On each interval of length dt (shortened at T): R_i <- max(R_i + (A_i - B_i P_i) * dt, 0), R_i' <-
%   R_i' + (dR_i/dt)' * dt (reset while R_i is 0), and the phase advances by
%   rho <- rho + dt / sqrt(a^2 sin^2 rho + b^2 cos^2 rho).  The path derivative includes that
%   the phase of an agent moving at unit speed depends on a and b: the sensitivities d rho/da and
%   d rho/db are propagated with the phase.  out.grad is
%   the sum of int sum_i R_i' dt, i.e. T times dJ/dTheta; it is not divided by T.  For the centralized
%   gradient it equals T times the finite-difference derivative of the computed cost.

if nargin < 3, opts = struct(); end
timeStep      = getOpt(opts, 'timeStep', 0.1);
wantGradient  = getOpt(opts, 'gradient', true);
wantTrace     = getOpt(opts, 'trace', false);
decentralized = getOpt(opts, 'decentralized', false);
numAgents = P.numAgents;  numTargets = P.numTargets;
if ~isfinite(timeStep) || timeStep <= 0 || ~isfinite(P.T) || P.T <= 0
    error('runEllipseEuler:badTime', 'timeStep and T must be positive and finite');
end
times = (0:timeStep:P.T)';
times = [times(times < P.T); P.T];
numSteps = numel(times) - 1;
semiMajor = theta(:, 3)';  semiMinor = theta(:, 4)';  orientation = theta(:, 5)';
cosOri = cos(orientation);  sinOri = sin(orientation);
phase = P.rho0;
phaseByA = zeros(1, numAgents);  phaseByB = zeros(1, numAgents);   % d rho / d a, d rho / d b
uncertainty = P.R0;                                  % 1 x M
uncertaintyGrad = zeros(numTargets, numAgents, 5);
cost = 0;
costGrad = zeros(numAgents, 5);
if wantTrace
    out.t = times;
    out.R = zeros(numSteps + 1, numTargets);  out.R(1, :) = uncertainty;
    out.s = zeros(numSteps + 1, numAgents, 2);
    [posX, posY] = ellipsePoints(theta, phase);
    out.s(1, :, 1) = posX;  out.s(1, :, 2) = posY;
end
% Use the same trapezoidal weights for the cost and its derivative.
for k = 1:numSteps
    dt = times(k + 1) - times(k);
    [posX, posY] = ellipsePoints(theta, phase);      % 1 x N at t_k
    offsetX = posX - P.x(:, 1);  offsetY = posY - P.x(:, 2);          % agent minus target, M x N
    distance = sqrt(offsetX .^ 2 + offsetY .^ 2);
    missProb = 1 - max(0, 1 - distance / P.r);
    sensingProb = 1 - prod(missProb, 2)';            % 1 x M
    previousTotal = sum(uncertainty);
    uncertainty = max(uncertainty + (P.A - P.B .* sensingProb) * dt, 0);
    if wantGradient
        missProbOfOthers = ones(numTargets, numAgents);
        for j = 1:numAgents
            others = missProb;  others(:, j) = [];
            missProbOfOthers(:, j) = prod(others, 2);
        end
        sensed = distance < P.r;
        safeDistance = distance;  safeDistance(distance == 0) = dt / 10;   % guard at distance 0
        weight = zeros(numTargets, numAgents);
        maxReduction = P.B(:) .* ones(1, numAgents);                     % M x N
        weight(sensed) = maxReduction(sensed) .* missProbOfOthers(sensed) ./ (P.r * safeDistance(sensed));
        dx = offsetX .* weight;  dy = offsetY .* weight;                 % M x N
        cosPhase = cos(phase);  sinPhase = sin(phase);
        rateGrad = zeros(numTargets, numAgents, 5);
        rateGrad(:, :, 1) = dx;
        rateGrad(:, :, 2) = dy;
        rateGrad(:, :, 3) = cosPhase .* (cosOri .* dx + sinOri .* dy);
        rateGrad(:, :, 4) = sinPhase .* (-sinOri .* dx + cosOri .* dy);
        rateGrad(:, :, 5) = (-semiMajor .* cosPhase .* sinOri - semiMinor .* sinPhase .* cosOri) .* dx ...
                          + (semiMajor .* cosPhase .* cosOri - semiMinor .* sinPhase .* sinOri) .* dy;
        tangentX = -semiMajor .* sinPhase .* cosOri - semiMinor .* cosPhase .* sinOri;
        tangentY = -semiMajor .* sinPhase .* sinOri + semiMinor .* cosPhase .* cosOri;
        alongPath = dx .* tangentX + dy .* tangentY;                     % M x N: d(dR_i/dt)/d rho
        rateGrad(:, :, 3) = rateGrad(:, :, 3) + alongPath .* phaseByA;
        rateGrad(:, :, 4) = rateGrad(:, :, 4) + alongPath .* phaseByB;
        previousGrad = sum(uncertaintyGrad, 1);
        uncertaintyGrad = uncertaintyGrad + rateGrad * dt;
        depleted = (uncertainty(:) == 0) * ones(1, numAgents);           % M x N
        if decentralized, reset = depleted & sensed; else, reset = depleted == 1; end
        uncertaintyGrad(repmat(reset, [1 1 5])) = 0;
        costGrad = costGrad + 0.5 * dt * reshape(previousGrad + sum(uncertaintyGrad, 1), numAgents, 5);
    end
    cost = cost + 0.5 * dt * (previousTotal + sum(uncertainty));
    sinP = sin(phase);  cosP = cos(phase);
    speedTerm = semiMajor .^ 2 .* sinP .^ 2 + semiMinor .^ 2 .* cosP .^ 2;
    if wantGradient
        rateByPhase = -(semiMajor .^ 2 - semiMinor .^ 2) .* sinP .* cosP .* speedTerm .^ -1.5;
        phaseByA = phaseByA + dt * (rateByPhase .* phaseByA - semiMajor .* sinP .^ 2 .* speedTerm .^ -1.5);
        phaseByB = phaseByB + dt * (rateByPhase .* phaseByB - semiMinor .* cosP .^ 2 .* speedTerm .^ -1.5);
    end
    phase = phase + dt ./ sqrt(speedTerm);
    if wantTrace
        out.R(k + 1, :) = uncertainty;
        [posX, posY] = ellipsePoints(theta, phase);
        out.s(k + 1, :, 1) = posX;  out.s(k + 1, :, 2) = posY;
    end
end
out.J = cost / P.T;
if wantGradient, out.grad = costGrad; end
end

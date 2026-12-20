function [theta, W, costHistory] = optimizeTrajectories(theta, W, P, s0, u0, opts)
%OPTIMIZETRAJECTORIES  Gradient descent on (theta, W) using IPA gradients.
%
%   [theta, W, costHistory] = optimizeTrajectories(theta, W, P, s0, u0, opts)
%
%   opts fields (all optional)
%     iter       number of iterations                    (default 200)
%     stepTheta  base step for theta; iteration i uses
%                stepTheta*(1/i)^alphaDecay              (default 1)
%     alphaDecay step-size decay exponent                (default 0.9)
%     stepW      step for the dwell times                (default 0.02)
%     minW       lower bound on dwell times              (default 0.01)
%     bounds     [lo hi] clamp for theta during the first `clampIters`
%                iterations                              (default: none)
%     clampIters                                         (default 10)
%     verbose    print progress every `verbose` iterations (default 0 = off)
%     ipa        options struct passed to ipaGradient (e.g. struct('mode','decentralized'))
%
%   costHistory(i) is the cost J evaluated at the start of iteration i.

if nargin < 6, opts = struct(); end
iter       = getOpt(opts, 'iter', 200);
stepTheta  = getOpt(opts, 'stepTheta', 1);
alphaDecay = getOpt(opts, 'alphaDecay', 0.9);
stepW      = getOpt(opts, 'stepW', 0.02);
minW       = getOpt(opts, 'minW', 0.01);
bounds     = getOpt(opts, 'bounds', []);
clampIters = getOpt(opts, 'clampIters', 10);
verbose    = getOpt(opts, 'verbose', 0);
ipaOpts    = getOpt(opts, 'ipa', struct());

costHistory = zeros(1, iter);
for i = 1:iter
    [gradTheta, gradW, J] = ipaGradient(theta, W, P, s0, u0, ipaOpts);

    theta = theta - (1/i)^alphaDecay * stepTheta * gradTheta;
    W     = max(minW, W - stepW * gradW);

    if ~isempty(bounds) && i < clampIters
        theta = min(max(theta, bounds(1)), bounds(2));
    end

    costHistory(i) = J;
    if verbose && mod(i, verbose) == 0
        fprintf('iter %d  J = %.6f\n', i, J);
    end
end
end

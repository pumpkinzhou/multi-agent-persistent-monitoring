function [theta, W, costHistory] = optimizeGraph(theta, W, P, lineOf, s0, u0, opts)
%OPTIMIZEGRAPH  Gradient descent on (theta, W) with the graph IPA gradient.
%
%   [theta, W, costHistory] = optimizeGraph(theta, W, P, lineOf, s0, u0, opts)
%
%   opts fields (all optional)
%     iter       number of iterations                          (default 200)
%     stepTheta  base step; iteration i uses stepTheta*(1/i)^alphaDecay (default 0.01)
%     alphaDecay                                               (default 1)
%     stepW      step for the dwell times                      (default 0.02)
%     minW       lower bound on dwell times                    (default 0)
%     bounds     N x 2 [lo hi] per agent, clamps theta during the first
%                clampIters-1 iterations                       (default: none)
%     clampIters                                               (default 20)
%     verbose    print progress every `verbose` iterations     (default 0)
%     ipa        options struct for ipaGradientGraph (maxDt, onTargetRule)
%
%   costHistory(i) is J at the start of iteration i.

if nargin < 7, opts = struct(); end
iter       = getOpt(opts, 'iter', 200);
stepTheta  = getOpt(opts, 'stepTheta', 0.01);
alphaDecay = getOpt(opts, 'alphaDecay', 1);
stepW      = getOpt(opts, 'stepW', 0.02);
minW       = getOpt(opts, 'minW', 0);
bounds     = getOpt(opts, 'bounds', []);
clampIters = getOpt(opts, 'clampIters', 20);
verbose    = getOpt(opts, 'verbose', 0);
ipaOpts    = getOpt(opts, 'ipa', struct());

% Physical limits still apply after the temporary target-span bounds expire.
lengths = P.len(lineOf(:));
theta = min(max(theta, 0), lengths);
% Preserve the initial direction for starts inside a segment.
firstMin = zeros(size(lengths));  firstMax = lengths;
firstMin(u0 > 0) = s0(u0 > 0);
firstMax(u0 < 0) = s0(u0 < 0);
costHistory = zeros(1, iter);
for i = 1:iter
    [gT, gW, J] = ipaGradientGraph(theta, W, P, lineOf, s0, u0, ipaOpts);
    theta = theta - (1/i)^alphaDecay * stepTheta * gT;
    W = max(minW, W - stepW * gW);
    if ~isempty(bounds) && i < clampIters
        theta = min(max(theta, bounds(:, 1)), bounds(:, 2));
    end
    theta = min(max(theta, 0), lengths);
    theta(:, 1) = min(max(theta(:, 1), firstMin), firstMax);
    costHistory(i) = J;
    if verbose && mod(i, verbose) == 0
        fprintf('iter %d  J = %.6f\n', i, J);
    end
end
end

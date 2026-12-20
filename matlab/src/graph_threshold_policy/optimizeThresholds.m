function [theta, costHistory] = optimizeThresholds(P, theta, opts)
%OPTIMIZETHRESHOLDS  Gradient descent on the thresholds, equation (33) of the paper.
%
%   [theta, costHistory] = optimizeThresholds(P, theta, opts)
%
%   theta <- max(theta - (1/l)^alpha * step * grad J, 0).  opts (all optional): iter (300),
%   step (1), alpha (0.5), verbose (0, print every `verbose` iterations).

if nargin < 3, opts = struct(); end
iter    = getOpt(opts, 'iter', 300);
step    = getOpt(opts, 'step', 1);
alpha   = getOpt(opts, 'alpha', 0.5);
verbose = getOpt(opts, 'verbose', 0);
costHistory = zeros(1, iter);
for l = 1:iter
    r = runThreshold(P, theta);
    costHistory(l) = r.J;
    theta = max(theta - (1 / l)^alpha * step * r.grad, 0);
    if verbose && mod(l, verbose) == 0, fprintf('iter %d  J = %.6f\n', l, r.J); end
end
end

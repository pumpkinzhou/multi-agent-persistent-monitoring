function [theta, costHistory] = optimizeEllipses(P, theta, opts)
%OPTIMIZEELLIPSES  Gradient descent on the ellipse parameters.
%
%   [theta, costHistory] = optimizeEllipses(P, theta, opts)
%
%   theta <- theta - (1/iteration)^alpha * step * scale .* grad, with the gradient of runEllipseEuler.
%   opts (all optional): iter (300), step (1e-4), alpha (0.7), scale (1 x 5 factors for [X Y a b phi],
%   default ones), verbose (0), decentralized (false, see runEllipseEuler), timeStep (0.1).

if nargin < 3, opts = struct(); end
iter    = getOpt(opts, 'iter', 300);
step    = getOpt(opts, 'step', 1e-4);
alpha   = getOpt(opts, 'alpha', 0.7);
scale   = getOpt(opts, 'scale', ones(1, 5));
verbose = getOpt(opts, 'verbose', 0);
simulationOptions = struct('decentralized', getOpt(opts, 'decentralized', false), 'timeStep', getOpt(opts, 'timeStep', 0.1));
costHistory = zeros(1, iter);
for iteration = 1:iter
    result = runEllipseEuler(P, theta, simulationOptions);
    costHistory(iteration) = result.J;
    theta = theta - (1 / iteration)^alpha * step * (ones(P.numAgents, 1) * scale) .* result.grad;
    if verbose && mod(iteration, verbose) == 0, fprintf('iter %d  J = %.6f\n', iteration, result.J); end
end
end

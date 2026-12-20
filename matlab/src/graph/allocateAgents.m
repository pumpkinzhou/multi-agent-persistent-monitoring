function results = allocateAgents(P, numAgents, opts)
%ALLOCATEAGENTS  Optimise every allocation of identical agents to the lines, rank by cost.
%
%   results = allocateAgents(P, numAgents, opts)
%
%   opts (optional): iter (300), stepTheta (0.01), stepW (0.02), clampIters (20),
%   maxSwitch (100), w0 (0.5), allocations (rows; default all compositions),
%   verbose (0/1), ipa (options for ipaGradientGraph).
%
%   Returns a struct array sorted by final cost J (best first) with fields counts,
%   J, Jinit, theta, W, lineOf, s0, u0, history.

if nargin < 3, opts = struct(); end
maxSwitch = getOpt(opts, 'maxSwitch', 100);
w0        = getOpt(opts, 'w0', 0.5);
verbose   = getOpt(opts, 'verbose', 0);
ipaOpts   = getOpt(opts, 'ipa', struct());
alloc = getOpt(opts, 'allocations', compositions(numAgents, P.numLines));
oo = struct('iter', getOpt(opts, 'iter', 300), 'stepTheta', getOpt(opts, 'stepTheta', 0.01), ...
            'stepW', getOpt(opts, 'stepW', 0.02), 'clampIters', getOpt(opts, 'clampIters', 20), ...
            'ipa', ipaOpts);
results = struct('counts', {}, 'J', {}, 'Jinit', {}, 'theta', {}, 'W', {}, 'lineOf', {}, ...
                 's0', {}, 'u0', {}, 'history', {});
for a = 1:size(alloc, 1)
    counts = alloc(a, :);
    [th, W, lineOf, s0, u0, bounds] = defaultTrajectories(P, counts, maxSwitch, w0);
    oo.bounds = bounds;
    [th, W, hist] = optimizeGraph(th, W, P, lineOf, s0, u0, oo);
    [~, ~, J] = ipaGradientGraph(th, W, P, lineOf, s0, u0, ipaOpts);
    results(end+1) = struct('counts', counts, 'J', J, 'Jinit', hist(1), 'theta', th, 'W', W, ...
                            'lineOf', lineOf, 's0', s0, 'u0', u0, 'history', hist);  %#ok<AGROW>
    if verbose
        fprintf('allocation [%s]: J %.3f -> %.3f\n', num2str(counts), hist(1), J);
    end
end
[~, order] = sort([results.J]);
results = results(order);
end

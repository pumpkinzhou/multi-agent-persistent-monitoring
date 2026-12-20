function [theta, W, lineOf, s0, u0, bounds] = defaultTrajectories(P, counts, maxSwitch, w0)
%DEFAULTTRAJECTORIES  Initial sweeps for an allocation counts = [n_1 ... n_L].
%
%   On every line the first agent starts at s = 0 moving forward and sweeps the
%   projections of the targets it can sense; the second agent starts at the far end
%   of the line (s = length, u = -1) and sweeps in the opposite order; further agents
%   alternate.  bounds (N x 2) are the theta limits [min max] of the agent's line.

if nargin < 3, maxSwitch = 100; end
if nargin < 4, w0 = 0.5; end
theta = [];  W = [];  lineOf = [];  s0 = [];  u0 = [];  bounds = [];
for l = 1:numel(counts)
    tp = unique(P.closest(l, P.segmentDistance(l, :) < P.r));
    if numel(tp) < 2
        error('defaultTrajectories:fewTargets', 'line %d has fewer than two distinct reachable sweep positions', l);
    end
    for k = 1:counts(l)
        if mod(k, 2) == 1, order = tp; else, order = fliplr(tp); end
        [t, w] = initTrajectory(min(tp), max(tp), w0, maxSwitch, 'sweep', order);
        theta(end+1, :) = t;  W(end+1, :) = w;                  %#ok<AGROW>
        lineOf(end+1) = l;                                       %#ok<AGROW>
        if mod(k, 2) == 1, s0(end+1) = 0;  u0(end+1) = 1;        %#ok<AGROW>
        else, s0(end+1) = P.len(l);  u0(end+1) = -1; end         %#ok<AGROW>
        bounds(end+1, :) = [min(tp), max(tp)];                   %#ok<AGROW>
    end
end
end

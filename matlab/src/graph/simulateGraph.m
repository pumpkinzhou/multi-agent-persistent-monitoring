function [t, xy, R, J] = simulateGraph(P, result, dt)
%SIMULATEGRAPH  Euler simulation of the uncertainties for an allocation result.
%
%   [t, xy, R, J] = simulateGraph(P, result, dt)
%
%   result: a struct with theta, W, lineOf, s0 (as returned by allocateAgents).
%   Returns times t (1 x nt), planar agent positions xy (N x 2 x nt), target
%   uncertainties R (nt x n) and the running cost J(t) = 1/t int_0^t sum_i R_i
%   (1 x nt).  Accuracy is O(dt); use ipaGradientGraph for the exact cost.

if nargin < 3, dt = 0.01; end
t = 0:dt:P.T;
nt = numel(t);  N = size(result.theta, 1);
xy = zeros(N, 2, nt);
for j = 1:N
    l = result.lineOf(j);
    stops = [result.s0(j), result.theta(j, :)];
    if any(stops < 0 | stops > P.len(l))
        error('simulateGraph:outsideSegment', 'Trajectory leaves its assigned segment');
    end
    sw = switchTimes(result.theta(j, :), result.W(j, :), result.s0(j));
    tk = [0, sw];  sk = [result.s0(j), repelem(result.theta(j, :), 2)];
    keep = [true, diff(tk) > 0];                    % drop zero-length dwells (same position)
    s = interp1(tk(keep), sk(keep), t);
    xy(j, 1, :) = P.origin(l, 1) + s * P.direction(l, 1);
    xy(j, 2, :) = P.origin(l, 2) + s * P.direction(l, 2);
end
R = zeros(nt, P.numTargets);
R(1, :) = P.R0;
for k = 1:nt-1
    p = zeros(N, P.numTargets);
    for j = 1:N
        dist = sqrt((P.X(:, 1)' - xy(j, 1, k)).^2 + (P.X(:, 2)' - xy(j, 2, k)).^2);
        p(j, :) = max(1 - dist / P.r, 0);
    end
    cover = 1 - prod(1 - p, 1);
    R(k+1, :) = max(0, R(k, :) + (P.A - P.B * cover) * dt);
end
tot = sum(R, 2)';
cum = [0, cumsum(0.5 * (tot(2:end) + tot(1:end-1)) * dt)];
J = tot(1) * ones(1, nt);
J(2:end) = cum(2:end) ./ t(2:end);
end

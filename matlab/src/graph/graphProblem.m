function P = graphProblem(lines, X, T, opts)
%GRAPHPROBLEM  Persistent monitoring on line segments in the plane (IFAC 2017).
%
%   P = graphProblem(lines, X, T, opts)
%
%   lines  L x 4 matrix, one segment [x0 y0 x1 y1] per row
%   X      n x 2 target positions
%   T      horizon
%   opts   optional: A (growth rate, scalar or 1 x n, default 1), R0 (initial
%          uncertainty, default 1), r (sensing range, default 2), B (max sensing
%          reduction rate, default 5)
%
%   Derived fields: origin (L x 2), direction (L x 2, unit), len (L x 1) and, for
%   target i and line l, the projection x(l,i) (position along the segment) and
%   the perpendicular distance d(l,i).

if nargin < 4, opts = struct(); end
n = size(X, 1);  L = size(lines, 1);
P.T = T;
P.r = getOpt(opts, 'r', 2);
P.B = getOpt(opts, 'B', 5);
P.A  = getOpt(opts, 'A', 1)  .* ones(1, n);
P.R0 = getOpt(opts, 'R0', 1) .* ones(1, n);
P.X = X;
P.origin = lines(:, 1:2);
vec = lines(:, 3:4) - lines(:, 1:2);
P.len = sqrt(sum(vec.^2, 2));
if any(P.len == 0), error('graphProblem:badLine', 'line segments must have positive length'); end
P.direction = vec ./ P.len;
P.numLines = L;  P.numTargets = n;
P.x = zeros(L, n);  P.d = zeros(L, n);
for l = 1:L
    rel = X - P.origin(l, :);
    e = P.direction(l, :);
    P.x(l, :) = (rel * e')';
    P.d(l, :) = abs(rel(:, 1) * e(2) - rel(:, 2) * e(1))';
end
% Keep the raw projections for sensing, but use finite segments for reachability.
P.closest = min(max(P.x, 0), P.len);
P.segmentDistance = hypot(P.d, P.x - P.closest);
end

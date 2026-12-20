function [t, s, R, J] = simulateLine(P, theta, W, s0, dt)
%SIMULATELINE  Euler simulation of the target uncertainties for 1-D trajectories (theta, W).
%
%   [t, s, R, J] = simulateLine(P, theta, W, s0, dt)
%
%   Returns times t (1 x nt), agent positions s (N x nt), uncertainties R (nt x nTargets,
%   in the order of P.tar) and the running cost J(t) = 1/t int_0^t sum_i R_i (1 x nt).
%   Accuracy is O(dt); use ipaGradient for the exact cost.

if nargin < 5, dt = 0.02; end
t = 0:dt:P.T;
nt = numel(t);  N = size(theta, 1);
s = zeros(N, nt);
for j = 1:N
    sw = switchTimes(theta(j, :), W(j, :), s0(j));
    tk = [0, sw];  sk = [s0(j), repelem(theta(j, :), 2)];
    keep = [true, diff(tk) > 0];                 % drop zero-length dwells (same position)
    s(j, :) = interp1(tk(keep), sk(keep), t);
end
tar = P.tar(:)';
A = P.A(tar + 1);  R0 = P.R0(tar + 1);
R = zeros(nt, numel(tar));
R(1, :) = R0;
for k = 1:nt-1
    p = max(1 - abs(s(:, k) - tar) / P.r, 0);    % N x nTargets
    cover = 1 - prod(1 - p, 1);
    R(k+1, :) = max(0, R(k, :) + (A - P.B * cover) * dt);
end
tot = sum(R, 2)';
cum = [0, cumsum(0.5 * (tot(2:end) + tot(1:end-1)) * dt)];
J = tot(1) * ones(1, nt);
J(2:end) = cum(2:end) ./ t(2:end);
end

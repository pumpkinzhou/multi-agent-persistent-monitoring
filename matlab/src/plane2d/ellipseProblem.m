function P = ellipseProblem(T, x, A, B, R0, r, rho0)
%ELLIPSEPROBLEM  Persistent monitoring of M fixed targets by N agents moving on ellipses at speed 1.
%
%   P = ellipseProblem(T, x, A, B, R0, r, rho0)
%
%   T horizon; x M x 2 target positions; A, B, R0 growth rate, maximal reduction rate (B > A > 0)
%   and initial uncertainty (scalar or 1 x M); r sensing range, p_ij = max(0, 1 - d_ij / r);
%   rho0 1 x N initial eccentric anomaly of every agent.
%   An agent's parameters are Theta_j = [X Y a b phi] (centre, semi-axes, orientation); theta is N x 5.

M = size(x, 1);
if any(B <= A) || any(A <= 0), error('ellipseProblem:rates', 'need B > A > 0'); end
P.T = T;  P.x = x;  P.r = r;
P.A = A .* ones(1, M);  P.B = B .* ones(1, M);  P.R0 = R0 .* ones(1, M);
P.rho0 = rho0(:)';
P.numTargets = M;  P.numAgents = numel(P.rho0);
end

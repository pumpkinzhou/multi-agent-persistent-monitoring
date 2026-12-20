function P = oneAgentTwoNodeProblem(T, rho, A, distance)
%ONEAGENTTWONODEPROBLEM  One agent, two homogeneous nodes with A/B = rho (paper, Section V, Fig. 5: rho = 0.3).
%   The gradient converges for rho < 1/2 (2A < B).  Distance and A are not given in the paper.
if nargin < 1, T = 200; end
if nargin < 2, rho = 0.3; end
if nargin < 3, A = 1; end
if nargin < 4, distance = 2; end
P = thresholdProblem(T, A, A / rho, 0, [0 0; distance 0], struct('start', 1));
end

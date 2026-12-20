function P = oneAgentSquareProblem(T, A, B)
%ONEAGENTSQUAREPROBLEM  One agent, four nodes on the corners of a square of side 4, joined along the sides.
%   Paper, Section V (Fig. 2): R0 = (3, 1, 2, 4), A = 1, B = 20, T = 100; the paper reports
%   J_IPA = 36.20 after 300 iterations and J_DP = 31.15.
if nargin < 1, T = 100; end
if nargin < 2, A = 1; end
if nargin < 3, B = 20; end
adj = false(4);
for i = 1:4, adj(i, mod(i, 4) + 1) = true; adj(mod(i, 4) + 1, i) = true; end
P = thresholdProblem(T, A, B, [3 1 2 4], [0 0; 4 0; 4 4; 0 4], struct('adj', adj, 'start', 1));
end

function P = twoAgentFiveNodeProblem(T, A, B)
%TWOAGENTFIVENODEPROBLEM  Two agents, five nodes, complete graph (paper, counterexample to Theorem 1).
%   Agents start at nodes 1 and 3, R0 = 0.5, A = 1, B = 10.  T is not given in the paper.
if nargin < 1, T = 150; end
if nargin < 2, A = 1; end
if nargin < 3, B = 10; end
P = thresholdProblem(T, A, B, 0.5, [0 0; 0 3; 10 0; 5 7; 2 3], struct('start', [1 3]));
end

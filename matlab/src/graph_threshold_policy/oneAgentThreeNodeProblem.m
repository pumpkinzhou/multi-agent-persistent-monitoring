function P = oneAgentThreeNodeProblem(T, A, B)
%ONEAGENTTHREENODEPROBLEM  One agent, three nodes on the corners of a 3-4-5 triangle, cyclic visiting sequence.
%   An extension of the paper's two-node example (Assumption 2: fixed visiting sequence).
if nargin < 1, T = 200; end
if nargin < 2, A = 1; end
if nargin < 3, B = 5; end
P = thresholdProblem(T, A, B, 0, [0 0; 3 0; 0 4], struct('start', 1, 'priority', {{cyclicPriority(~eye(3))}}));
end

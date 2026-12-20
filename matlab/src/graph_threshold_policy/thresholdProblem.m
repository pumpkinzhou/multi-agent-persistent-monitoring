function P = thresholdProblem(T, A, B, R0, xy, opts)
%THRESHOLDPROBLEM  Persistent monitoring of the nodes of a graph by threshold policies (ACC 2019).
%
%   P = thresholdProblem(T, A, B, R0, xy, opts)
%
%   T       horizon
%   A, B, R0  growth rate, sensing rate, initial uncertainty (scalar or 1 x M)
%   xy      M x 2 node coordinates
%   opts    optional: delta (M x M travel times, default Euclidean distance, unit speed),
%           adj (M x M logical edges, default complete graph), start (1 x N node of each
%           agent, default 1), priority (priority{a}{i} = ordered neighbours of node i for
%           agent a, default nearest first, as in the paper)
%
%   Nodes are 1-based.  Theta is an M x M x N array: theta(i, j, a) is the threshold of
%   agent a at node i towards node j (i = j: the dwell threshold).

if nargin < 6, opts = struct(); end
M = size(xy, 1);
P.T = T;
P.A  = A  .* ones(1, M);
P.B  = B  .* ones(1, M);
P.R0 = R0 .* ones(1, M);
P.xy = xy;
D = sqrt((xy(:, 1) - xy(:, 1)').^2 + (xy(:, 2) - xy(:, 2)').^2);
P.delta = getOpt(opts, 'delta', D);
P.adj = logical(getOpt(opts, 'adj', ~eye(M)));
P.start = getOpt(opts, 'start', 1);
P.numNodes = M;
P.numAgents = numel(P.start);
pr = getOpt(opts, 'priority', []);
if isempty(pr)
    pr = cell(P.numAgents, 1);
    for a = 1:P.numAgents, pr{a} = proximityPriority(xy, P.adj); end
end
for a = 1:P.numAgents
    for i = 1:M
        for j = pr{a}{i}(:)'
            if ~P.adj(i, j) || P.delta(i, j) <= 0
                error('thresholdProblem:badPriority', 'priority lists edges that are missing or have zero travel time');
            end
        end
    end
end
P.priority = pr;
end

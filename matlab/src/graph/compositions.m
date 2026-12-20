function C = compositions(numAgents, numLines)
%COMPOSITIONS  All allocations (n_1..n_L) with n_l >= 1 and sum n_l = numAgents.
%
%   One row per allocation; nchoosek(N-1, L-1) rows for identical agents and
%   distinguishable lines.
if numAgents < numLines
    error('compositions:tooFewAgents', 'need at least one agent per line');
end
cuts = nchoosek(1:numAgents-1, numLines-1);
if numLines == 1, cuts = zeros(1, 0); end
nC = size(cuts, 1);
edges = [zeros(nC, 1), cuts, numAgents * ones(nC, 1)];
C = diff(edges, 1, 2);
end

function pos = agentPositions(P, out, t)
%AGENTPOSITIONS  Agent positions at times t (row vector) from the trips of runThreshold(..., trace).
%   pos is numAgents x numel(t) x 2.
pos = zeros(P.numAgents, numel(t), 2);
for a = 1:P.numAgents
    p0 = P.xy(P.start(a), :);
    pos(a, :, 1) = p0(1);  pos(a, :, 2) = p0(2);
    tr = out.trips(out.trips(:, 1) == a, :);
    [~, order] = sort(tr(:, 4));  tr = tr(order, :);
    for k = 1:size(tr, 1)
        pi_ = P.xy(tr(k, 2), :);  pj = P.xy(tr(k, 3), :);
        after = t > tr(k, 5);
        pos(a, after, 1) = pj(1);  pos(a, after, 2) = pj(2);
        on = t >= tr(k, 4) & t <= tr(k, 5);
        f = (t(on) - tr(k, 4)) / (tr(k, 5) - tr(k, 4));
        pos(a, on, 1) = pi_(1) + f * (pj(1) - pi_(1));
        pos(a, on, 2) = pi_(2) + f * (pj(2) - pi_(2));
    end
end
end

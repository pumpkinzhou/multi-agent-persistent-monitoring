function [a, b] = sensingProfile(x, r, s, u, seg)
%SENSINGPROFILE  Linear-in-time sensing function p(t) = a + b*t of one agent.
%
%   The sensing function of an agent at distance d from the target is
%   p = max(1 - d/r, 0).  While the agent stays on one geometric piece `seg`
%   (see sensingSegment) d is linear in time, hence p(t) = a + b*t.
%
%   Out of range (seg 1 and 4) p = 0.

switch seg
    case 2           % left of the target: d = x - s - u*t
        a = 1 - (x - s)/r;
        b = u/r;
    case 3           % right of the target: d = s - x + u*t
        a = 1 - (s - x)/r;
        b = -u/r;
    otherwise
        a = 0;
        b = 0;
end
end

function t = depletionTime(A, B, r, x, R, s, u, seg, inRange)
%DEPLETIONTIME  Next saturation event of R for one target (R hits 0 / leaves 0).
%
%   t = depletionTime(A, B, r, x, R, s, u, seg, inRange)
%
%   Saturation (paper eq. (5): dR/dt = 0 while R = 0 and A <= B*P) is a
%   property of the joint sensing polynomial of all agents that sense the
%   target, not of any one agent's position:
%     R > 0   first t > 0 with R(t) = 0 (R is depleted): a root of the
%             polynomial R + int_0^t dR/dt, of degree <= N+1,
%     R == 0  first t > 0 at which dR/dt turns positive (R leaves 0), if
%             dR/dt < 0 now.
%   Only the agents flagged in inRange influence R.  Returns Inf if nobody
%   senses the target or no such time exists.  Assumes the sensing agents stay
%   on their current sensing segment (see sensingSegment); the caller takes the
%   minimum with the next geometry event.

t = Inf;
idx = inRange ~= 0;
if ~any(idx)
    return;
end
if R > 0
    rate = uncertaintyRate(A, B, r, x, s(idx), u(idx), seg(idx));
    t = firstPositiveRoot(polyint(rate, R), 0);       % root of R + int_0^t dR/dt
else
    rate = uncertaintyRate(A, B, r, x, s(idx), u(idx), seg(idx));
    if polyval(rate, 0) < -1e-9      % strictly clamped; ~0 means we are at the departure instant
        t = firstPositiveRoot(rate);
    end
end
end

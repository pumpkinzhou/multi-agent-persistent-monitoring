function dt = nextEventTime(A, B, r, x, R, s, u, seg, inRange)
%NEXTEVENTTIME  Time until the next uncertainty-model event for one target.
%
%   dt = nextEventTime(A, B, r, x, R, s, u, seg, inRange)
%
%   s, u      positions and velocities (+1, 0, -1) of the agents
%   seg       sensingSegment of each agent
%   inRange   1 for the agents that sense the target (they influence R)
%
%   Two independent kinds of event end a stretch over which dR/dt is a fixed
%   polynomial:
%
%   1. Sensing geometry: an agent crosses x - r, x or x + r (sensingSegment),
%      where its p(t) changes form.  Purely a function of agent positions.
%   2. Saturation of R: R reaches 0, or (while R == 0) leaves 0 again - the
%      roots of the *joint* polynomial dR/dt, see depletionTime.
%
%   Returns Inf if there is no event.  Agent-control switch events (arrival /
%   leave of a switching point) are handled by ipaGradient.

s = s(:)';  u = u(:)';  inRange = inRange(:)';
n = numel(s);

seg = seg(:)';

% sensing-geometry events: time to reach the next boundary in the direction of motion
edges = [x - r, x, x + r];
tCross = inf(1, n);
up   = (u == 1)  & (seg <= numel(edges));
down = (u == -1) & (seg > 1);
tCross(up)   = edges(seg(up)) - s(up);
tCross(down) = s(down) - edges(seg(down) - 1);

% saturation events of R (joint over all sensing agents)
dt = min(min(tCross), depletionTime(A, B, r, x, R, s, u, seg, inRange));
end

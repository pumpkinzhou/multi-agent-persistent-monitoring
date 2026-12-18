function seg = sensingSegment(x, r, s, u)
%SENSINGSEGMENT  Geometry of the sensing function: which linear piece of p an agent is on.
%
%   seg = sensingSegment(x, r, s, u)      (s, u scalars or equal-size vectors)
%
%   p(d) = max(1 - |d|/r, 0), d = s - x, is piecewise linear with kinks at
%   x - r, x and x + r only, so for an agent at s moving with velocity u:
%
%        x-r            x            x+r
%     1   |      2      |      3      |   4
%
%     1, 4   out of range          p = 0
%     2      left of the target    p = 1 - (x-s)/r
%     3      right of the target   p = 1 - (s-x)/r
%
%   Intervals are half-open towards the direction of motion ([ ) for u >= 0,
%   ( ] for u < 0), i.e. seg is the piece the agent is about to enter when it
%   sits on a kink.
%
%   This is purely geometric.  It says nothing about whether R grows or shrinks
%   or hits zero: with several agents that depends on the *sum* of their
%   sensing and is handled by saturation events (see depletionTime), not by
%   spatial boundaries.

fwd = (u >= 0);     % elementwise, so s and u may be vectors of agents
seg = 1 + ( fwd & (s + r >= x) | ~fwd & (s + r > x) ) ...
        + ( fwd & (s >= x)     | ~fwd & (s > x)     ) ...
        + ( fwd & (s >= x + r) | ~fwd & (s > x + r) );
end

function [G, addG] = coverageGain(r, x, s, u, seg, inRange, j, tau)
%COVERAGEGAIN  Coupling terms G and addG of the IPA derivative of R.
%
%   [G, addG] = coverageGain(r, x, s, u, seg, inRange, j, tau)
%
%   When agent j senses target x together with other agents, the effect of
%   j's sensing on R is discounted by how well the *other* agents already
%   cover x.  With  P_others(t) = prod_{k~=j} (1 - p_k(t)):
%
%       G    = int_0^tau P_others(t) dt
%       addG = int_0^tau G(t) dt
%
%   Each p_k(t) = a_k + b_k*t comes from sensingProfile, the same function
%   (and the same sensingSegment `seg`) uncertaintyRate uses to propagate R, so
%   the uncertainty and its sensitivities always share one sensing model.
%   The product is an exact polynomial for any number of other agents.
%
%   inRange flags the agents that currently sense x (1/0 per agent);
%   seg holds each agent's sensingSegment value at the start of the interval.

others = (inRange ~= 0);
others(j) = false;

q = 1;                                   % q(t) = prod_{k~=j} (1 - p_k(t))
for k = find(others)
    [a, b] = sensingProfile(x, r, s(k), u(k), seg(k));
    q = conv(q, [-b, 1 - a]);
end
Gp   = polyint(q);
G    = polyval(Gp, tau);
addG = polyval(polyint(Gp), tau);
end

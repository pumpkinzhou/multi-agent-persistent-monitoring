function [Rnew, addR] = updateUncertainty(A, B, r, x, R, s, u, seg, inRange, tau)
%UPDATEUNCERTAINTY  Advance one target's uncertainty R by tau.
%
%   [Rnew, addR] = updateUncertainty(A, B, r, x, R, s, u, seg, inRange, tau)
%
%   s, u, seg     per-agent position, velocity and sensingSegment value
%   inRange       logical/0-1 vector: agent currently senses this target
%                 (segments 2 and 3 of sensingSegment)
%   Rnew          uncertainty at the end of the interval
%   addR          integral of R over the interval (contribution to cost J)
%
%   Exact polynomial integration for any number of agents in range, valid while
%   every agent stays on its sensing segment and R does not saturate inside the
%   interval - i.e. tau must not exceed nextEventTime.  Rnew below 1e-9 is
%   snapped to exactly 0: this is how R sitting at its lower bound (or just
%   depleted at the end of the interval) is represented, and ipaGradient /
%   depletionTime test R == 0.

idx = inRange ~= 0;
if ~any(idx)                             % nobody senses the target: dR/dt = A
    Rnew = R + A*tau;
    addR = R*tau + A*tau^2/2;
else
    rate  = uncertaintyRate(A, B, r, x, s(idx), u(idx), seg(idx));   % dR/dt polynomial
    Rpoly = polyint(rate, R);            % R(t) = R + int_0^t dR/dt
    Rnew  = polyval(Rpoly, tau);         % R(tau)
    addR  = polyval(polyint(Rpoly), tau);    % int_0^tau R(t) dt
end

addR = max(addR, 0);                     % rounding noise only
if Rnew < 1e-9, Rnew = 0; end
end

function pc = trajectoryPieces(theta, W, s0, u0, T)
%TRAJECTORYPIECES  Split one agent's trajectory on [0, T] into pieces of constant velocity.
%
%   Each piece (a move at u = +1 or -1, or a dwell at u = 0) comes with the
%   sensitivities ds/dtheta and ds/dW of the agent's position, which are constant
%   on it.  pc.edges (m+1) are the piece boundaries, pc.s (m) and pc.u (m) the start
%   position and velocity of each piece, pc.dtheta and pc.dW (m x K) the
%   sensitivities.  The jumps at the agent's arrival / leaving events are those of the
%   1-D IPA; they do not depend on where the targets are.  The result is used for
%   every target.

theta = theta(:)';  W = W(:)';
K = numel(theta);
sw = switchTimes(theta, W, s0);
if sw(end) < T
    error('trajectoryPieces:shortTrajectory', ...
          ['agent runs out of switching points at t = %.3g < T = %g. ' ...
           'Add switching points (columns of theta / W) or shorten T.'], sw(end), T);
end
dT = zeros(1, K);  dW = zeros(1, K);
ii = 0;  t = 0;  s = s0;  u = u0;
edges = 0;  ss = [];  uu = [];  DT = zeros(0, K);  DW = zeros(0, K);
for e = 1:2*K
    te = min(sw(e), T);
    if te > t
        edges(end+1) = te;  ss(end+1) = s;  uu(end+1) = u;      %#ok<AGROW>
        DT(end+1, :) = dT;  DW(end+1, :) = dW;                  %#ok<AGROW>
    end
    if sw(e) >= T, break; end
    t = te;
    if mod(e, 2) == 1                       % arrive at switching point ii
        ii = ii + 1;
        s = theta(ii);  u = 0;
        dW(1:ii) = 0;  dT(1:ii) = 0;  dT(ii) = 1;
    else                                    % leave switching point ii
        u = sign(theta(ii+1) - theta(ii));
        s = theta(ii);
        dW(1:ii) = dW(1:ii) - u;
        pts = theta(1:ii);
        dirIn  = sign(diff([s0, pts]));
        dirOut = [sign(diff(pts)), 0];
        dT(1:ii) = dT(1:ii) - u * (dirIn - dirOut);
    end
end
pc = struct('edges', edges, 's', ss, 'u', uu, 'dtheta', DT, 'dW', DW);
end

function rate = uncertaintyRate(A, B, r, x, s, u, seg)
%UNCERTAINTYRATE  Polynomial dR/dt of a target seen by any number of agents.
%
%   dR/dt = A - B*P(t),   P = 1 - prod_i (1 - p_i(t)),   p_i(t) = a_i + b_i*t
%
%   Returns the coefficients of dR/dt in MATLAB polyval order (highest
%   power first), valid while every agent stays on its sensing segment.
%   s, u, seg (sensingSegment) hold only the agents in sensing range
%   (empty => dR/dt = A).  The clamp R >= 0 is not applied here.

q = 1;                                   % q(t) = prod_i (1 - p_i(t))
for k = 1:numel(s)
    [a, b] = sensingProfile(x, r, s(k), u(k), seg(k));
    q = conv(q, [-b, 1 - a]);
end
rate = B*q;
rate(end) = rate(end) + (A - B);
end

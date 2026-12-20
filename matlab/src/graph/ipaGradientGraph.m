function [gradTheta, gradW, J] = ipaGradientGraph(theta, W, P, lineOf, s0, u0, opts)
%IPAGRADIENTGRAPH  Event-driven IPA gradient of J on a graph of line segments (IFAC 2017).
%
%   [gradTheta, gradW, J] = ipaGradientGraph(theta, W, P, lineOf, s0, u0, opts)
%
%   N agents move on line segments in the plane, agent j on line lineOf(j) with the
%   1-D parametric trajectory (switching points theta, dwell times W).  A target i at
%   distance d from a line is sensed with p(s) = max(1 - sqrt(d^2 + (x - s)^2)/r, 0),
%   P_i = 1 - prod over ALL agents (all lines) of (1 - p),
%   dR/dt = A - B P_i (0 while R = 0 and A <= B P_i),  J = 1/T int sum_i R_i dt.
%
%   IPA.  For a parameter phi of agent j let rho = dR_i/dphi.  While R_i > 0
%       d rho/dt = -B * p'_j(s_j(t)) * ds_j/dphi * G_j(t),   G_j = prod_{k~=j} (1 - p_k),
%   G_j is the collaboration factor over agents of all lines (the graph-specific
%   part), ds_j/dphi is piecewise constant (jumps at agent j's own switch events,
%   as in 1-D) and rho is reset to 0 when R_i hits zero.  An agent entering or
%   leaving a sensing range changes G only (event type 3 of the paper).  Because
%   p' varies with time when d > 0 it stays inside the integral.
%   dJ/dphi = 1/T sum_i int rho dt.
%
%   Numerics: exact event times (switches, sensing entry/exit, target projections);
%   between them every integrand is smooth and known in t, so each stretch is cut
%   into steps of at most maxDt and integrated with the quadratic interpolant through
%   the step's end and mid points.  Depletion times are root-finds.
%
%   theta, W : N x K switching points (arc length on the agent's line) / dwell times
%   P        : graphProblem struct;  lineOf, s0, u0 : N-vectors
%   opts     : maxDt (default 0.25), onTargetRule 'zero' | 'left' | 'right' (d = 0 and
%              an agent dwelling on the target, as in the 1-D code; default 'zero')

if nargin < 7, opts = struct(); end
maxDt = getOpt(opts, 'maxDt', 0.25);
rule  = getOpt(opts, 'onTargetRule', 'zero');
switch rule
    case 'zero',  ruleSide = 0;
    case 'left',  ruleSide = 1;
    case 'right', ruleSide = -1;
    otherwise, error('ipaGradientGraph:badRule', 'onTargetRule must be zero, left or right');
end
lineOf = lineOf(:)';  s0 = s0(:)';  u0 = u0(:)';
[N, K] = size(theta);
lengths = P.len(lineOf(:));
if any(s0(:) < 0 | s0(:) > lengths) || any(any(theta < 0 | theta > lengths))
    error('ipaGradientGraph:outsideSegment', 'Initial positions and switching points must lie on their segments');
end
if any(theta(:, 1) ~= s0(:) & sign(theta(:, 1) - s0(:)) ~= u0(:))
    error('ipaGradientGraph:badDirection', 'Initial direction must point toward the first stop');
end
pieces = cell(1, N);
for j = 1:N
    pieces{j} = trajectoryPieces(theta(j, :), W(j, :), s0(j), u0(j), P.T);
end
gradTheta = zeros(N, K);  gradW = zeros(N, K);  J = 0;
for i = 1:P.numTargets
    [IR, gt, gw, sensingAgents] = targetContribution(P, i, pieces, lineOf, maxDt, ruleSide);
    J = J + IR;
    if ~isempty(sensingAgents)
        gradTheta(sensingAgents, :) = gradTheta(sensingAgents, :) + gt;
        gradW(sensingAgents, :) = gradW(sensingAgents, :) + gw;
    end
end
gradTheta = gradTheta / P.T;  gradW = gradW / P.T;  J = J / P.T;
end

function [IR, gT, gW, sensingAgents] = targetContribution(P, i, pieces, lineOf, maxDt, ruleSide)
T = P.T;  r = P.r;  B = P.B;  A = P.A(i);
idx = sub2ind(size(P.d), lineOf, i * ones(size(lineOf)));
sensingAgents = find(P.segmentDistance(idx) < r);   % agents (any line) within reach of target i
K = size(pieces{1}.dtheta, 2);
if isempty(sensingAgents)
    IR = P.R0(i) * T + A * T^2 / 2;  gT = [];  gW = [];  return
end
xs = P.x(idx(sensingAgents));  ds = P.d(idx(sensingAgents));
m = numel(sensingAgents);
zeroOff = ds == 0;
pts = breakpointsFor(T, pieces, sensingAgents, xs, ds, r);

R = P.R0(i);  clamped = false;  IR = 0;
st = struct('rhoT', zeros(m, K), 'rhoW', zeros(m, K), 'gT', zeros(m, K), 'gW', zeros(m, K), ...
            'Q', zeros(m, 1), 'IQ', zeros(m, 1), 'hacc', 0);

for iv = 1:numel(pts) - 1
    t0 = pts(iv);  t1 = pts(iv + 1);  tm = 0.5 * (t0 + t1);
    sa = zeros(1, m);  uu = zeros(1, m);  dst = zeros(m, K);  dsw = zeros(m, K);
    for a = 1:m
        pc = pieces{sensingAgents(a)};
        k = find(pc.edges <= tm, 1, 'last');
        k = min(max(k, 1), numel(pc.u));
        sa(a) = pc.s(k) + pc.u(k) * (t0 - pc.edges(k));
        uu(a) = pc.u(k);
        dst(a, :) = pc.dtheta(k, :);  dsw(a, :) = pc.dW(k, :);
    end
    sMid = sa + uu * (tm - t0);
    act = sqrt(ds.^2 + (xs - sMid).^2) < r;
    side = sign(xs - sMid);
    side((uu == 0) & (abs(xs - sMid) < 1e-12)) = ruleSide;

    if any(act), n = max(1, ceil((t1 - t0) / maxDt)); else, n = 1; end
    Lint = t1 - t0;  h = Lint / n;
    tt = t0 + linspace(0, Lint, 2*n + 1)';
    s = sa + uu .* (tt - t0);                           % (2n+1) x m
    dx = xs - s;
    dist = sqrt(ds.^2 + dx.^2);
    p = max(1 - dist / r, 0);
    slope = dx ./ (r * dist);
    for a = 1:m
        if zeroOff(a), slope(:, a) = side(a) / r; end
        if ~act(a),    p(:, a) = 0;  slope(:, a) = 0; end
    end
    q = 1 - p;
    G = leaveOneOut(q);
    gfun = A - B * (1 - prod(q, 2));
    qfun = slope .* G;

    st.Q = zeros(m, 1);  st.IQ = zeros(m, 1);  st.hacc = 0;
    for kstep = 1:n
        i0 = 2*kstep - 1;
        cg = quadCoef(gfun(i0), gfun(i0+1), gfun(i0+2), h);              % 1 x 3
        if any(act)
            cq = quadCoef(qfun(i0, :)', qfun(i0+1, :)', qfun(i0+2, :)', h);   % m x 3
        end
        aLo = 0;  guard = 0;
        while aLo < h - 1e-14 && guard < 50
            guard = guard + 1;
            if clamped
                te = firstCrossing(@(tau) cg(1) + cg(2)*tau + cg(3)*tau^2, aLo, h, true);
                if isempty(te), break; end
                clamped = false;  R = 0;  aLo = te;
                continue
            end
            bHi = h;  dep = false;
            if R <= (A + B) * (h - aLo) + 1e-12
                base = int1(cg, aLo);
                te = firstCrossing(@(tau) R + int1(cg, tau) - base, aLo, h, false);
                if ~isempty(te), bHi = te;  dep = true; end
            end
            w = bHi - aLo;
            I1 = int1(cg, bHi) - int1(cg, aLo);
            IR = IR + R * w + (int2(cg, bHi) - int2(cg, aLo) - int1(cg, aLo) * w);
            if any(act)
                q1 = int1(cq, bHi) - int1(cq, aLo);
                q2 = int2(cq, bHi) - int2(cq, aLo) - int1(cq, aLo) * w;
                st.IQ = st.IQ + st.Q * w + q2;
                st.Q = st.Q + q1;
            end
            st.hacc = st.hacc + w;
            if dep
                R = 0;
                st = flushAcc(st, dst, dsw, B, true);
                clamped = true;
            else
                R = R + I1;
            end
            aLo = bHi;
        end
    end
    if ~clamped
        st = flushAcc(st, dst, dsw, B, false);
    else
        st.rhoT(:) = 0;  st.rhoW(:) = 0;
    end
end
gT = st.gT;  gW = st.gW;
end

function st = flushAcc(st, dst, dsw, B, resetRho)
% Add the accumulated stretch to the gradient and update (or reset) rho.
st.gT = st.gT + st.rhoT * st.hacc - B * dst .* st.IQ;
st.gW = st.gW + st.rhoW * st.hacc - B * dsw .* st.IQ;
if resetRho
    st.rhoT(:) = 0;  st.rhoW(:) = 0;
else
    st.rhoT = st.rhoT - B * dst .* st.Q;
    st.rhoW = st.rhoW - B * dsw .* st.Q;
end
st.Q = zeros(size(st.Q));  st.IQ = zeros(size(st.IQ));  st.hacc = 0;
end

function pts = breakpointsFor(T, pieces, sensingAgents, xs, ds, r)
% Times at which anything changes for a target: switches and sensing crossings.
pts = [0, T];
for a = 1:numel(sensingAgents)
    pc = pieces{sensingAgents(a)};
    pts = [pts, pc.edges(2:end-1)];                       %#ok<AGROW>
    h = sqrt(max(r^2 - ds(a)^2, 0));
    levels = [xs(a) - h, xs(a), xs(a) + h];
    for k = 1:numel(pc.u)
        if pc.u(k) == 0, continue; end
        ta = pc.edges(k);  tb = pc.edges(k + 1);
        for c = levels
            t = ta + (c - pc.s(k)) / pc.u(k);
            if t > ta && t < tb, pts(end+1) = t; end       %#ok<AGROW>
        end
    end
end
pts = unique(pts);
pts = pts([true, diff(pts) > 1e-12]);
end

function c = quadCoef(f0, fm, f1, h)
% Coefficients [c0 c1 c2] (one row per entry of f) of the quadratic through
% (0,f0), (h/2,fm), (h,f1).
c = [f0, (4*fm - 3*f0 - f1) / h, 2 * (f0 - 2*fm + f1) / h^2];
end

function v = int1(c, t)
v = c(:,1) * t + c(:,2) * t^2 / 2 + c(:,3) * t^3 / 3;
end

function v = int2(c, t)
v = c(:,1) * t^2 / 2 + c(:,2) * t^3 / 6 + c(:,3) * t^4 / 12;
end

function G = leaveOneOut(q)
% prod_{k ~= j} q(:,k) for every column j (no division).
nt = size(q, 1);  m = size(q, 2);
one = ones(nt, 1);
left = cumprod([one, q(:, 1:m-1)], 2);
right = fliplr(cumprod([one, fliplr(q(:, 2:m))], 2));
G = left .* right;
end

function tau = firstCrossing(fun, a, b, wantPositive)
% First tau in [a, b] where fun is > 0 (wantPositive) or <= 0 (checked from the first
% sample after a, since R(a) > 0 is known); [] if none.
n = 8;  prev = a;  tau = [];
if wantPositive, i0 = 0; else, i0 = 1; end
for i = i0:n
    x = a + (b - a) * i / n;
    v = fun(x);
    if wantPositive, hit = v > 0; else, hit = v <= 0; end
    if hit
        if i == 0, tau = a; return; end
        lo = prev;  hi = x;
        for it = 1:60
            mid = 0.5 * (lo + hi);
            vm = fun(mid);
            if wantPositive, hm = vm > 0; else, hm = vm <= 0; end
            if hm, hi = mid; else, lo = mid; end
        end
        tau = hi;  return
    end
    prev = x;
end
end

function out = runThreshold(P, theta, opts)
%RUNTHRESHOLD  Exact event-driven simulation of the threshold policy, with the IPA gradient.
%
%   out = runThreshold(P, theta, opts)
%
%   Nodes follow dR_i/dt = A_i - B_i N_i (kept >= 0).  An agent dwelling at i departs as soon
%   as R_i <= theta(i,i,a) and some neighbour j (in priority order) has R_j >= theta(i,j,a);
%   it goes to the first such j and arrives delta(i,j) later (equation (6)).  Between events
%   R is linear, so event times are exact, and the IPA derivatives dR_i/dTheta are constant.
%
%   IPA (equations (12)-(23)): at an event the derivative of every node whose rate changes
%   jumps by (f_before - f_after) * tau', with tau' the derivative of the event time:
%     departure when R_i falls to theta_ii:   tau' = -(R_i' - e_ii) / f_i
%     departure when R_j rises to theta_ij:   tau' = -(R_j' - e_ij) / f_j
%     departure at the instant of an arrival: tau' = tau' of that arrival
%     arrival:                                tau' = tau' of the departure
%     R_i falls to 0:                         tau' = -R_i' / f_i   (R_i' -> 0)
%
%   opts: gradient (true), trace (false), maxEvents (1e6).
%   out: J, grad (size of theta, empty if gradient is false) and, with trace, t (event times),
%   R (uncertainty at the event times, one row each) and trips (one row per trip:
%   [agent from to departTime scheduledArrival]). Arrival may be after T.

if nargin < 3, opts = struct(); end
doGrad = getOpt(opts, 'gradient', true);
doTrace = getOpt(opts, 'trace', false);
maxEvents = getOpt(opts, 'maxEvents', 1e6);
TOL = 1e-10;
M = P.numNodes;  Na = P.numAgents;
theta = reshape(theta, M, M, Na);
npar = M * M * Na;
R = P.R0;
Rp = zeros(M, npar);
node = P.start;                       % node where the agent dwells, 0 in transit
dest = zeros(1, Na);  tArr = inf(1, Na);
tauArr = zeros(Na, npar);             % tau' of the agent's last arrival / departure
N = zeros(1, M);
for a = 1:Na, N(node(a)) = N(node(a)) + 1; end
t = 0;  J = 0;  grad = zeros(1, npar);
times = 0;  Rs = R;  trips = zeros(0, 5);

for it = 0:maxEvents
    if it == 0
        arrTag = false(1, Na);  zeroTag = false(1, M);  hitTag = false(1, Na);  crossTag = false(Na, M);
        fBefore = rate(P, R, N);  RpBefore = Rp;
    else
        f = rate(P, R, N);
        cT = [];  cK = [];  cA = [];  cJ = [];          % candidate time, kind, agent / node, neighbour
        for a = 1:Na
            if node(a) == 0, cT(end+1) = tArr(a);  cK(end+1) = 1;  cA(end+1) = a;  cJ(end+1) = 0; end
        end
        for i = 1:M
            if R(i) > 0 && f(i) < 0
                cT(end+1) = t + R(i) / -f(i);  cK(end+1) = 2;  cA(end+1) = i;  cJ(end+1) = 0;
            end
        end
        for a = 1:Na
            i = node(a);
            if i == 0, continue; end
            if R(i) > theta(i, i, a) + TOL
                if f(i) < 0
                    cT(end+1) = t + (R(i) - theta(i, i, a)) / -f(i);  cK(end+1) = 3;  cA(end+1) = a;  cJ(end+1) = 0;
                end
            else
                for j = P.priority{a}{i}(:)'
                    if R(j) < theta(i, j, a) - TOL && f(j) > 0
                        cT(end+1) = t + (theta(i, j, a) - R(j)) / f(j);  cK(end+1) = 4;  cA(end+1) = a;  cJ(end+1) = j;
                    end
                end
            end
        end
        if isempty(cT), tNext = inf; else, tNext = min(cT); end
        last = tNext >= P.T;
        if last, tNew = P.T; else, tNew = tNext; end
        dt = tNew - t;
        Rnew = max(R + f * dt, 0);
        J = J + dt * (sum(R) + sum(Rnew)) / 2;
        if doGrad, grad = grad + dt * sum(Rp, 1); end
        R = Rnew;  t = tNew;
        if last
            times(end+1, 1) = t;  Rs(end+1, :) = R;
            break
        end
        arrTag = false(1, Na);  zeroTag = false(1, M);  hitTag = false(1, Na);  crossTag = false(Na, M);
        for k = find(cT <= tNext + TOL)
            switch cK(k)
                case 1, arrTag(cA(k)) = true;
                case 2, zeroTag(cA(k)) = true;  R(cA(k)) = 0;
                case 3, hitTag(cA(k)) = true;  R(node(cA(k))) = theta(node(cA(k)), node(cA(k)), cA(k));
                case 4, crossTag(cA(k), cJ(k)) = true;  R(cJ(k)) = theta(node(cA(k)), cJ(k), cA(k));
            end
        end
        fBefore = f;  RpBefore = Rp;
    end

    % ---- settle: arrivals, departures and zero crossings at time t
    tauNode = nan(M, npar);  hasTau = false(1, M);
    for a = 1:Na                                         % arrivals
        if arrTag(a)
            j = dest(a);  node(a) = j;  N(j) = N(j) + 1;
            tauNode(j, :) = tauArr(a, :);  hasTau(j) = true;
        end
    end
    for a = 1:Na                                         % departures
        i = node(a);
        if i == 0 || R(i) > theta(i, i, a) + TOL, continue; end
        nxt = 0;
        for j = P.priority{a}{i}(:)'
            if R(j) >= theta(i, j, a) - TOL, nxt = j; break; end
        end
        if nxt == 0, continue; end
        if ~doGrad
            tau = tauArr(a, :);
        elseif hitTag(a)
            tau = -(RpBefore(i, :) - basis(M, Na, i, i, a)) / fBefore(i);
        elseif crossTag(a, nxt)
            tau = -(RpBefore(nxt, :) - basis(M, Na, i, nxt, a)) / fBefore(nxt);
        else
            tau = tauArr(a, :);
        end
        N(i) = N(i) - 1;
        node(a) = 0;  dest(a) = nxt;
        tArr(a) = t + P.delta(i, nxt);
        if doTrace, trips(end+1, :) = [a i nxt t tArr(a)]; end
        tauArr(a, :) = tau;
        tauNode(i, :) = tau;  hasTau(i) = true;
    end
    for i = 1:M                                          % R_i reached 0 from above
        if zeroTag(i) && ~hasTau(i)
            if doGrad, tauNode(i, :) = -RpBefore(i, :) / fBefore(i); else, tauNode(i, :) = 0; end
            hasTau(i) = true;
        end
    end
    if doGrad
        fAfter = rate(P, R, N);
        for i = find(hasTau)
            Rp(i, :) = Rp(i, :) + (fBefore(i) - fAfter(i)) * tauNode(i, :);
        end
    end
    if it > 0, times(end+1, 1) = t;  Rs(end+1, :) = R; end
end
if it == maxEvents, error('runThreshold:tooManyEvents', 'too many events (zero-dwell cycle?)'); end

out.J = J / P.T;
if doGrad, out.grad = reshape(grad / P.T, M, M, Na); else, out.grad = []; end
if doTrace, out.t = times;  out.R = Rs;  out.trips = trips; end
end

function e = basis(M, Na, p, q, a)
e = zeros(1, M * M * Na);
e(sub2ind([M M Na], p, q, a)) = 1;
end

function f = rate(P, R, N)
f = P.A - P.B .* N;
f(R <= 0 & f <= 0) = 0;
end

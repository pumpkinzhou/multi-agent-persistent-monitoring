function [gradTheta, gradW, J] = ipaGradient(theta, W, P, s0, u0, opts)
%IPAGRADIENT  Event-driven IPA gradient of the cost w.r.t. theta and W.
%
%   [gradTheta, gradW, J] = ipaGradient(theta, W, P, s0, u0)
%   [gradTheta, gradW, J] = ipaGradient(theta, W, P, s0, u0, opts)
%
%   Multi-agent persistent monitoring of a finite set of targets on a 1-D
%   mission space (Zhou, Yu, Andersson, Cassandras, IEEE TAC 2018).  Each agent
%   n follows a parametric trajectory: move to theta(n,1), dwell W(n,1),
%   move to theta(n,2), dwell W(n,2), ...  The cost is the time-average of
%   the total target uncertainty,
%
%       J = 1/T * sum_x int_0^T R_x(t) dt ,
%
%   and its gradient w.r.t. the switching points theta and dwell times W is
%   obtained by infinitesimal perturbation analysis (IPA) from the events of
%   the hybrid system.
%
%   Inputs
%     theta, W   numAgn x maxSwitch  switching points / dwell times
%     P          parameter struct (see examples/exampleParams.m):
%                  P.A   1 x (L+1)  uncertainty growth rate at each integer
%                                   position (0 where there is no target)
%                  P.B   max sensing reduction rate     P.r  sensing range
%                  P.L   mission space [0, L]           P.T  horizon
%                  P.R0  1 x (L+1)  initial uncertainty at each position
%     s0, u0   1 x numAgn initial positions and directions
%
%     opts       optional struct (see below)
%
%   Outputs
%     gradTheta, gradW   same size as theta, W
%     J                  cost value
%
%   Options (opts fields)
%     mode            'centralized' (default): every event updates every
%                     agent's gradient using global information.
%                     'decentralized': event-driven decentralised scheme of
%                     Zhou et al., "The price of decentralization" (Thm 1).
%                     Each agent n keeps its own event clock (switch events,
%                     sensing-geometry events and saturation of R, jointly
%                     with the neighbours that share its targets) and only
%                     updates its gradient at (a) its own events, (b) events
%                     where a neighbouring agent shares a target with it, and
%                     (c) non-local depletion events (R_i hits 0 for a target
%                     it cannot sense), which are communicated to it.  Between
%                     updates the interval is accumulated, so with (c) enabled
%                     the result equals the centralised gradient (Theorem 1).
%     communicateReset  default true.  Set false to ignore the non-local
%                     depletion events (c): the "fully decentralised"
%                     counterpart whose extra cost is the "price of
%                     decentralization".   [decentralized mode only]
%     onTargetRule    how to treat an agent dwelling exactly on a target (s == x,
%                     u == 0), where the sensing function has a kink and dp/ds
%                     is undefined:
%                       'zero'   (default) dp/ds = 0, the symmetric subgradient.
%                                Matches central finite differences of J.
%                       'left'   as if the agent were an epsilon left of x
%                       'right'  as if the agent were an epsilon right of x
%                                ('left'/'right' match the one-sided finite
%                                differences exactly)
%
%   NOTE (decentralized mode) The decentralised gradient equals the
%   centralised one to ~1e-15 (Theorem 1) for N = 2..4 on the paper's 3-agent
%   example and on random configurations (checked when it was ported;
%   tests/unitTests.m covers the 2-agent case).
%   Agents that share a target update together when they are within range of
%   it at the start or the end of an interval.
%   Not covered: trajectories with consecutive identical switching points
%   (zero-length moves), which the event logic does not support.
%
%   Notation used below
%     dRdTheta(j,k), dRdW(j,k)  = dR/dtheta(k), dR/dW(k)  (uncertainty R)
%     dSdTheta(j,k), dSdW(j,k)  = ds/dtheta(k), ds/dW(k)  (agent position s)
%     for the current agent j.  ptheta / pw hold the per-target
%     contributions to dJ/dtheta, dJ/dW.  `ii(j)` counts the switching points
%     agent j has reached so far.

if nargin < 6, opts = struct(); end
decentral      = strcmp(getOpt(opts, 'mode', 'centralized'), 'decentralized');
communicate    = getOpt(opts, 'communicateReset', true);
onTargetRule   = getOpt(opts, 'onTargetRule', 'zero');

[numAgn, maxSwitch] = size(theta);
B = P.B;  r = P.r;  L = P.L;  T = P.T;

integralR = zeros(1, L+1);                % int_0^T R_x dt for each target x
ptheta    = zeros(maxSwitch, L+1, numAgn);   % per-target contributions to dJ/dtheta
pw        = zeros(maxSwitch, L+1, numAgn);   % per-target contributions to dJ/dW

switchTime = zeros(numAgn, 2*maxSwitch);
for j = 1:numAgn
    switchTime(j,:) = switchTimes(theta(j,:), W(j,:), s0(j));
    if switchTime(j,end) <= T
        error('ipaGradient:shortTrajectory', ...
              ['Agent %d runs out of switching points at t = %g, before the horizon T = %g. ' ...
               'Add switching points (columns of theta / W) or shorten T.'], ...
              j, switchTime(j,end), T);
    end
end

for x = 0:L
    if P.A(x+1) == 0
        continue;                           % not a target
    end

    A  = P.A(x+1);
    R  = P.R0(x+1);
    tt = 0;
    s = s0;   sNext = s;
    u = u0;   uNext = u;

    ii        = zeros(1, numAgn);           % switching points reached
    switchIdx = ones(1, numAgn);            % pointer into switchTime (odd: arriving, even: leaving)
    dRdTheta = zeros(numAgn, maxSwitch);    % dR/dtheta
    dRdW     = zeros(numAgn, maxSwitch);    % dR/dW
    dSdTheta = zeros(numAgn, maxSwitch);    % ds/dtheta
    dSdW     = zeros(numAgn, maxSwitch);    % ds/dW
    timeToSwitch = zeros(1, numAgn);        % time until each agent's next arrival / leave
    tLastUpdate  = zeros(1, numAgn);        % time of each agent's last gradient update

    while tt < T
        % ---- next event -------------------------------------------------
        for j = 1:numAgn
            timeToSwitch(j) = switchTime(j, switchIdx(j)) - tt;
        end
        seg = sensingSegment(x, r, s, u);
        inRange = double(seg == 2 | seg == 3);      % 1 if agent j senses target x

        if decentral
            % each agent only sees its own events; saturation of R is shared
            % by the agents that sense the target
            tauAgent = zeros(1, numAgn);
            for j = 1:numAgn
                tauAgent(j) = min([nextEventTime(A, B, r, x, R, s(j), u(j), seg(j), inRange(j)), ...
                                   timeToSwitch(j), T - tt]);
            end
            tDep = depletionTime(A, B, r, x, R, s, u, seg, inRange);   % R depleted jointly
            sensing = inRange ~= 0;
            tauAgent(sensing) = min(tauAgent(sensing), tDep);
            tau = min(tauAgent);                    % global simulation step
        else
            tau = min([nextEventTime(A, B, r, x, R, s, u, seg, inRange), ...
                       timeToSwitch, T - tt]);        % duration of this interval
        end

        % ---- agent states at the end of the interval ----------------------
        switchEvent = abs(tau - timeToSwitch) < 1e-9;   % agent j reaches/leaves a switching point
        for j = 1:numAgn
            if switchEvent(j)
                switchIdx(j) = switchIdx(j) + 1;
                if u(j) ~= 0                % moving -> start dwelling
                    uNext(j) = 0;
                    ii(j) = ii(j) + 1;
                else                        % dwelling -> move to next switching point
                    uNext(j) = sign(theta(j,ii(j)+1) - theta(j,ii(j)));
                end
                sNext(j) = theta(j, ii(j));
            else
                uNext(j) = u(j);
                sNext(j) = s(j) + u(j)*tau;
            end
        end

        % ---- uncertainty over the interval --------------------------------
        [Rnew, addR] = updateUncertainty(A, B, r, x, R, s, u, seg, inRange, tau);
        integralR(x+1) = integralR(x+1) + addR;

        % ---- which agents update their gradient at this event -------------
        updateAgent = true(1, numAgn);
        if decentral
            updateAgent = tauAgent - tau <= 1e-9;           % own event
            if Rnew == 0 && communicate
                updateAgent(:) = true;                      % non-local depletion event
            end
            % neighbours sharing the target.  Test at both ends of the interval:
            % an agent that enters range exactly at the end of this interval must
            % already count.
            near = shareTarget(s, sNext, x, r, numAgn);
            updateAgent(near) = true;
        end

        % ---- IPA: dR/d(theta, W) over the interval -------------------------
        for j = 1:numAgn
            if updateAgent(j) && ii(j) > 0
                k        = 1:ii(j);                 % switching points reached so far
                interval = tt - tLastUpdate(j) + tau;   % time since this agent's last update
                tLastUpdate(j) = tt + tau;

                sg = seg(j);                        % sensing segment (sensingSegment)
                if s(j) == x && u(j) == 0           % dwelling exactly on the target: p has a kink
                    switch onTargetRule
                        case 'zero',  sg = 1;       % dp/ds = 0 (treated as out of range)
                        case 'left',  sg = 2;       % as if just left of x
                        case 'right', sg = 3;       % as if just right of x
                        otherwise, error('ipaGradient:onTargetRule', 'unknown onTargetRule "%s"', onTargetRule);
                    end
                end
                addT = dRdTheta(j,k)*interval;       % contribution of this interval
                addW = dRdW(j,k)*interval;
                if sg == 2 || sg == 3               % target within sensing range of agent j
                    sgn = 2*sg - 5;                 % -1: target to the right (2), +1: to the left (3)
                    if sum(inRange) < 2
                        G = interval;  addG = interval^2/2;
                    else
                        [G, addG] = coverageGain(r, x, s, u, seg, inRange, j, interval);
                    end
                    c = sgn*B/r;
                    addT = addT + c*dSdTheta(j,k)*addG;
                    addW = addW + c*dSdW(j,k)*addG;
                    dRdTheta(j,k) = dRdTheta(j,k) + c*dSdTheta(j,k)*G;
                    dRdW(j,k)     = dRdW(j,k)     + c*dSdW(j,k)*G;
                end

                if Rnew == 0                        % R saturated at 0: no sensitivity
                    dRdTheta(j,k) = 0;
                    dRdW(j,k)     = 0;
                    if R == 0
                        addT(:) = 0;
                        addW(:) = 0;
                    end
                end
                ptheta(k,x+1,j) = ptheta(k,x+1,j) + addT';
                pw(k,x+1,j)     = pw(k,x+1,j)     + addW';
            end

            % ---- IPA: ds/d(theta, W) jumps at agent j's switch events ------
            if switchEvent(j) && ii(j) > 0
                k = 1:ii(j);
                if u(j) ~= 0 && uNext(j) == 0               % arrive at a switching point
                    dSdW(j,k) = 0;
                    dSdTheta(j,k) = (k == ii(j));
                elseif u(j) == 0 && uNext(j) ~= 0           % leave a switching point
                    dSdW(j,k) = dSdW(j,k) - uNext(j);
                    dirIn  = sign(diff([s0(j), theta(j,k)]));    % move that reached point k
                    dirOut = [sign(diff(theta(j,k))), 0];            % move leaving point k (none for the last)
                    dSdTheta(j,k) = dSdTheta(j,k) - uNext(j)*(dirIn - dirOut);
                end
            end
        end

        s = sNext;
        u = uNext;
        R = Rnew;
        tt = tt + tau;
    end
end

J = 1/T*sum(integralR);
gradTheta = zeros(numAgn, maxSwitch);
gradW     = zeros(numAgn, maxSwitch);
for j = 1:numAgn
    gradTheta(j,:) = 1/T*sum(ptheta(:,:,j), 2)';
    gradW(j,:)     = 1/T*sum(pw(:,:,j), 2)';
end
end


function near = shareTarget(s, sNext, x, r, numAgn)
%SHARETARGET  Agents that must update together because they share target x.
tolr = r + 1e-9;
inR  = abs(s - x) <= tolr | abs(sNext - x) <= tolr;
near = false(1, numAgn);
if sum(inR) >= 2
    near = inR;
end
end

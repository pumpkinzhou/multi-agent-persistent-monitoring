"""Event-driven IPA gradient of the persistent-monitoring cost, and gradient descent.

Multi-agent persistent monitoring of a finite set of targets on a 1-D mission
space (Zhou, Yu, Andersson, Cassandras, IEEE TAC 2018).  Agent n follows a
parametric trajectory: move to theta[n, 0], dwell W[n, 0], move to theta[n, 1],
dwell W[n, 1], ...  The cost is the time-average of the total target
uncertainty,

    J = 1/T * sum_x int_0^T R_x(t) dt ,

and its gradient w.r.t. theta and W is obtained by infinitesimal perturbation
analysis (IPA) from the events of the hybrid system.
"""
import numpy as np

from .model import (depletion_time, next_event_time, sensing_profile,
                    sensing_segment, update_uncertainty)
from ..core.trajectory import switch_times


class ShortTrajectoryError(ValueError):
    """An agent runs out of switching points before the horizon T."""


def coverage_gain(r, x, s, u, seg, in_range, j, tau):
    """Coupling terms (G, add_G) of the IPA derivative of R.

    When agent j senses target x together with other agents, the effect of j's
    sensing on R is discounted by how well the *other* agents already cover x.
    With P_others(t) = prod_{k != j} (1 - p_k(t)):

        G     = int_0^tau P_others(t) dt
        add_G = int_0^tau G(t) dt
    """
    others = np.asarray(in_range) != 0
    others[j] = False
    q = np.array([1.0])                      # q(t) = prod_{k != j} (1 - p_k(t))
    for k in np.flatnonzero(others):
        a, b = sensing_profile(x, r, s[k], u[k], seg[k])
        q = np.convolve(q, [-b, 1 - a])
    Gp = np.polyint(q)
    G = np.polyval(Gp, tau)
    add_G = np.polyval(np.polyint(Gp), tau)
    return G, add_G


def _share_target(s, s_next, x, r):
    """Agents that must update together because they share target x."""
    tol = r + 1e-9
    in_r = (np.abs(s - x) <= tol) | (np.abs(s_next - x) <= tol)
    return in_r if in_r.sum() >= 2 else np.zeros(s.size, dtype=bool)


def ipa_gradient(theta, W, P, s0, u0, mode="centralized", communicate_reset=True,
                 on_target_rule="zero"):
    """Event-driven IPA gradient of the cost w.r.t. theta and W.

    Parameters
    ----------
    theta, W : (num_agents, max_switch) switching points / dwell times
    P        : Problem (see params.py)
    s0, u0   : (num_agents,) initial positions and directions
    mode     : 'centralized' (default): every event updates every agent's
               gradient using global information.  'decentralized': the
               event-driven decentralised scheme of "The price of
               decentralization" (Theorem 1): each agent keeps its own event
               clock and updates its gradient only at its own events, events
               of neighbours that share a target, and (if communicate_reset)
               non-local depletion events, accumulating the interval between
               updates.  With communicate_reset the result equals the
               centralised gradient.
    communicate_reset : set False to ignore the non-local depletion events
               (the "fully decentralised" counterpart).
    on_target_rule : how to treat an agent dwelling exactly on a target
               (s == x, u == 0), where dp/ds is undefined:
               'zero' (default) dp/ds = 0, the symmetric subgradient, which
               matches central finite differences of J; 'left' / 'right' as if
               the agent were an epsilon left / right of x.

    Returns
    -------
    grad_theta, grad_W (same shape as theta, W), J (cost)

    Not covered: trajectories with consecutive identical switching points
    (zero-length moves).
    """
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    W = np.atleast_2d(np.asarray(W, dtype=float))
    s0 = np.atleast_1d(np.asarray(s0, dtype=float))
    u0 = np.atleast_1d(np.asarray(u0, dtype=float))
    if mode not in ("centralized", "decentralized"):
        raise ValueError("mode must be 'centralized' or 'decentralized'")
    if on_target_rule not in ("zero", "left", "right"):
        raise ValueError('unknown on_target_rule "%s"' % on_target_rule)
    decentral = mode == "decentralized"

    num_agn, max_switch = theta.shape
    B, r, L, T = P.B, P.r, P.L, P.T

    integral_R = np.zeros(L + 1)             # int_0^T R_x dt for each target x
    p_theta = np.zeros((num_agn, L + 1, max_switch))   # per-target contributions to dJ/dtheta
    p_w = np.zeros((num_agn, L + 1, max_switch))       # per-target contributions to dJ/dW

    sw_time = np.zeros((num_agn, 2 * max_switch))
    for j in range(num_agn):
        sw_time[j] = switch_times(theta[j], W[j], s0[j])
        if sw_time[j, -1] <= T:
            raise ShortTrajectoryError(
                "Agent %d runs out of switching points at t = %g, before the horizon T = %g. "
                "Add switching points (columns of theta / W) or shorten T."
                % (j + 1, sw_time[j, -1], T))

    for x in range(L + 1):
        if P.A[x] == 0:
            continue                          # not a target
        A = P.A[x]
        R = P.R0[x]
        tt = 0.0
        s = s0.copy();  s_next = s.copy()
        u = u0.copy();  u_next = u.copy()

        ii = np.zeros(num_agn, dtype=int)     # switching points reached
        sw_idx = np.zeros(num_agn, dtype=int)  # pointer into sw_time (even: arriving, odd: leaving)
        dR_dtheta = np.zeros((num_agn, max_switch))
        dR_dW = np.zeros((num_agn, max_switch))
        dS_dtheta = np.zeros((num_agn, max_switch))
        dS_dW = np.zeros((num_agn, max_switch))
        t_last_update = np.zeros(num_agn)     # time of each agent's last gradient update

        while tt < T:
            # ---- next event -------------------------------------------------
            time_to_switch = sw_time[np.arange(num_agn), sw_idx] - tt
            seg = sensing_segment(x, r, s, u)
            in_range = ((seg == 2) | (seg == 3)).astype(float)   # 1 if agent j senses target x

            if decentral:
                # each agent only sees its own events; saturation of R is shared
                # by the agents that sense the target
                tau_agent = np.array([
                    min(next_event_time(A, B, r, x, R, s[j], u[j], seg[j], in_range[j]),
                        time_to_switch[j], T - tt) for j in range(num_agn)])
                t_dep = depletion_time(A, B, r, x, R, s, u, seg, in_range)
                sensing = in_range != 0
                tau_agent[sensing] = np.minimum(tau_agent[sensing], t_dep)
                tau = tau_agent.min()         # global simulation step
            else:
                tau = min(next_event_time(A, B, r, x, R, s, u, seg, in_range),
                          time_to_switch.min(), T - tt)

            # ---- agent states at the end of the interval --------------------
            switch_event = np.abs(tau - time_to_switch) < 1e-9   # reaches/leaves a switching point
            for j in range(num_agn):
                if switch_event[j]:
                    sw_idx[j] += 1
                    if u[j] != 0:             # moving -> start dwelling
                        u_next[j] = 0.0
                        ii[j] += 1
                    else:                     # dwelling -> move to next switching point
                        u_next[j] = np.sign(theta[j, ii[j]] - theta[j, ii[j] - 1])
                    s_next[j] = theta[j, ii[j] - 1]
                else:
                    u_next[j] = u[j]
                    s_next[j] = s[j] + u[j] * tau

            # ---- uncertainty over the interval ------------------------------
            R_new, add_R = update_uncertainty(A, B, r, x, R, s, u, seg, in_range, tau)
            integral_R[x] += add_R

            # ---- which agents update their gradient at this event -----------
            update_agent = np.ones(num_agn, dtype=bool)
            if decentral:
                update_agent = tau_agent - tau <= 1e-9              # own event
                if R_new == 0 and communicate_reset:
                    update_agent[:] = True                          # non-local depletion event
                # neighbours sharing the target (tested at both ends of the interval)
                update_agent |= _share_target(s, s_next, x, r)

            # ---- IPA: dR/d(theta, W) over the interval ----------------------
            for j in range(num_agn):
                if update_agent[j] and ii[j] > 0:
                    k = slice(0, ii[j])       # switching points reached so far
                    interval = tt - t_last_update[j] + tau   # time since this agent's last update
                    t_last_update[j] = tt + tau

                    sg = seg[j]               # sensing segment
                    if s[j] == x and u[j] == 0:   # dwelling exactly on the target: p has a kink
                        sg = {"zero": 1, "left": 2, "right": 3}[on_target_rule]
                    add_T = dR_dtheta[j, k] * interval            # contribution of this interval
                    add_W = dR_dW[j, k] * interval
                    if sg == 2 or sg == 3:    # target within sensing range of agent j
                        sgn = 2 * sg - 5      # -1: target to the right (2), +1: to the left (3)
                        if in_range.sum() < 2:
                            G, add_G = interval, interval ** 2 / 2
                        else:
                            G, add_G = coverage_gain(r, x, s, u, seg, in_range, j, interval)
                        c = sgn * B / r
                        add_T = add_T + c * dS_dtheta[j, k] * add_G
                        add_W = add_W + c * dS_dW[j, k] * add_G
                        dR_dtheta[j, k] += c * dS_dtheta[j, k] * G
                        dR_dW[j, k] += c * dS_dW[j, k] * G

                    if R_new == 0:            # R saturated at 0: no sensitivity
                        dR_dtheta[j, k] = 0.0
                        dR_dW[j, k] = 0.0
                        if R == 0:
                            add_T = np.zeros_like(add_T)
                            add_W = np.zeros_like(add_W)
                    p_theta[j, x, k] += add_T
                    p_w[j, x, k] += add_W

                # ---- IPA: ds/d(theta, W) jumps at agent j's switch events ---
                if switch_event[j] and ii[j] > 0:
                    k = slice(0, ii[j])
                    if u[j] != 0 and u_next[j] == 0:                # arrive at a switching point
                        dS_dW[j, k] = 0.0
                        dS_dtheta[j, k] = (np.arange(ii[j]) == ii[j] - 1)
                    elif u[j] == 0 and u_next[j] != 0:              # leave a switching point
                        dS_dW[j, k] -= u_next[j]
                        pts = theta[j, k]
                        dir_in = np.sign(np.diff(np.concatenate(([s0[j]], pts))))   # move that reached point k
                        dir_out = np.concatenate((np.sign(np.diff(pts)), [0.0]))    # move leaving point k
                        dS_dtheta[j, k] -= u_next[j] * (dir_in - dir_out)

            s = s_next.copy()
            u = u_next.copy()
            R = R_new
            tt += tau

    J = integral_R.sum() / T
    grad_theta = p_theta.sum(axis=1) / T
    grad_W = p_w.sum(axis=1) / T
    return grad_theta, grad_W, J


def optimize_trajectories(theta, W, P, s0, u0, iters=200, step_theta=1.0, alpha_decay=0.9,
                          step_W=0.02, min_W=0.01, bounds=None, clamp_iters=10,
                          verbose=0, ipa_options=None):
    """Gradient descent on (theta, W) using IPA gradients.

    Iteration i (1-based) uses step_theta*(1/i)**alpha_decay for theta and
    step_W for the dwell times (clamped at min_W).  bounds=(lo, hi) clamps theta
    during the first clamp_iters-1 iterations.  verbose prints progress every
    `verbose` iterations.  ipa_options is a dict passed to ipa_gradient
    (e.g. {'mode': 'decentralized'}).  Returns (theta, W, cost_history), where
    cost_history[i-1] is J at the start of iteration i.
    """
    ipa_options = ipa_options or {}
    theta = np.array(theta, dtype=float, ndmin=2)
    W = np.array(W, dtype=float, ndmin=2)
    cost_history = np.zeros(iters)
    for i in range(1, iters + 1):
        grad_theta, grad_W, J = ipa_gradient(theta, W, P, s0, u0, **ipa_options)
        theta = theta - (1.0 / i) ** alpha_decay * step_theta * grad_theta
        W = np.maximum(min_W, W - step_W * grad_W)
        if bounds is not None and i < clamp_iters:
            theta = np.clip(theta, bounds[0], bounds[1])
        cost_history[i - 1] = J
        if verbose and i % verbose == 0:
            print("iter %d  J = %.6f" % (i, J))
    return theta, W, cost_history

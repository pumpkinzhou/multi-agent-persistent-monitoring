"""Exact event-driven simulation of the threshold policy, with the IPA gradient.

The nodes follow (1): dR_i/dt = A_i - B_i N_i (N_i agents dwelling), kept >= 0.
An agent dwelling at i departs as soon as R_i <= theta_ii and some neighbour j
(in priority order) has R_j >= theta_ij; it goes to the first such j (equation
(6)) and arrives delta_ij later.  Between events every R_i is linear, so the
event times are exact, and the IPA derivatives dR_i/dTheta are constant.

IPA (equations (8)-(23)): at an event the derivative of every node whose rate
changes jumps by (f_before - f_after) * tau', where tau' is the derivative of
the event time:
    * departure when R_i falls to theta_ii:      tau' = -(R_i' - e_ii) / f_i
    * departure when R_j rises to theta_ij:      tau' = -(R_j' - e_ij) / f_j
    * departure at the instant of an arrival:    tau' = tau' of that arrival
    * arrival:                                   tau' = tau' of the departure
    * R_i falls to 0:                            tau' = -R_i' / f_i   (R_i' -> 0)
"""
import numpy as np

TOL = 1e-10


def _rate(P, R, N):
    f = P.A - P.B * N
    return np.where((R <= 0) & (f <= 0), 0.0, f)


def run(P, theta, gradient=True, trace=False, max_events=1_000_000):
    """Simulate [0, T] with thresholds theta (N, M, M).

    Returns a dict with J, grad (shape of theta, or None) and, if trace, the
    node uncertainty at every event time (t, R) and the agent trips
    (agent, from, to, depart, scheduled arrival). Arrival may be after T.
    """
    M, Na = P.num_nodes, P.num_agents
    theta = np.asarray(theta, dtype=float).reshape(Na, M, M)
    npar = Na * M * M
    R = P.R0.copy()
    Rp = np.zeros((M, npar))
    node = [int(s) for s in P.start]                  # node where the agent dwells, -1 in transit
    dest, t_arr = [-1] * Na, [np.inf] * Na
    tau_arr = [np.zeros(npar) for _ in range(Na)]     # tau' of the agent's last arrival / departure
    N = np.zeros(M)
    for a in range(Na):
        N[node[a]] += 1

    def basis(a, p, q):
        e = np.zeros(npar)
        e[(a * M + p) * M + q] = 1.0
        return e

    t, J, grad = 0.0, 0.0, np.zeros(npar)
    times, Rs, trips = [0.0], [R.copy()], []

    def settle(tags, f_before, Rp_before):
        """Process arrivals, departures and zero crossings at time t."""
        tau_node = {}
        for a in range(Na):                            # arrivals
            if ("arr", a) in tags:
                j = dest[a]
                node[a] = j
                N[j] += 1
                tau_node[j] = tau_arr[a]
        for a in range(Na):                            # departures
            i = node[a]
            if i < 0 or R[i] > theta[a, i, i] + TOL:
                continue
            nxt = next((j for j in P.priority[a][i] if R[j] >= theta[a, i, j] - TOL), None)
            if nxt is None:
                continue
            if ("hit", a) in tags:
                tau = -(Rp_before[i] - basis(a, i, i)) / f_before[i] if gradient else tau_arr[a]
            elif ("cross", a, nxt) in tags:
                tau = -(Rp_before[nxt] - basis(a, i, nxt)) / f_before[nxt] if gradient else tau_arr[a]
            else:
                tau = tau_arr[a]
            N[i] -= 1
            node[a], dest[a] = -1, nxt
            t_arr[a] = t + P.delta[i, nxt]
            if trace:
                trips.append((a, i, nxt, t, t_arr[a]))
            tau_arr[a] = tau
            tau_node[i] = tau
        for i in range(M):                             # R_i reached 0 from above
            if ("zero", i) in tags and i not in tau_node:
                tau_node[i] = -Rp_before[i] / f_before[i] if gradient else 0.0
        if gradient:
            f_after = _rate(P, R, N)
            for i, tau in tau_node.items():
                Rp[i] += (f_before[i] - f_after[i]) * tau

    settle(set(), _rate(P, R, N), Rp.copy())
    for _ in range(max_events):
        f = _rate(P, R, N)
        cand = [(t_arr[a], ("arr", a)) for a in range(Na) if node[a] < 0]
        for i in range(M):
            if R[i] > 0 and f[i] < 0:
                cand.append((t + R[i] / -f[i], ("zero", i)))
        for a in range(Na):
            i = node[a]
            if i < 0:
                continue
            if R[i] > theta[a, i, i] + TOL:
                if f[i] < 0:
                    cand.append((t + (R[i] - theta[a, i, i]) / -f[i], ("hit", a)))
            else:
                for j in P.priority[a][i]:
                    if R[j] < theta[a, i, j] - TOL and f[j] > 0:
                        cand.append((t + (theta[a, i, j] - R[j]) / f[j], ("cross", a, j)))
        t_next = min(c[0] for c in cand) if cand else np.inf
        last = t_next >= P.T
        t_new = P.T if last else t_next
        dt = t_new - t
        R_new = np.maximum(R + f * dt, 0.0)
        J += dt * (R.sum() + R_new.sum()) / 2
        if gradient:
            grad += dt * Rp.sum(axis=0)
        R, t = R_new, t_new
        if last:
            times.append(t)
            Rs.append(R.copy())
            break
        tags = {tag for (tc, tag) in cand if tc <= t_next + TOL}
        for tag in tags:                               # snap the triggering node to its threshold
            if tag[0] == "zero":
                R[tag[1]] = 0.0
            elif tag[0] == "hit":
                R[node[tag[1]]] = theta[tag[1], node[tag[1]], node[tag[1]]]
            elif tag[0] == "cross":
                R[tag[2]] = theta[tag[1], node[tag[1]], tag[2]]
        Rp_before = Rp.copy()
        settle(tags, f, Rp_before)
        times.append(t)
        Rs.append(R.copy())
    else:
        raise RuntimeError("too many events (zero-dwell cycle?)")
    out = {"J": J / P.T, "grad": (grad / P.T).reshape(Na, M, M) if gradient else None}
    if trace:
        out.update(t=np.array(times), R=np.array(Rs), trips=trips)
    return out

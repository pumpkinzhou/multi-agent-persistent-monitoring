"""Event-driven IPA gradient on a graph of line segments (IFAC 2017).

Setting: N agents move on line segments in the plane, agent j on line l(j) with
the 1-D parametric trajectory (switching points theta, dwell times W).  A target
i at distance d_li from line l is sensed with

    p_lij(s) = max(1 - sqrt(d_li^2 + (x_li - s)^2) / r, 0),
    P_i      = 1 - prod over all agents (all lines) of (1 - p),
    dR_i/dt  = A_i - B P_i  (0 while R_i = 0 and A_i <= B P_i),     J = 1/T int sum_i R_i.

IPA.  For a parameter phi of agent j let rho = dR_i/dphi.  While R_i > 0

    d rho / dt = - B * p'_j(s_j(t)) * (ds_j/dphi) * G_j(t),    G_j = prod_{k != j} (1 - p_k),

with p' = dp/ds along the line, G_j the collaboration factor over agents of *all*
lines (the graph-specific part), ds_j/dphi piecewise constant (jumps at agent j's
own switch events, as in 1-D) and rho reset to 0 when R_i hits zero.  Entering or
leaving a sensing range changes G only: rho is continuous (event type 3 of the
paper).  Unlike in 1-D, p' varies with time when d > 0, so it stays inside the
integral.  Here dJ/dphi = 1/T sum_i int rho dt.

Numerics.  Event times that are exact: switches, sensing entry/exit, positions of
the targets' projections.  Between them every integrand is smooth and known in
closed form of t (agent trajectories do not depend on R), so each stretch is
cut into steps of at most max_dt and the integrands are integrated with the
quadratic (Simpson-type) interpolant through the step's end and mid points.  The
depletion time (R hits 0) and the end of the clamped phase are root-finds.
"""
import numpy as np

from .model import trajectory_pieces


def _quad(f0, fm, f1, h):
    """Coefficients (c0, c1, c2) of the quadratic through (0,f0), (h/2,fm), (h,f1)."""
    return f0, (4 * fm - 3 * f0 - f1) / h, 2 * (f0 - 2 * fm + f1) / (h * h)


def _int1(c, t):
    """int_0^t of c0 + c1 s + c2 s^2."""
    return c[0] * t + c[1] * t ** 2 / 2 + c[2] * t ** 3 / 3


def _int2(c, t):
    """int_0^t int_0^s of the same quadratic."""
    return c[0] * t ** 2 / 2 + c[1] * t ** 3 / 6 + c[2] * t ** 4 / 12


def _first_crossing(fun, a, b, want_positive, n=8, iters=60):
    """First tau in [a, b] where fun is > 0 (want_positive) or <= 0 (checked from the
    first sample after a, since R(a) > 0 is known); None if none."""
    prev = a
    for i in range(0 if want_positive else 1, n + 1):
        tau = a + (b - a) * i / n
        v = fun(tau)
        hit = v > 0 if want_positive else v <= 0
        if hit:
            if i == 0:
                return a
            lo, hi = prev, tau
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                vm = fun(mid)
                if (vm > 0) if want_positive else (vm <= 0):
                    hi = mid
                else:
                    lo = mid
            return hi
        prev = tau
    return None


def _breakpoints(T, pieces, sensing_agents, xs, ds, r):
    """Times at which anything changes for a target: switches and sensing crossings."""
    pts = [0.0, T]
    for m, j in enumerate(sensing_agents):
        pc = pieces[j]
        pts.extend(pc.edges[1:-1])
        h = np.sqrt(max(r * r - ds[m] * ds[m], 0.0))
        levels = (xs[m] - h, xs[m], xs[m] + h)
        for k in range(pc.u.size):
            if pc.u[k] == 0:
                continue
            ta, tb = pc.edges[k], pc.edges[k + 1]
            for c in levels:
                t = ta + (c - pc.s[k]) / pc.u[k]
                if ta < t < tb:
                    pts.append(t)
    pts = np.unique(np.asarray(pts))
    return pts[np.concatenate(([True], np.diff(pts) > 1e-12))]


def _leave_one_out(q):
    """prod_{k != j} q[:, k] for every j (no division)."""
    n, m = q.shape
    one = np.ones((n, 1))
    left = np.cumprod(np.concatenate((one, q[:, :-1]), axis=1), axis=1)
    right = np.cumprod(np.concatenate((one, q[:, :0:-1]), axis=1), axis=1)[:, ::-1]
    return left * right


def _target(P, i, pieces, line_of, max_dt, rule_side):
    """Cost and gradient contributions of one target.  Returns (IR, g_theta, g_W, sensing_agents)."""
    T, r, B, A = P.T, P.r, P.B, P.A[i]
    sensing_agents = np.flatnonzero(P.segment_distance[line_of, i] < r)   # agents (any line) within reach of target i
    K = pieces[0].dtheta.shape[1]
    if sensing_agents.size == 0:
        return P.R0[i] * T + A * T * T / 2, None, None, sensing_agents
    xs, ds = P.x[line_of[sensing_agents], i], P.d[line_of[sensing_agents], i]
    m = sensing_agents.size
    zero_off = ds == 0
    pts = _breakpoints(T, pieces, sensing_agents, xs, ds, r)

    R = P.R0[i]
    clamped = False
    IR = 0.0
    rho_t = np.zeros((m, K))
    rho_w = np.zeros((m, K))
    g_t = np.zeros((m, K))
    g_w = np.zeros((m, K))

    for t0, t1 in zip(pts[:-1], pts[1:]):
        tm = 0.5 * (t0 + t1)
        sa = np.empty(m)
        uu = np.empty(m)
        dst = np.empty((m, K))
        dsw = np.empty((m, K))
        for a, j in enumerate(sensing_agents):
            pc = pieces[j]
            k = min(max(np.searchsorted(pc.edges, tm) - 1, 0), pc.u.size - 1)
            sa[a] = pc.s[k] + pc.u[k] * (t0 - pc.edges[k])
            uu[a] = pc.u[k]
            dst[a], dsw[a] = pc.dtheta[k], pc.dW[k]
        s_mid = sa + uu * (tm - t0)
        dist_mid = np.sqrt(ds ** 2 + (xs - s_mid) ** 2)
        act = dist_mid < r
        side = np.sign(xs - s_mid)
        on = (uu == 0) & (np.abs(xs - s_mid) < 1e-12)
        side = np.where(on, rule_side, side)

        n = max(1, int(np.ceil((t1 - t0) / max_dt))) if act.any() else 1
        L = t1 - t0
        h = L / n
        tt = t0 + np.linspace(0.0, L, 2 * n + 1)
        s = sa[None, :] + uu[None, :] * (tt[:, None] - t0)
        dx = xs[None, :] - s
        dist = np.sqrt(ds[None, :] ** 2 + dx ** 2)
        p = np.where(act[None, :], np.maximum(1 - dist / r, 0.0), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(zero_off[None, :], side[None, :] / r, dx / (r * dist))
        slope = np.where(act[None, :], slope, 0.0)
        q = 1.0 - p
        G = _leave_one_out(q)
        gfun = A - B * (1.0 - q.prod(axis=1))          # dR/dt unclamped
        qfun = slope * G                               # integrand of rho'

        Q = np.zeros(m)      # int of qfun since the start of the current accumulation
        IQ = np.zeros(m)     # int of Q
        hacc = 0.0

        def flush(reset_rho):
            nonlocal Q, IQ, hacc, rho_t, rho_w
            g_t[:] += rho_t * hacc - B * dst * IQ[:, None]
            g_w[:] += rho_w * hacc - B * dsw * IQ[:, None]
            if reset_rho:
                rho_t[:] = 0.0
                rho_w[:] = 0.0
            else:
                rho_t += -B * dst * Q[:, None]
                rho_w += -B * dsw * Q[:, None]
            Q = np.zeros(m)
            IQ = np.zeros(m)
            hacc = 0.0

        for kstep in range(n):
            cg = _quad(gfun[2 * kstep], gfun[2 * kstep + 1], gfun[2 * kstep + 2], h)
            cq = [_quad(qfun[2 * kstep, a], qfun[2 * kstep + 1, a], qfun[2 * kstep + 2, a], h)
                  for a in range(m)] if act.any() else None
            a_lo = 0.0
            guard = 0
            while a_lo < h - 1e-14 and guard < 50:
                guard += 1
                if clamped:
                    te = _first_crossing(lambda tau: cg[0] + cg[1] * tau + cg[2] * tau * tau,
                                         a_lo, h, True)
                    if te is None:
                        break
                    clamped = False
                    R = 0.0
                    a_lo = te
                    continue
                b_hi = h
                dep = False
                if R <= (A + B) * (h - a_lo) + 1e-12:
                    base = _int1(cg, a_lo)
                    te = _first_crossing(lambda tau: R + _int1(cg, tau) - base,
                                         a_lo, h, False)
                    if te is not None:
                        b_hi, dep = te, True
                w = b_hi - a_lo
                I1 = _int1(cg, b_hi) - _int1(cg, a_lo)
                IR += R * w + (_int2(cg, b_hi) - _int2(cg, a_lo) - _int1(cg, a_lo) * w)
                if cq is not None:
                    for a in range(m):
                        c = cq[a]
                        q1 = _int1(c, b_hi) - _int1(c, a_lo)
                        q2 = _int2(c, b_hi) - _int2(c, a_lo) - _int1(c, a_lo) * w
                        IQ[a] += Q[a] * w + q2
                        Q[a] += q1
                hacc += w
                R = 0.0 if dep else R + I1
                if dep:
                    flush(True)
                    clamped = True
                a_lo = b_hi
        if not clamped:
            flush(False)
        else:
            rho_t[:] = 0.0
            rho_w[:] = 0.0
    return IR, g_t, g_w, sensing_agents


def ipa_gradient_graph(theta, W, P, line_of, s0, u0, max_dt=0.25, on_target_rule="zero"):
    """IPA gradient of J on the line graph.

    theta, W : (N, K) switching points (arc length along the agent's line) / dwell times
    P        : GraphProblem
    line_of  : (N,) line index of each agent
    s0, u0   : (N,) initial positions / directions
    max_dt   : largest quadrature step (smaller = more accurate)
    on_target_rule : for d = 0 and an agent dwelling on the target ('zero', 'left', 'right'),
               as in the 1-D code

    Returns (grad_theta, grad_W, J).
    """
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    W = np.atleast_2d(np.asarray(W, dtype=float))
    line_of = np.asarray(line_of, dtype=int)
    s0 = np.asarray(s0, dtype=float)
    u0 = np.asarray(u0, dtype=float)
    N, K = theta.shape
    rule_side = {"zero": 0.0, "left": 1.0, "right": -1.0}[on_target_rule]
    lengths = P.length[line_of]
    if np.any((s0 < 0) | (s0 > lengths)) or np.any((theta < 0) | (theta > lengths[:, None])):
        raise ValueError("Initial positions and switching points must lie on their segments")
    if np.any((theta[:, 0] != s0) & (np.sign(theta[:, 0] - s0) != u0)):
        raise ValueError("Initial direction must point toward the first stop")
    pieces = [trajectory_pieces(theta[j], W[j], s0[j], u0[j], P.T) for j in range(N)]
    grad_t = np.zeros((N, K))
    grad_w = np.zeros((N, K))
    J = 0.0
    for i in range(P.num_targets):
        IR, gt, gw, sensing_agents = _target(P, i, pieces, line_of, max_dt, rule_side)
        J += IR
        if gt is not None:
            grad_t[sensing_agents] += gt
            grad_w[sensing_agents] += gw
    return grad_t / P.T, grad_w / P.T, J / P.T


def optimize_graph(theta, W, P, line_of, s0, u0, iters=200, step_theta=0.01, alpha_decay=1.0,
                   step_W=0.02, min_W=0.0, bounds=None, clamp_iters=20, verbose=0, **ipa_options):
    """Gradient descent on (theta, W) with the graph IPA gradient.

    Iteration i (1-based) uses step_theta*(1/i)**alpha_decay for theta and step_W for W
    (clamped at min_W).  bounds is an (N, 2) array of [lo, hi] per agent applied to
    theta during the first clamp_iters-1 iterations.  Returns (theta, W, cost_history).
    """
    theta = np.array(theta, dtype=float, ndmin=2)
    W = np.array(W, dtype=float, ndmin=2)
    # Physical limits apply even after the temporary target-span bounds expire.
    lengths = P.length[np.asarray(line_of, dtype=int)][:, None]
    theta = np.clip(theta, 0.0, lengths)
    # Preserve the specified initial direction for starts inside a segment.
    start = np.asarray(s0, dtype=float)
    direction = np.asarray(u0)
    first_min = np.where(direction > 0, start, 0.0)
    first_max = np.where(direction < 0, start, lengths[:, 0])
    cost = np.zeros(iters)
    for i in range(1, iters + 1):
        gt, gw, J = ipa_gradient_graph(theta, W, P, line_of, s0, u0, **ipa_options)
        theta = theta - (1.0 / i) ** alpha_decay * step_theta * gt
        W = np.maximum(min_W, W - step_W * gw)
        if bounds is not None and i < clamp_iters:
            theta = np.clip(theta, bounds[:, :1], bounds[:, 1:])
        theta = np.clip(theta, 0.0, lengths)
        theta[:, 0] = np.clip(theta[:, 0], first_min, first_max)
        cost[i - 1] = J
        if verbose and i % verbose == 0:
            print("iter %d  J = %.6f" % (i, J))
    return theta, W, cost

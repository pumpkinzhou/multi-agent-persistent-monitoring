"""Target uncertainty model: sensing geometry, dR/dt polynomial, event times.

Each target x (growth rate A, uncertainty R) is sensed by agents at positions
s with velocities u in {-1, 0, +1}.  The sensing function of an agent at
distance d is p = max(1 - |d|/r, 0), the joint coverage is
P = 1 - prod_i (1 - p_i) and

    dR/dt = A - B*P,   except dR/dt = 0 while R = 0 and A <= B*P.

Within a sensing segment each p_i is linear in t, so dR/dt is an exact
polynomial (coefficients in highest-power-first order, like np.polyval).
"""
import numpy as np


def sensing_segment(x, r, s, u):
    """Which linear piece of p an agent is on (purely geometric).

    p(d) = max(1 - |d|/r, 0), d = s - x, has kinks at x - r, x and x + r only:

            x-r            x            x+r
         1   |      2      |      3      |   4

        1, 4   out of range          p = 0
        2      left of the target    p = 1 - (x-s)/r
        3      right of the target   p = 1 - (s-x)/r

    Intervals are half-open towards the direction of motion ([ ) for u >= 0,
    ( ] for u < 0), i.e. the result is the piece the agent is about to enter
    when it sits on a kink.  s and u may be scalars or equal-size arrays.
    """
    s = np.asarray(s, dtype=float)
    u = np.asarray(u, dtype=float)
    fwd = u >= 0
    seg = (1
           + np.where(fwd, s + r >= x, s + r > x)
           + np.where(fwd, s >= x, s > x)
           + np.where(fwd, s >= x + r, s > x + r))
    return seg.astype(int)


def sensing_profile(x, r, s, u, seg):
    """Linear-in-time sensing function p(t) = a + b*t of one agent on piece `seg`."""
    if seg == 2:                  # left of the target: d = x - s - u*t
        return 1 - (x - s) / r, u / r
    if seg == 3:                  # right of the target: d = s - x + u*t
        return 1 - (s - x) / r, -u / r
    return 0.0, 0.0               # out of range (seg 1 and 4)


def uncertainty_rate(A, B, r, x, s, u, seg):
    """Polynomial dR/dt = A - B*P(t) of a target seen by any number of agents.

    s, u, seg hold only the agents in sensing range (empty => dR/dt = A).
    The clamp R >= 0 is not applied here.
    """
    q = np.array([1.0])                       # q(t) = prod_i (1 - p_i(t))
    for k in range(len(s)):
        a, b = sensing_profile(x, r, s[k], u[k], seg[k])
        q = np.convolve(q, [-b, 1 - a])
    rate = B * q
    rate[-1] += A - B
    return rate


def first_positive_root(p, tol=1e-9):
    """Smallest real root t > tol of the polynomial p, or inf.

    Roots with a numerically negligible imaginary part (|imag| < 1e-9) count as
    real.  Degree <= 2 is solved in closed form, higher degrees use np.roots.
    """
    p = np.asarray(p, dtype=float)
    nz = np.flatnonzero(p)
    p = p[nz[0]:] if nz.size else p[:0]       # drop leading zeros
    n = p.size
    if n <= 1:
        rt = np.array([])
    elif n == 2:
        rt = np.array([-p[1] / p[0]])
    elif n == 3:
        a, b, c = p
        disc = b * b - 4 * a * c
        if disc >= 0:
            q = -0.5 * (b + (np.sign(b) if b != 0 else 1.0) * np.sqrt(disc))   # stable form
            rt = np.array([0.0]) if q == 0 else np.array([q / a, c / q])
        elif np.sqrt(-disc) / (2 * abs(a)) < 1e-9:     # complex pair, negligible imaginary part
            rt = np.array([-b / (2 * a)])
        else:
            rt = np.array([])
    else:
        rt = np.roots(p)
        rt = rt[np.abs(rt.imag) < 1e-9].real
    rt = rt[rt > tol]
    return float(rt.min()) if rt.size else np.inf


def depletion_time(A, B, r, x, R, s, u, seg, in_range):
    """Next saturation event of R for one target (R hits 0 / leaves 0).

    R > 0:   first t > 0 with R(t) = 0, a root of R + int_0^t dR/dt.
    R == 0:  first t > 0 at which dR/dt turns positive, if dR/dt < 0 now.
    Only agents flagged in in_range influence R.  Returns inf if nobody senses
    the target or no such time exists.  The caller takes the minimum with the
    next geometry event (agents are assumed to stay on their sensing segment).
    """
    idx = np.asarray(in_range) != 0
    if not idx.any():
        return np.inf
    s, u, seg = np.asarray(s)[idx], np.asarray(u)[idx], np.asarray(seg)[idx]
    rate = uncertainty_rate(A, B, r, x, s, u, seg)
    if R > 0:
        return first_positive_root(np.polyint(rate, k=R), 0.0)
    if np.polyval(rate, 0.0) < -1e-9:     # strictly clamped; ~0 means we are at the departure instant
        return first_positive_root(rate)
    return np.inf


def next_event_time(A, B, r, x, R, s, u, seg, in_range):
    """Time until the next uncertainty-model event for one target (inf if none).

    Two kinds of event end a stretch over which dR/dt is a fixed polynomial:
    sensing geometry (an agent crosses x - r, x or x + r) and saturation of R
    (see depletion_time).  Agent switch events are handled by ipa_gradient.
    """
    s = np.atleast_1d(np.asarray(s, dtype=float))
    u = np.atleast_1d(np.asarray(u, dtype=float))
    seg = np.atleast_1d(np.asarray(seg))
    in_range = np.atleast_1d(np.asarray(in_range))
    edges = np.array([x - r, x, x + r])
    t_cross = np.full(s.size, np.inf)
    up = (u == 1) & (seg <= edges.size)
    down = (u == -1) & (seg > 1)
    t_cross[up] = edges[seg[up] - 1] - s[up]
    t_cross[down] = s[down] - edges[seg[down] - 2]
    return min(t_cross.min(), depletion_time(A, B, r, x, R, s, u, seg, in_range))


def update_uncertainty(A, B, r, x, R, s, u, seg, in_range, tau):
    """Advance one target's uncertainty R by tau.

    Returns (R_new, add_R): the uncertainty at the end of the interval and the
    integral of R over it (contribution to the cost).  Exact polynomial
    integration, valid while every agent stays on its sensing segment and R
    does not saturate inside the interval (tau <= next_event_time).  R_new below
    1e-9 is snapped to exactly 0: this is how R sitting at its lower bound is
    represented.
    """
    idx = np.asarray(in_range) != 0
    if not idx.any():                          # nobody senses the target: dR/dt = A
        R_new = R + A * tau
        add_R = R * tau + A * tau ** 2 / 2
    else:
        rate = uncertainty_rate(A, B, r, x, np.asarray(s)[idx], np.asarray(u)[idx], np.asarray(seg)[idx])
        R_poly = np.polyint(rate, k=R)         # R(t) = R + int_0^t dR/dt
        R_new = np.polyval(R_poly, tau)
        add_R = np.polyval(np.polyint(R_poly), tau)
    add_R = max(add_R, 0.0)                    # rounding noise only
    if R_new < 1e-9:
        R_new = 0.0
    return float(R_new), float(add_R)

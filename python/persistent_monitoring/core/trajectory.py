"""Agent trajectories: switching points theta, dwell times W."""
import numpy as np


def switch_times(theta, W, s0):
    """Times an agent reaches and leaves each switching point.

    Returns [arrive_1, leave_1, arrive_2, leave_2, ...] (length 2*len(theta)).
    The agent moves at unit speed to theta[k], dwells W[k], then continues.
    """
    theta = np.asarray(theta, dtype=float).ravel()
    W = np.asarray(W, dtype=float).ravel()
    # arrival[k] = arrival[k-1] + W[k-1] + |theta[k-1] - theta[k]|
    steps = np.concatenate(([abs(theta[0] - s0)], W[:-1] + np.abs(np.diff(theta))))
    arrival = np.cumsum(steps)
    leave = arrival + W
    out = np.empty(2 * theta.size)
    out[0::2] = arrival
    out[1::2] = leave
    return out


def init_trajectory(a, b, w0, max_switch, pattern, tar):
    """Initial switching points theta and dwell times W for one agent.

    pattern 'oscillate': oscillate between b and a (tar is ignored)
    pattern 'sweep':     sweep through the targets in [a, b] (forth and back),
                         stopping at each target (needs at least 2 targets in
                         [a, b]).  a and b only select the targets, so the sweep
                         starts at the first target in range, not at a.
    w0:                  initial dwell time at every switching point
    """
    if not (isinstance(max_switch, (int, np.integer)) and max_switch >= 1):
        raise ValueError("maxSwitch must be a positive integer.")
    if pattern == "oscillate":
        theta = np.empty(max_switch)
        theta[0::2] = b
        theta[1::2] = a
    elif pattern == "sweep":
        tar = np.asarray(tar, dtype=float)
        tar = tar[(tar >= a) & (tar <= b)]
        if tar.size < 2:
            raise ValueError("pattern 'sweep' needs at least 2 targets in [%g, %g], found %d."
                             % (a, b, tar.size))
        cycle = np.concatenate((tar, tar[-2:0:-1]))      # there-and-back visiting order
        theta = cycle[np.arange(max_switch) % cycle.size]
    else:
        raise ValueError("pattern must be 'oscillate' or 'sweep'")
    return theta, w0 * np.ones(max_switch)


def agent_position(theta, W, s0, t):
    """Arc-length position s(t) of one agent: piecewise linear through the switching points."""
    sw = switch_times(theta, W, s0)
    knots_t = np.concatenate(([0.0], sw))
    knots_s = np.concatenate(([s0], np.repeat(np.asarray(theta, dtype=float).ravel(), 2)))
    return np.interp(t, knots_t, knots_s)

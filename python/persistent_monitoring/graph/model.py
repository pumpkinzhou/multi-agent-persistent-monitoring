"""Agent trajectories as piecewise-linear pieces with state sensitivities.

An agent's position s(t) is piecewise linear (move at u = +-1 or dwell at u = 0).
Between its own switch events the sensitivities ds/dtheta and ds/dW are constant,
so a trajectory is described by pieces (t_start, t_end, s_start, u, dS_dtheta,
dS_dW).  The jumps at the arrival / leaving events are those of the 1-D IPA
(TAC 2018); they do not depend on where the targets are.
"""
from dataclasses import dataclass

import numpy as np

from ..core.trajectory import switch_times
from ..line1d.ipa import ShortTrajectoryError


@dataclass
class TrajectoryPieces:
    edges: np.ndarray       # (m+1,) piece boundaries, edges[0] = 0, edges[-1] = T
    s: np.ndarray           # (m,) position at the start of each piece
    u: np.ndarray           # (m,) velocity on each piece
    dtheta: np.ndarray      # (m, K) ds/dtheta on each piece
    dW: np.ndarray          # (m, K) ds/dW on each piece


def trajectory_pieces(theta, W, s0, u0, T):
    """Split one agent's trajectory on [0, T] into pieces of constant velocity.

    Each piece (a move at u = +1 or -1, or a dwell at u = 0) comes with the
    sensitivities ds/dtheta and ds/dW of the agent's position, which are
    constant on it.  The result is used for every target.
    """
    theta = np.asarray(theta, dtype=float).ravel()
    W = np.asarray(W, dtype=float).ravel()
    K = theta.size
    sw = switch_times(theta, W, s0)
    if sw[-1] < T:
        raise ShortTrajectoryError(
            "agent runs out of switching points at t = %.3g < T = %g. "
            "Add switching points (columns of theta / W) or shorten T." % (sw[-1], T))
    d_theta = np.zeros(K)
    d_W = np.zeros(K)
    ii = 0
    t, s, u = 0.0, float(s0), float(u0)
    edges, ss, uu, dth, dw = [0.0], [], [], [], []
    for e in range(2 * K):
        te = min(sw[e], T)
        if te > t:
            edges.append(te)
            ss.append(s)
            uu.append(u)
            dth.append(d_theta.copy())
            dw.append(d_W.copy())
        if sw[e] >= T:
            break
        t = te
        if e % 2 == 0:                      # arrive at switching point ii
            ii += 1
            s, u = theta[ii - 1], 0.0
            d_W[:ii] = 0.0
            d_theta[:ii] = 0.0
            d_theta[ii - 1] = 1.0
        else:                               # leave switching point ii-1
            u = float(np.sign(theta[ii] - theta[ii - 1]))
            s = theta[ii - 1]
            d_W[:ii] -= u
            pts = theta[:ii]
            dir_in = np.sign(np.diff(np.concatenate(([s0], pts))))
            dir_out = np.concatenate((np.sign(np.diff(pts)), [0.0]))
            d_theta[:ii] -= u * (dir_in - dir_out)
    return TrajectoryPieces(np.array(edges), np.array(ss), np.array(uu), np.array(dth), np.array(dw))

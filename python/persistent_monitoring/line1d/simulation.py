"""Time-stepped simulation of 1-D trajectories (for animation and cross-checks)."""
import numpy as np

from ..core.trajectory import agent_position


def simulate_line(P, theta, W, s0, dt=0.02):
    """Euler simulation of the target uncertainties for trajectories (theta, W).

    Returns (t, s, R, J): times (nt,), agent positions (N, nt), target
    uncertainties (nt, n_targets) in the order of P.targets, and the running cost
    J(t) = 1/t int_0^t sum_i R_i (nt,).  Accuracy is O(dt); use ipa_gradient for the
    exact cost.
    """
    theta = np.atleast_2d(theta)
    W = np.atleast_2d(W)
    s0 = np.atleast_1d(s0)
    tar = P.targets
    t = np.arange(0.0, P.T + dt / 2, dt)
    s = np.array([agent_position(theta[j], W[j], s0[j], t) for j in range(theta.shape[0])])
    A, B, r = P.A[tar], P.B, P.r
    R = np.empty((t.size, tar.size))
    R[0] = P.R0[tar]
    for k in range(t.size - 1):
        p = np.maximum(1.0 - np.abs(s[:, k, None] - tar[None, :]) / r, 0.0)       # (N, n)
        R[k + 1] = np.maximum(0.0, R[k] + (A - B * (1.0 - np.prod(1.0 - p, axis=0))) * dt)
    total = R.sum(axis=1)
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (total[1:] + total[:-1]) * dt)))
    J = np.divide(cum, t, out=np.full_like(cum, total[0]), where=t > 0)
    return t, s, R, J

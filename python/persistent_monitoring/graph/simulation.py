"""Time-stepped simulation of a finished allocation (for animation and cross-checks)."""
import numpy as np

from ..core.trajectory import agent_position


def simulate(P, result, dt=0.01):
    """Euler simulation of the uncertainties for an allocation result.

    Returns (t, xy, R, J): times (nt,), planar agent positions (N, nt, 2), target
    uncertainties (nt, n) and the running cost J(t) = 1/t int_0^t sum_i R_i (nt,).
    Accuracy is O(dt); use ipa_gradient_graph for the exact cost.
    """
    t = np.arange(0.0, P.T + dt / 2, dt)
    N = result["theta"].shape[0]
    xy = np.empty((N, t.size, 2))
    for j in range(N):
        line = int(result["line_of"][j])
        stops = np.append(result["theta"][j], result["s0"][j])
        if np.any((stops < 0) | (stops > P.length[line])):
            raise ValueError("Trajectory leaves its assigned segment")
        s = agent_position(result["theta"][j], result["W"][j], result["s0"][j], t)
        xy[j] = P.position(line, s)
    R = np.empty((t.size, P.num_targets))
    R[0] = P.R0
    for k in range(t.size - 1):
        dist = np.linalg.norm(P.X[None, :, :] - xy[:, k, None, :], axis=2)      # (N, n)
        p = np.maximum(1.0 - dist / P.r, 0.0)
        cover = 1.0 - np.prod(1.0 - p, axis=0)
        R[k + 1] = np.maximum(0.0, R[k] + (P.A - P.B * cover) * dt)
    total = R.sum(axis=1)
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (total[1:] + total[:-1]) * dt)))
    J = np.divide(cum, t, out=np.full_like(cum, total[0]), where=t > 0)
    return t, xy, R, J

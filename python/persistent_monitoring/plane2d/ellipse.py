"""Targets, sensing and uncertainty dynamics for elliptical trajectories."""
from dataclasses import dataclass

import numpy as np


@dataclass
class EllipseProblem:
    """Persistent monitoring of M fixed targets by N agents that move on ellipses at speed 1.

    T      horizon
    x      (M, 2) target positions
    A, B   (M,) uncertainty growth rate / maximal reduction rate (B > A)
    R0     (M,) initial uncertainty
    r      sensing range, p_ij = max(0, 1 - d_ij / r)
    rho0   (N,) initial eccentric anomaly of every agent

    An agent's parameters are Theta_j = [X, Y, a, b, phi] (centre, semi-axes, orientation).
    """
    T: float
    x: np.ndarray
    A: np.ndarray
    B: np.ndarray
    R0: np.ndarray
    r: float
    rho0: np.ndarray

    @property
    def num_targets(self):
        return len(self.A)

    @property
    def num_agents(self):
        return len(self.rho0)


def make_ellipse_problem(T, x, A, B, R0, r, rho0):
    x = np.asarray(x, dtype=float).reshape(-1, 2)
    M = len(x)
    A, B, R0 = (np.broadcast_to(np.asarray(v, dtype=float), (M,)).copy() for v in (A, B, R0))
    if np.any(B <= A) or np.any(A <= 0):
        raise ValueError("need B > A > 0")
    return EllipseProblem(float(T), x, A, B, R0, float(r), np.atleast_1d(np.asarray(rho0, dtype=float)))


def ellipse_example_parameters():
    """The initial parameters [X, Y, a, b, phi] of the two agents in the example."""
    return np.array([[5.0, 5.0, 6.5, 5.0, 0.0],
                     [15.0, 15.0, 6.5, 5.0, np.pi / 2]])


def ellipse_example_problem(T=300.0):
    """Two agents, eight targets on a 3 x 3 grid with spacing 5 without the centre, A = 1.5, B = 10,
    R(0) = 15, r = 5, initial phases zero.  The centre (10, 10) of the grid is left out.
    """
    x = [(px, py) for py in (5, 10, 15) for px in (5, 10, 15) if (px, py) != (10, 10)]
    return make_ellipse_problem(T, x, 1.5, 10.0, 15.0, 5.0, [0.0, 0.0])

"""Problem definition."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Problem:
    """1-D persistent monitoring problem.

    L, T      mission space [0, L] and horizon
    r, B      sensing range and maximum sensing reduction rate
    A, R0     arrays of length L+1: uncertainty growth rate / initial
              uncertainty at each integer position (A == 0 where there is no
              target; target x is stored at index x)
    """
    L: int
    T: float
    r: float
    B: float
    A: np.ndarray
    R0: np.ndarray

    @property
    def targets(self):
        """Integer positions of the targets."""
        return np.flatnonzero(self.A)


def make_problem(L, T, tar, A=1.0, R0=1.0, r=2.0, B=5.0):
    """Problem with the same growth rate A and initial uncertainty R0 at every target."""
    tar = np.asarray(tar, dtype=int)
    growth = np.zeros(L + 1)
    growth[tar] = A
    init = np.zeros(L + 1)
    init[tar] = R0
    return Problem(L=L, T=T, r=r, B=B, A=growth, R0=init)


def example_params():
    """Default problem: 8 equally spaced targets on [0, 45]."""
    return make_problem(L=45, T=300, tar=np.arange(5, 41, 5), A=0.8, R0=1.0, r=3.0, B=5.0)

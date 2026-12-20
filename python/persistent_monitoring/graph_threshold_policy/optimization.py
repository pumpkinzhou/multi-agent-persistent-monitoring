"""Gradient descent on the thresholds, equation (24)."""
import numpy as np

from .simulation import run


def optimize_thresholds(P, theta, iters=300, step=1.0, alpha=0.5, verbose=0):
    """theta <- max(theta - (1/l)^alpha * step * grad J, 0).  Returns (theta, cost history)."""
    theta = np.array(theta, dtype=float)
    hist = np.zeros(iters)
    for l in range(1, iters + 1):
        r = run(P, theta)
        hist[l - 1] = r["J"]
        theta = np.maximum(theta - (1.0 / l) ** alpha * step * r["grad"], 0.0)
        if verbose and l % verbose == 0:
            print("iter %d  J = %.6f" % (l, r["J"]))
    return theta, hist

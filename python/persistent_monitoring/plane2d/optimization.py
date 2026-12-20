"""Gradient descent on the ellipse parameters."""
import numpy as np

from .simulation import run_euler


def optimize_ellipses(P, theta, iters=300, step=1e-4, alpha=0.7, scale=None, verbose=0, **kwargs):
    """theta <- theta - (1/iteration)^alpha * step * scale * grad, with the gradient of `run_euler`.

    `scale` (5,) multiplies the step of [X, Y, a, b, phi] separately.  Extra keyword arguments are passed
    to `run_euler` (time_step, decentralized).  Returns (theta, cost history).
    """
    theta = np.array(theta, dtype=float)
    scale = np.ones(5) if scale is None else np.asarray(scale, dtype=float)
    cost_history = np.zeros(iters)
    for iteration in range(1, iters + 1):
        result = run_euler(P, theta, **kwargs)
        cost_history[iteration - 1] = result["J"]
        theta = theta - (1.0 / iteration) ** alpha * step * scale * result["grad"]
        if verbose and iteration % verbose == 0:
            print("iter %d  J = %.6f" % (iteration, result["J"]))
    return theta, cost_history

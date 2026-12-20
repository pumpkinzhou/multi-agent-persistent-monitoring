"""Two agents on elliptical trajectories monitor eight targets: the ellipse parameters [X, Y, a, b, phi] of both agents are optimised with the
IPA gradient.

    python examples/plane2d/run_ellipse_demo.py [num_iter]
           [--no-plot] [--no-animation] [--save=anim.gif|anim.mp4] [--decentralized]

The figure shows the initial and final ellipses, the cost history and R_i(t) under the final
ellipses; the animation replays the final run.  The cost and the IPA gradient come from the explicit-Euler
time-stepped simulation (`run_euler`, time step 0.1; the gradient is not divided by T and includes the dependence
of the phase on a and b).  With --decentralized an agent keeps its derivative of R_i when R_i hits 0 unless it senses
target i at that instant.  The horizon is T = 300.  The step size is (1/l)^alpha * step * scale with alpha 0.7, step 1e-4 and
scale [1 1 1 1 5].
"""
import sys

import numpy as np

from persistent_monitoring.plane2d import (
    animate_ellipses, ellipse_example_parameters, ellipse_example_problem, optimize_ellipses, plot_ellipses,
    plot_uncertainty, run_euler)

save = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--save=")), None)
known = ("--no-plot", "--no-animation", "--decentralized", "--save=")
unknown = [a for a in sys.argv[1:] if a.startswith("--") and not a.startswith(known)]
if unknown:
    sys.exit("unknown option(s): %s" % " ".join(unknown))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
decentralized = "--decentralized" in sys.argv
iters = int(args[0]) if args else 500
time_step = 0.1
plot = "--no-plot" not in sys.argv
animate = plot and "--no-animation" not in sys.argv

P = ellipse_example_problem(T = 300)
theta0 = ellipse_example_parameters()
theta, cost_history = optimize_ellipses(P, theta0, iters=iters, step=1e-4, alpha=0.7, scale=[1, 1, 1, 1, 5], verbose=50,
                                        decentralized=decentralized, time_step=time_step)
final_run = run_euler(P, theta, time_step=time_step, gradient=False, trace=plot)
cost_history = np.append(cost_history, final_run["J"])  # Include the last update.
print("J: %.3f -> %.3f   (best %.3f)" % (cost_history[0], cost_history[-1], cost_history.min()))
for agent in range(P.num_agents):
    print("agent %d [X, Y, a, b, phi]:" % (agent + 1), np.round(theta[agent], 2))

if plot:
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11, 7))
    plot_ellipses(P, theta0, fig.add_subplot(2, 3, 1), "initial ellipses")
    plot_ellipses(P, theta, fig.add_subplot(2, 3, 2), "optimised ellipses")
    plot_uncertainty(P, final_run, fig.add_subplot(2, 3, 3))
    cost_ax = fig.add_subplot(2, 1, 2)
    cost_ax.plot(np.arange(iters + 1), cost_history, lw=2)
    cost_ax.set_xlabel("iteration")
    cost_ax.set_ylabel("cost J")
    fig.tight_layout()
    if animate:
        animation_fig, animation = animate_ellipses(P, theta, final_run)
        if save:
            from persistent_monitoring.core.plotting import save_animation
            save_animation(animation, save)
            print("animation saved to", save)
    plt.show()

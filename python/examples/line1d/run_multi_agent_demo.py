"""Optimise trajectories of N cooperating agents (centralised IPA).

3 agents, 8 targets (example_params), gradient descent with ipa_gradient.
Run from the python/ folder:  python examples/line1d/run_multi_agent_demo.py [num_iter] [--no-plot] [--no-animation]
[--save=anim.gif|anim.mp4]
"""
import sys

import numpy as np

from persistent_monitoring import example_params, init_trajectory, optimize_trajectories


def main(num_iter=200, plot=True, animate=True, save=None):
    P = example_params()
    num_agn = 3

    # Initial trajectories: each agent sweeps its own third of the targets
    w0, max_switch = 0.5, 300
    tar = P.targets
    edges = [tar.min(), P.L / 3, 2 * P.L / 3, tar.max()]
    theta = np.zeros((num_agn, max_switch))
    W = np.zeros((num_agn, max_switch))
    for n in range(num_agn):
        theta[n], W[n] = init_trajectory(edges[n], edges[n + 1], w0, max_switch, "sweep", tar)
    s0 = np.array([0.0, P.L / 2, P.L])
    u0 = np.sign(theta[:, 0] - s0)

    theta, W, cost_history = optimize_trajectories(
        theta, W, P, s0, u0, iters=num_iter, verbose=10, bounds=(tar.min(), tar.max()))

    if plot:
        import matplotlib.pyplot as plt
        from persistent_monitoring.core.plotting import plot_agent_trajectory, plot_cost_history
        _, (ax1, ax2) = plt.subplots(2, 1)
        for x in tar:
            ax1.plot([0, P.T], [x, x], "--", color="0.6", linewidth=1)    # targets
        for n in range(num_agn):
            plot_agent_trajectory(theta[n], W[n], s0[n], P.T, P.L, color="C%d" % n, ax=ax1)
        plot_cost_history(cost_history, ax=ax2)
        if animate:      # bars: uncertainty of each target, dots: agents with their sensing range
            from persistent_monitoring.line1d.animation import animate_line
            from persistent_monitoring.core.plotting import save_animation
            _, anim = animate_line(P, [dict(name="%d agents" % num_agn, theta=theta, W=W, s0=s0)])
            if save:     # .gif (Pillow) or .mp4 (ffmpeg)
                save_animation(anim, save)
                print("animation saved to", save)
        plt.show()
    return theta, W, cost_history


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--save=")), None)
    main(int(args[0]) if args else 200, plot="--no-plot" not in sys.argv,
         animate="--no-animation" not in sys.argv, save=save)

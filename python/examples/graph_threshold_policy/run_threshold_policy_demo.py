"""ACC 2019 examples: threshold-based policies on graphs, optimised with IPA.

    python examples/graph_threshold_policy/run_threshold_policy_demo.py [two|three|square|five] [num_iter]
           [--no-plot] [--no-animation] [--save=anim.gif|anim.mp4]

two     the paper's one-agent, two-node example (A/B = 0.3): the optimal diagonal is 0 (Theorem 1)
three   one agent, three nodes: the optimal diagonal thresholds are 0 (Theorem 1)
square  one agent, four nodes on a square (the paper reports J = 36.20 after 300 iterations)
five    two agents, five nodes, initial thresholds of the paper: the diagonal does not go to 0

The figure shows the cost against the iteration, the node uncertainties R_i(t)
under the optimised thresholds (the strips mark when each agent travels) and
the graph; the animation replays the same run.
"""
import sys

import numpy as np

from persistent_monitoring.graph_threshold_policy import (
    two_agent_five_node_initial_thresholds, two_agent_five_node_problem, optimize_thresholds, run, one_agent_square_problem, one_agent_three_node_problem, one_agent_two_node_problem)

save = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--save=")), None)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
name = args[0] if args else "two"
iters = int(args[1]) if len(args) > 1 else 300
plot = "--no-plot" not in sys.argv
animate = plot and "--no-animation" not in sys.argv
P = {"two": one_agent_two_node_problem, "three": one_agent_three_node_problem, "square": one_agent_square_problem, "five": two_agent_five_node_problem}[name]()
M, Na = P.num_nodes, P.num_agents

if name in ("two", "three"):             # Theorem 1 setting: only the diagonal matters
    theta0 = np.diag([3.0, 2.0, 1.0][:M])[None]
elif name == "five":                     # the initial thresholds listed in the paper
    theta0 = two_agent_five_node_initial_thresholds()
else:                                    # not listed in the paper for this example: a fixed pattern
    i, j = np.meshgrid(range(M), range(M), indexing="ij")
    theta0 = (1.03 + 2.3 * ((3 * i + 5 * j) % 11))[None]
theta, hist = optimize_thresholds(P, theta0, iters=iters, step=2.0 if name == "five" else 1.0, alpha=0.3)
trace = run(P, theta, gradient=False, trace=plot)
hist = np.append(hist, trace["J"])  # Include the last update.
print("J: %.3f -> %.3f   (best %.3f)" % (hist[0], hist[-1], hist.min()))
for a in range(Na):
    print("agent %d diagonal thresholds:" % (a + 1), np.round(np.diag(theta[a]), 2))

if plot:
    import matplotlib.pyplot as plt
    from persistent_monitoring.graph_threshold_policy.plotting import animate_threshold, plot_uncertainty
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.plot(np.arange(iters + 1), hist, lw=2)
    ax1.set_xlabel("iteration"); ax1.set_ylabel("cost J"); ax1.set_title("IPA gradient descent, " + name)
    plot_uncertainty(P, trace, ax2)
    fig.tight_layout()
    if animate:
        from persistent_monitoring.core.plotting import save_animation
        anim_fig, anim = animate_threshold(P, trace)
        if save:
            save_animation(anim, save)
            print("animation saved to", save)
    plt.show()

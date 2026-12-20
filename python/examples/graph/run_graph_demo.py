"""IFAC 2017 examples: persistent monitoring on a grid of four line segments.

Example 1: 4 agents, one per line.   Example 2: 6 agents, all 10 allocations.
The paper reports J* = 32.59 (example 1) and J* = 15.69 for the best allocation
of example 2 (extra agents on lines 1 and 3), 21.02 for the worst (three agents
on line 1).  Step sizes and iteration counts are not given in the paper, so the
numbers printed here are this implementation's, not a reproduction.

Run from the python/ folder:
    python examples/graph/run_graph_demo.py [1|2] [num_iter] [--no-plot] [--no-animation] [--save=anim.gif|anim.mp4]
"""
import sys

from persistent_monitoring.graph import allocate_agents, paper_problem

save = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--save=")), None)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
example = int(args[0]) if args else 1
iters = int(args[1]) if len(args) > 1 else 300
plot = "--no-plot" not in sys.argv
animate = plot and "--no-animation" not in sys.argv

P = paper_problem(100.0)
num_agents = 4 if example == 1 else 6
results = allocate_agents(P, num_agents, iters=iters, verbose=True)

print("\nranked allocations (agents on lines 1..4):")
for d in results:
    print("  %s  J = %.3f  (initial sweeps: %.3f)" % (d["counts"], d["J"], d["J_init"]))
best = results[0]
print("best allocation %s with J = %.3f" % (best["counts"], best["J"]))

if plot:
    import matplotlib.pyplot as plt
    from persistent_monitoring.graph.plotting import plot_network, plot_graph_trajectories
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, P.num_lines)
    ax_map = fig.add_subplot(gs[0, :2])
    plot_network(P, ax_map)
    ax_map.set_title("mission space")
    ax_cost = fig.add_subplot(gs[0, 2:])
    ax_cost.plot(best["history"], lw=2)
    ax_cost.set_xlabel("iteration"); ax_cost.set_ylabel("J")
    ax_cost.set_title("cost, best allocation %s" % (best["counts"],))
    axes = [fig.add_subplot(gs[1, l]) for l in range(P.num_lines)]
    plot_graph_trajectories(P, best, axes)
    plt.tight_layout()
    if animate:
        from persistent_monitoring.graph.animation import animate_graph
        from persistent_monitoring.core.plotting import save_animation
        anim_fig, anim = animate_graph(P, best)          # bars: uncertainty of each target
        if save:                                         # .gif (Pillow) or .mp4 (ffmpeg)
            save_animation(anim, save)
            print("animation saved to", save)
    plt.show()

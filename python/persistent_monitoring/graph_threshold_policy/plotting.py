"""Plots and animation of a threshold-policy run (matplotlib is imported lazily)."""
import numpy as np


def agent_positions(P, trace, t):
    """(N, len(t), 2) positions of the agents at times t, from the trips of run(..., trace=True)."""
    if P.xy is None:
        raise ValueError("Agent positions and animation require node coordinates (xy)")
    t = np.asarray(t, dtype=float)
    xy = np.asarray(P.xy, dtype=float)
    pos = np.zeros((P.num_agents, t.size, 2))
    for a in range(P.num_agents):
        node = int(P.start[a])
        pos[a] = xy[node]
        for (b, i, j, t0, t1) in sorted((tr for tr in trace["trips"] if tr[0] == a), key=lambda tr: tr[3]):
            pos[a][t > t1] = xy[j]
            on = (t >= t0) & (t <= t1)
            f = ((t[on] - t0) / (t1 - t0))[:, None]
            pos[a][on] = xy[i] + f * (xy[j] - xy[i])
    return pos


def plot_uncertainty(P, trace, ax=None):
    """R_i(t) of every node, with one strip per agent below the axis.

    A coloured bar in an agent's strip is a trip: it spans departure to arrival and carries
    the number of the destination node.  Gaps are the times the agent dwells at a node.
    """
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    top = float(trace["R"].max()) * 1.05
    h = 0.07 * top                                      # strip height
    for i in range(P.num_nodes):
        ax.plot(trace["t"], trace["R"][:, i], label="node %d" % (i + 1), lw=1.3)
    strips = []
    for a in range(P.num_agents):
        lo = -h * (a + 1.3)
        color = "C%d" % (a + 5)
        for (b, i, j, t0, t1) in trace["trips"]:
            if b == a:
                t1 = min(t1, P.T)  # Clip only the displayed trip bar.
                ax.fill_between([t0, t1], lo, lo + h, color=color, alpha=0.7, lw=0)
                if t1 - t0 > 0.012 * P.T:
                    ax.text((t0 + t1) / 2, lo + h / 2, str(j + 1), ha="center", va="center", fontsize=6)
        strips.append((lo + h / 2, "agent %d trips" % (a + 1), color))
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlim(0, P.T)
    ax.set_ylim(-h * (P.num_agents + 1.5), top)
    ticks = [v for v in ax.get_yticks() if v >= 0]
    ax.set_yticks(ticks + [y for y, _, _ in strips])
    ax.set_yticklabels(["%g" % v for v in ticks] + [name for _, name, _ in strips], fontsize=8)
    for tick, (_, _, color) in zip(ax.get_yticklabels()[len(ticks):], strips):
        tick.set_color(color)
    ax.set_xlabel("time t")
    ax.set_ylabel("uncertainty R_i")
    ax.set_title("node uncertainty; bars below: trips (number = destination node)", fontsize=9)
    ax.legend(ncol=P.num_nodes, fontsize=8, loc="upper right")


def animate_threshold(P, trace, dt=0.1, frame_every=2, interval=40):
    """Animate a run: nodes sized and labelled by R_i, agents moving along the edges,
    and R_i(t) with a time cursor.  Returns (fig, anim); keep anim and call plt.show()."""
    import matplotlib.pyplot as plt
    from matplotlib import animation

    t = np.arange(0.0, P.T, dt)
    t = np.append(t[t < P.T], P.T)
    R = np.column_stack([np.interp(t, trace["t"], trace["R"][:, i]) for i in range(P.num_nodes)])
    pos = agent_positions(P, trace, t)
    J = np.concatenate(([0.0], np.cumsum(np.diff(t) * (R[1:].sum(1) + R[:-1].sum(1)) / 2))) / np.maximum(t, dt)
    J[-1] = trace["J"]
    frames = np.append(np.arange(0, t.size - 1, frame_every), t.size - 1)

    fig, (ax, axr) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    xy = np.asarray(P.xy, dtype=float)
    for i in range(P.num_nodes):
        for j in range(i + 1, P.num_nodes):
            if P.adj[i, j] or P.adj[j, i]:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color="0.75", lw=1, zorder=1)
    top = float(R.max()) * 1.05
    nodes = ax.scatter(xy[:, 0], xy[:, 1], s=60, color="tab:red", alpha=0.6, zorder=2)
    labels = [ax.text(x + 0.12, y + 0.12, "", color="tab:red", fontsize=9) for x, y in xy]
    for i, (x, y) in enumerate(xy):
        ax.text(x - 0.12, y - 0.3, str(i + 1), color="k", fontsize=8, ha="right")
    agents = [ax.plot([], [], "s", ms=11, color="C%d" % (a + 5), zorder=3, label="agent %d" % (a + 1))[0]
              for a in range(P.num_agents)]
    pad = 0.08 * max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1.0)
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
    for i in range(P.num_nodes):
        axr.plot(t, R[:, i], lw=1.2)
    cursor = axr.axvline(0, color="k", lw=1)
    axr.set_xlim(0, P.T); axr.set_ylim(0, top)
    axr.set_xlabel("time t"); axr.set_ylabel("uncertainty R_i")

    def draw(k):
        nodes.set_sizes(40 + 400 * R[k] / top)
        for i, lab in enumerate(labels):
            lab.set_text("%.1f" % R[k, i])
        for a, mark in enumerate(agents):
            mark.set_data([pos[a, k, 0]], [pos[a, k, 1]])
        cursor.set_xdata([t[k], t[k]])
        ax.set_title("t = %.1f   J(t) = %.2f" % (t[k], J[k]), fontsize=10)
        return []

    anim = animation.FuncAnimation(fig, lambda i: draw(frames[i]), frames=len(frames), interval=interval,
                                   blit=False, repeat=True)
    anim.draw_frame = draw
    draw(0)
    fig.tight_layout()
    return fig, anim

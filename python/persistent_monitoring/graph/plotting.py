"""Plots for the graph scenario (matplotlib is imported lazily by the callers)."""
import numpy as np

from ..core.trajectory import switch_times


def plot_network(P, ax):
    """Line segments and targets in the plane."""
    for l in range(P.num_lines):
        a = P.position(l, 0.0)
        b = P.position(l, P.length[l])
        ax.plot([a[0], b[0]], [a[1], b[1]], "k-", lw=2)
        ax.text(a[0] + 0.4, a[1] + 0.4, "line %d" % (l + 1), fontsize=8)
    ax.scatter(P.X[:, 0], P.X[:, 1], c="r", s=40)
    for i, (px, py) in enumerate(P.X):
        ax.text(px + 0.3, py + 0.3, str(i + 1), color="r")
    ax.set_aspect("equal")


def plot_graph_trajectories(P, result, axes):
    """s(t) of the agents of an allocation result, one subplot per line.

    axes is a sequence with one matplotlib axis per line; dashed lines mark the
    projections of the targets the line can sense, one colour per agent.
    """
    T = P.T
    for l, ax in enumerate(axes):
        for i in P.targets_on_line(l):
            ax.axhline(P.closest[l, i], color="0.7", ls="--", lw=1)
            ax.text(T, P.closest[l, i], " %d" % (i + 1), color="r", va="center", fontsize=8)
        for j in np.flatnonzero(result["line_of"] == l):
            sw = switch_times(result["theta"][j], result["W"][j], result["s0"][j])
            t = np.concatenate(([0.0], sw))
            s = np.concatenate(([result["s0"][j]], np.repeat(result["theta"][j], 2)))
            n = (t <= T).sum()
            t, s = t[:n], s[:n]
            ax.plot(np.append(t, T), np.append(s, s[-1]), lw=1.4, color="C%d" % (j % 10),
                    label="agent %d" % (j + 1))
        ax.set_title("line %d" % (l + 1), fontsize=9)
        ax.set_xlabel("t"); ax.set_ylabel("s (arc length)")
        ax.set_xlim(0, T)
        ax.legend(fontsize=7, loc="upper right")

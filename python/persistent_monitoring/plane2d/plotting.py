"""Plots and animation of elliptical trajectories (matplotlib is imported lazily)."""
import numpy as np

from .simulation import ellipse_points


def ellipse_curve(theta, num_points=200):
    """(N, num_points, 2) points of the ellipses of every agent (one closed curve each)."""
    anomaly = np.linspace(0.0, 2 * np.pi, num_points)[:, None] * np.ones((1, len(theta)))
    return np.transpose(ellipse_points(np.asarray(theta, dtype=float), anomaly), (1, 0, 2))


def plot_ellipses(P, theta, ax=None, title=None):
    """Targets and the ellipse of every agent."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    curves = ellipse_curve(theta)
    start_positions = ellipse_points(np.asarray(theta, dtype=float), P.rho0)
    for agent, curve in enumerate(curves):
        color = "C%d" % (agent + 3)
        ax.plot(curve[:, 0], curve[:, 1], "--", lw=2, color=color, label="agent %d" % (agent + 1))
        ax.plot(*start_positions[agent], "o", color=color)
    ax.scatter(P.x[:, 0], P.x[:, 1], edgecolors="k", marker="o", facecolors="none", zorder=3)
    for target, (target_x, target_y) in enumerate(P.x):
        ax.annotate(str(target + 1), (target_x, target_y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(title or "elliptical trajectories (dot: start)", fontsize=9)


def plot_uncertainty(P, trace, ax=None):
    """R_i(t) of every target."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    for target in range(P.num_targets):
        ax.plot(trace["t"], trace["R"][:, target], lw=1.2, label="target %d" % (target + 1))
    ax.set_xlim(0, P.T)
    ax.set_xlabel("time t")
    ax.set_ylabel("uncertainty R_i")
    ax.legend(ncol=4, fontsize=7, loc="upper right")


def animate_ellipses(P, theta, trace, frame_every=4, interval=40):
    """Agents moving on their ellipses; the target marker grows with R_i.  Returns (fig, anim)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig, (map_ax, uncertainty_ax) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1, 1.2]})
    plot_ellipses(P, theta, map_ax, title="")
    plot_uncertainty(P, trace, uncertainty_ax)
    frames = range(0, len(trace["t"]), frame_every)
    marker_scale = 600.0 / max(float(trace["R"].max()), 1e-9)
    target_markers = map_ax.scatter(P.x[:, 0], P.x[:, 1], s=marker_scale * trace["R"][0], c="C0", alpha=0.45, zorder=2)
    agent_dots = [map_ax.plot([], [], "o", ms=8, color="C%d" % (agent + 3))[0] for agent in range(P.num_agents)]
    time_cursor = uncertainty_ax.axvline(0, color="k", lw=0.8)
    title = map_ax.set_title("t = 0")

    def draw_frame(k):
        target_markers.set_sizes(marker_scale * trace["R"][k])
        for agent, dot in enumerate(agent_dots):
            dot.set_data([trace["s"][k, agent, 0]], [trace["s"][k, agent, 1]])
        time_cursor.set_xdata([trace["t"][k]] * 2)
        title.set_text("t = %.1f   sum R = %.1f" % (trace["t"][k], trace["R"][k].sum()))
        return [target_markers, time_cursor] + agent_dots

    anim = FuncAnimation(fig, draw_frame, frames=frames, interval=interval, blit=False)
    anim.draw_frame = draw_frame
    return fig, anim

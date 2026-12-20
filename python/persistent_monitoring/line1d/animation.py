"""Animation of 1-D results (matplotlib is imported lazily)."""
import numpy as np

from .simulation import simulate_line


def animate_line(P, runs, dt=0.02, frame_every=15, interval=30):
    """Animate one or more results on the line, one panel per run.

    runs   list of dicts with keys name, theta, W, s0 (e.g. the variants of a
           comparison).  Each panel shows the uncertainty R_i of every target as a
           bar at its position, the agents as dots on the line (with their sensing
           range as a shaded band) and the running cost J(t) in the title.
    Returns (fig, anim); keep a reference to anim and call matplotlib.pyplot.show().
    """
    import matplotlib.pyplot as plt
    from matplotlib import animation

    tar = P.targets
    sims = [simulate_line(P, r["theta"], r["W"], r["s0"], dt) for r in runs]
    top = max(float(sim[2].max()) for sim in sims) * 1.05
    t = sims[0][0]
    frames = np.arange(0, t.size, frame_every)
    fig, axes = plt.subplots(len(runs), 1, figsize=(10, 2.8 * len(runs) + 0.5), squeeze=False,
                             sharex=True)
    panels = []
    for ax, run, (_, s, R, J) in zip(axes[:, 0], runs, sims):
        bars = ax.bar(tar, R[0], width=1.0, color="tab:red", alpha=0.8)
        dots, bands = [], []
        for j in range(s.shape[0]):
            c = "C%d" % (j % 10)
            bands.append(ax.fill_between([s[j, 0] - P.r, s[j, 0] + P.r], -0.04 * top, 0.0,
                                         color=c, alpha=0.3))
            (d,) = ax.plot([s[j, 0]], [-0.02 * top], "o", color=c, ms=10)
            dots.append(d)
        ax.set_xlim(-1, P.L + 1)
        ax.set_ylim(-0.06 * top, top)
        ax.set_ylabel("R")
        panels.append((ax, run, s, R, J, bars, dots, bands))
    axes[-1, 0].set_xlabel("position")

    def update(i):
        k = frames[i]
        for ax, run, s, R, J, bars, dots, bands in panels:
            for bar, h in zip(bars, R[k]):
                bar.set_height(h)
            for j, d in enumerate(dots):
                d.set_data([s[j, k]], [-0.02 * top])
                bands[j].remove()
                bands[j] = ax.fill_between([s[j, k] - P.r, s[j, k] + P.r], -0.04 * top, 0.0,
                                           color="C%d" % (j % 10), alpha=0.3)
            ax.set_title("%s    t = %.1f   J(t) = %.2f" % (run.get("name", ""), t[k], J[k]),
                         fontsize=9)
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=interval,
                                   blit=False, repeat=True)
    anim.draw_frame = update
    update(0)                      # titles in place before the layout is computed
    fig.tight_layout()
    return fig, anim

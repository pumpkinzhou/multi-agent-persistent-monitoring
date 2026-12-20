"""Animation of graph-scenario results (matplotlib is imported lazily)."""
import numpy as np


def animate_graph(P, result, dt=0.01, frame_every=20, interval=40):
    """3-D animation: bars show the uncertainty R_i of every target, dots the agents.

    Uses a time-stepped simulation of the allocation result (step dt, one frame
    every frame_every steps).  Returns (fig, anim); keep a reference to anim and
    call matplotlib.pyplot.show().
    """
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from .simulation import simulate

    t, xy, R, J = simulate(P, result, dt)
    frames = np.arange(0, t.size, frame_every)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    top = float(R.max()) * 1.05
    cmap = plt.get_cmap("hot_r")
    colors = ["C%d" % (j % 10) for j in range(xy.shape[0])]
    floor = max(P.length.max(), 1.0)
    state = {}

    def draw(k):
        for artist in state.get("artists", []):
            artist.remove()
        arts = []
        bars = ax.bar3d(P.X[:, 0] - 0.4, P.X[:, 1] - 0.4, np.zeros(P.num_targets), 0.8, 0.8, R[k],
                        color=cmap(np.clip(R[k] / top, 0, 1)), shade=True)
        arts.append(bars)
        for j in range(xy.shape[0]):
            (dot,) = ax.plot([xy[j, k, 0]], [xy[j, k, 1]], [0.0], "o", color=colors[j], ms=12)
            arts.append(dot)
        arts.append(ax.text2D(0.03, 0.93, "t = %.1f   J(t) = %.2f" % (t[k], J[k]),
                              transform=ax.transAxes))
        state["artists"] = arts
        return arts

    for l in range(P.num_lines):
        a, b = P.position(l, 0.0), P.position(l, P.length[l])
        ax.plot([a[0], b[0]], [a[1], b[1]], [0, 0], "k-", lw=2)
    ax.set_xlim(0, floor); ax.set_ylim(0, floor); ax.set_zlim(0, top)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("R")
    ax.view_init(elev=45, azim=-45)
    anim = animation.FuncAnimation(fig, lambda i: draw(frames[i]), frames=len(frames),
                                   interval=interval, blit=False, repeat=True)
    anim.draw_frame = draw
    return fig, anim

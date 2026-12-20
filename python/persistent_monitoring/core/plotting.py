"""Plots (matplotlib is imported lazily so the rest of the package does not need it)."""
import warnings

import numpy as np

from .trajectory import switch_times


def plot_agent_trajectory(theta, W, s0, T, L, color=None, ax=None):
    """Plot agent position vs. time for the (theta, W) trajectory.

    Thick segments: moving at unit speed; thin segments: dwelling at a switching
    point.  The breakpoints come from switch_times, so the plot shows exactly
    the trajectory the model integrates.  The trajectory is clipped at T and the
    axes are set to [0, T] x [0, L].
    """
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    theta = np.asarray(theta, dtype=float).ravel()
    t = np.concatenate(([0.0], switch_times(theta, W, s0)))   # 0, arrive_1, leave_1, ...
    pos = np.concatenate(([s0], np.repeat(theta, 2)))
    if t[-1] < T:
        warnings.warn("Trajectory ends at t = %g < T = %g (add switching points)." % (t[-1], T))

    k = np.flatnonzero(t >= T)                 # clip at T
    if k.size:
        k = k[0]
        f = (T - t[k - 1]) / (t[k] - t[k - 1])
        t = np.concatenate((t[:k], [T]))
        pos = np.concatenate((pos[:k], [pos[k - 1] + f * (pos[k] - pos[k - 1])]))

    def polyline(idx):                         # segments idx joined, NaN-separated
        idx = np.asarray(idx)
        gap = np.full(idx.size, np.nan)
        return (np.column_stack((t[idx], t[idx + 1], gap)).ravel(),
                np.column_stack((pos[idx], pos[idx + 1], gap)).ravel())

    n = t.size - 1                             # segment i joins breakpoints i and i+1
    kwargs = {} if color is None else {"color": color}
    line = ax.plot(*polyline(np.arange(0, n, 2)), linewidth=1.5, **kwargs)[0]     # moves
    ax.plot(*polyline(np.arange(1, n, 2)), linewidth=0.5, color=line.get_color())  # dwells
    ax.set_xlim(0, T)
    ax.set_ylim(0, L)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Agent positions")
    ax.set_title("Agent trajectories")


def plot_cost_history(cost_history, ax=None):
    """Cost J vs. gradient-descent iteration."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    ax.plot(np.arange(1, len(cost_history) + 1), cost_history, linewidth=2)
    ax.set_xlabel("Number of Iterations")
    ax.set_ylabel("Cost J")
    ax.set_title("Cost vs. Number of Iterations")


def save_animation(anim, path, fps=25):
    """Save a matplotlib animation as .gif (Pillow) or .mp4.

    For .mp4 an ffmpeg executable is needed: the system one if found, otherwise the
    one shipped with the optional `imageio-ffmpeg` package (pip install imageio-ffmpeg).
    """
    import shutil
    import matplotlib
    if path.lower().endswith(".gif"):
        anim.save(path, writer="pillow", fps=fps)
        return
    if shutil.which("ffmpeg") is None:
        try:
            import imageio_ffmpeg
            matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise RuntimeError("saving .mp4 needs ffmpeg: install it (e.g. brew install ffmpeg) "
                               "or run  pip install imageio-ffmpeg") from None
    anim.save(path, writer="ffmpeg", fps=fps)

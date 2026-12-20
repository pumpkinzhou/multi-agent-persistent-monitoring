"""Agent allocation to line segments: enumerate, optimise each, keep the best."""
from itertools import combinations

import numpy as np

from ..core.trajectory import init_trajectory
from .ipa import ipa_gradient_graph, optimize_graph


def compositions(num_agents, num_lines):
    """All allocations (n_1..n_L) with n_l >= 1 and sum n_l = num_agents.

    For identical agents and distinguishable lines there are C(N-1, L-1) of them.
    """
    if num_agents < num_lines:
        raise ValueError("need at least one agent per line")
    out = []
    for cuts in combinations(range(1, num_agents), num_lines - 1):
        edges = (0,) + cuts + (num_agents,)
        out.append(tuple(edges[k + 1] - edges[k] for k in range(num_lines)))
    return out


def default_trajectories(P, counts, max_switch=100, w0=0.5):
    """Initial sweeps for an allocation.

    On every line the first agent starts at s = 0 moving forward and sweeps the
    projections of the targets it can sense; the second agent starts at the far end
    of the line (s = length, u = -1) and sweeps in the opposite order; further agents
    alternate.  Returns theta, W, line_of, s0, u0, bounds ((N, 2) theta limits).
    """
    th, W, line_of, s0, u0, bounds = [], [], [], [], [], []
    for l, n in enumerate(counts):
        tp = np.unique(P.closest[l, P.targets_on_line(l)])
        if tp.size < 2:
            raise ValueError("line %d has fewer than two distinct reachable sweep positions" % (l + 1))
        for k in range(n):
            order = tp if k % 2 == 0 else tp[::-1]
            t, w = init_trajectory(tp.min(), tp.max(), w0, max_switch, "sweep", order)
            th.append(t)
            W.append(w)
            line_of.append(l)
            s0.append(0.0 if k % 2 == 0 else P.length[l])
            u0.append(1.0 if k % 2 == 0 else -1.0)
            bounds.append((tp.min(), tp.max()))
    return (np.array(th), np.array(W), np.array(line_of), np.array(s0), np.array(u0),
            np.array(bounds))


def allocate_agents(P, num_agents, iters=300, step_theta=0.01, step_W=0.02, clamp_iters=20,
                    max_switch=100, w0=0.5, allocations=None, verbose=False, **ipa_options):
    """Optimise every allocation of num_agents identical agents and rank them by cost.

    Returns a list of dicts (counts, J, J_init, theta, W, line_of, s0, u0, history),
    sorted by final cost J (best first).
    """
    if allocations is None:
        allocations = compositions(num_agents, P.num_lines)
    results = []
    for counts in allocations:
        th, W, line_of, s0, u0, bounds = default_trajectories(P, counts, max_switch, w0)
        th, W, hist = optimize_graph(th, W, P, line_of, s0, u0, iters=iters,
                                     step_theta=step_theta, step_W=step_W, bounds=bounds,
                                     clamp_iters=clamp_iters, **ipa_options)
        J = ipa_gradient_graph(th, W, P, line_of, s0, u0, **ipa_options)[2]
        results.append(dict(counts=counts, J=J, J_init=hist[0], theta=th, W=W, line_of=line_of,
                            s0=s0, u0=u0, history=hist))
        if verbose:
            print("allocation %s: J %.3f -> %.3f" % (counts, hist[0], J), flush=True)
    results.sort(key=lambda d: d["J"])
    return results

"""IPA-based optimization for multi-agent persistent monitoring.

The line1d, graph, graph_threshold_policy and plane2d packages cover 1D
trajectories, graph-limited mobility, threshold policies on graphs and
2D elliptical trajectories. The top-level API retains the 1D functions.
"""
from .line1d import (Problem, example_params, make_problem, init_trajectory,
                     switch_times, ipa_gradient, optimize_trajectories,
                     coverage_gain)

__all__ = [
    "Problem", "example_params", "make_problem",
    "init_trajectory", "switch_times",
    "ipa_gradient", "optimize_trajectories", "coverage_gain",
]

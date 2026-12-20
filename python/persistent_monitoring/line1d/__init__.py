"""1-D scenario: agents on one line segment (TAC 2018)."""
from .params import Problem, example_params, make_problem
from .ipa import ipa_gradient, optimize_trajectories, coverage_gain
from .simulation import simulate_line
from ..core.trajectory import init_trajectory, switch_times

__all__ = [
    "Problem", "example_params", "make_problem",
    "init_trajectory", "switch_times",
    "ipa_gradient", "optimize_trajectories", "coverage_gain", "simulate_line",
]

"""Event-driven IPA for multi-agent persistent monitoring in 1-D.

Zhou, Yu, Andersson, Cassandras, IEEE TAC 2018 ("Optimal event-driven
multi-agent persistent monitoring of a finite set of data sources") and
"The price of decentralization".
"""
from .params import Problem, example_params, make_problem
from .trajectory import init_trajectory, switch_times
from .ipa import ipa_gradient, optimize_trajectories, coverage_gain

__all__ = [
    "Problem", "example_params", "make_problem",
    "init_trajectory", "switch_times",
    "ipa_gradient", "optimize_trajectories", "coverage_gain",
]

"""Persistent monitoring in the plane with elliptical agent trajectories."""
from .ellipse import EllipseProblem, make_ellipse_problem, ellipse_example_problem, ellipse_example_parameters
from .simulation import run_euler, ellipse_points
from .optimization import optimize_ellipses
from .plotting import plot_ellipses, plot_uncertainty, animate_ellipses

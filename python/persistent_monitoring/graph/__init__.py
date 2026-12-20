"""Graph-limited scenario: agents on intersecting line segments (IFAC 2017)."""
from .problem import GraphProblem, make_graph_problem, paper_problem
from .ipa import ipa_gradient_graph, optimize_graph
from .simulation import simulate
from ..core.trajectory import agent_position
from .allocation import allocate_agents, compositions, default_trajectories

__all__ = ["GraphProblem", "make_graph_problem", "paper_problem",
           "ipa_gradient_graph", "optimize_graph", "allocate_agents", "compositions",
           "default_trajectories", "simulate", "agent_position"]

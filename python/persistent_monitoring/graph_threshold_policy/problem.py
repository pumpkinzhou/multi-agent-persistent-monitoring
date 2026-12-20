"""Nodes-and-edges problem for the threshold-based policy (ACC 2019)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class ThresholdProblem:
    """Persistent monitoring of M nodes (targets) of a graph by N agents.

    T        horizon
    A, B     (M,) uncertainty growth rate / rate at which one agent reduces it
    R0       (M,) initial uncertainty
    delta    (M, M) travel time over each edge (symmetric, > 0 off the diagonal)
    adj      (M, M) bool, True where there is an edge i -> j
    start    (N,) node where each agent starts (dwelling)
    priority priority[a][i] is the ordered list of neighbours of node i that
             agent a considers (the ordered set N_G^a(i) of equation (5))
    xy       (M, 2) node coordinates (only used to plot and animate)
    """
    T: float
    A: np.ndarray
    B: np.ndarray
    R0: np.ndarray
    delta: np.ndarray
    adj: np.ndarray
    start: np.ndarray
    priority: list
    xy: np.ndarray = None

    @property
    def num_nodes(self):
        return len(self.A)

    @property
    def num_agents(self):
        return len(self.start)


def proximity_priority(xy, adj):
    """Neighbours of every node ordered by distance, nearest first (ties by index), as in the paper."""
    xy = np.asarray(xy, dtype=float)
    return _ordered_neighbors(np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2), adj)


def _ordered_neighbors(d, adj):
    M = len(d)
    return [sorted([j for j in range(M) if adj[i, j]], key=lambda j: (d[i, j], j)) for i in range(M)]


def cyclic_priority(adj):
    """Neighbours of i in the order i+1, i+2, ... (wrapping): a fixed visiting sequence on a cycle."""
    M = adj.shape[0]
    return [[j for j in [(i + k) % M for k in range(1, M)] if adj[i, j]] for i in range(M)]


def make_threshold_problem(T, A, B, R0, xy=None, delta=None, adj=None, start=(0,), priority=None):
    """Build a ThresholdProblem.  Scalars A, B, R0 are broadcast; start is 0-based.

    Without delta the travel time is the Euclidean distance between the nodes
    (unit speed); without adj the graph is complete; without priority every
    agent orders neighbours by distance, nearest first. When xy is omitted,
    delta determines the node count and priority uses shortest travel time.
    """
    xy = None if xy is None else np.asarray(xy, dtype=float)
    if xy is None and delta is None:
        raise ValueError("Provide node coordinates (xy) or a travel-time matrix (delta)")
    if xy is not None and (xy.ndim != 2 or xy.shape[1] != 2):
        raise ValueError("xy must have shape (M, 2)")
    if delta is not None:
        delta = np.asarray(delta, dtype=float)
        if delta.ndim != 2 or delta.shape[0] != delta.shape[1]:
            raise ValueError("delta must be a square travel-time matrix")
        if xy is not None and len(xy) != len(delta):
            raise ValueError("xy and delta must describe the same number of nodes")
    M = len(xy) if xy is not None else len(delta)
    A, B, R0 = (np.broadcast_to(np.asarray(v, dtype=float), (M,)).copy() for v in (A, B, R0))
    if delta is None:
        delta = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    adj = (~np.eye(M, dtype=bool)) if adj is None else np.asarray(adj, dtype=bool)
    if adj.shape != (M, M):
        raise ValueError("adj must have shape (M, M)")
    start = np.asarray(start, dtype=int)
    if priority is None:
        order = proximity_priority(xy, adj) if xy is not None else _ordered_neighbors(delta, adj)
        priority = [[neighbors.copy() for neighbors in order] for _ in start]
    for a in range(len(start)):
        for i in range(M):
            for j in priority[a][i]:
                if not adj[i, j] or delta[i, j] <= 0:
                    raise ValueError("priority lists edges that are missing or have zero travel time")
    return ThresholdProblem(T, A, B, R0, delta, adj, start, priority, xy)


def one_agent_two_node_problem(T=200.0, rho=0.3, A=1.0, distance=2.0):
    """One agent, two homogeneous nodes with A/B = rho (paper, Section V and Fig. 5: rho = 0.3).

    The paper only requires rho < 1/2 for the gradient to converge (2A < B: the agent can keep
    up).  The distance and A are not given and do not matter for the gradient's equilibrium.
    """
    return make_threshold_problem(T, A, A / rho, 0.0, xy=[[0, 0], [distance, 0]], start=[0])


def one_agent_three_node_problem(T=200.0, A=1.0, B=5.0):
    """One agent, three nodes on the corners of a 3-4-5 triangle (Theorem 1 illustration).

    The priority is cyclic (1 -> 2 -> 3 -> 1), i.e. a fixed visiting sequence as in Assumption 2.

    The paper does not give the values of its small examples; these are chosen here.
    """
    adj = ~np.eye(3, dtype=bool)
    return make_threshold_problem(T, A, B, 0.0, xy=[[0, 0], [3, 0], [0, 4]], start=[0],
                             priority=[cyclic_priority(adj)])


def one_agent_square_problem(T=100.0, A=1.0, B=20.0):
    """One agent, four nodes on the corners of a square of side 4, joined along the sides (paper, Fig. 2).

    The agent starts at node 1 and R0 = (3, 1, 2, 4); the paper reports J_IPA = 36.20 after 300
    iterations and J_DP = 31.15 for this example.
    """
    xy = [[0, 0], [4, 0], [4, 4], [0, 4]]
    adj = np.zeros((4, 4), dtype=bool)
    for i in range(4):
        adj[i, (i + 1) % 4] = adj[(i + 1) % 4, i] = True
    return make_threshold_problem(T, A, B, [3, 1, 2, 4], xy=xy, adj=adj, start=[0])


def two_agent_five_node_problem(T=150.0, A=1.0, B=10.0):
    """Two agents, five nodes, complete graph (paper, counterexample to Theorem 1).

    Agents start at nodes 1 and 3 (0 and 2 here; nodes are 0-based), R0 = 0.5.  T is not given in the paper.
    """
    xy = [[0, 0], [0, 3], [10, 0], [5, 7], [2, 3]]
    return make_threshold_problem(T, A, B, 0.5, xy=xy, start=[0, 2])


def two_agent_five_node_initial_thresholds():
    """The initial threshold matrices (Theta^1)^0 and (Theta^2)^0 of the counterexample, shape (2, 5, 5)."""
    return np.array([
        [[16.34, 5.31, 5.18, 1.74, 0.72],
         [2.87, 1.02, 18.56, 22.13, 24.55],
         [23.76, 9.93, 9.80, 23.82, 8.49],
         [12.05, 5.83, 4.56, 23.28, 17.67],
         [21.81, 21.04, 18.59, 10.39, 9.05]],
        [[0.88, 22.13, 3.33, 10.81, 22.28],
         [21.38, 22.60, 17.45, 0.45, 22.96],
         [16.43, 0.26, 9.96, 17.29, 1.83],
         [19.14, 1.86, 22.08, 11.74, 1.14],
         [13.85, 6.12, 4.53, 3.21, 10.96]]])

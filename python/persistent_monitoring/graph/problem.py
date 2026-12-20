"""Graph-limited problem: line segments in the plane, targets anywhere in 2-D."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class GraphProblem:
    """Persistent monitoring on intersecting line segments (IFAC 2017).

    T, r, B     horizon, sensing range, maximum sensing reduction rate
    A, R0       (n,) uncertainty growth rate / initial uncertainty of each target
    X           (n, 2) target positions in the plane
    origin      (L, 2) start point of each line segment
    direction   (L, 2) unit vector along each segment
    length      (L,) segment lengths; agents move on s in [0, length]
    x, d        (L, n) projection of target i on line l (position along the
                line) and its perpendicular distance, derived from the above
    closest, segment_distance  nearest arc length and distance to the finite segment
    """
    T: float
    r: float
    B: float
    A: np.ndarray
    R0: np.ndarray
    X: np.ndarray
    origin: np.ndarray
    direction: np.ndarray
    length: np.ndarray
    x: np.ndarray = field(init=False)
    d: np.ndarray = field(init=False)
    closest: np.ndarray = field(init=False)
    segment_distance: np.ndarray = field(init=False)

    def __post_init__(self):
        rel = self.X[None, :, :] - self.origin[:, None, :]            # (L, n, 2)
        e = self.direction[:, None, :]
        self.x = (rel * e).sum(axis=2)
        self.d = np.abs(rel[..., 0] * e[..., 1] - rel[..., 1] * e[..., 0])

        # Keep x and d unchanged for evaluating sensing along the line.
        self.closest = np.clip(self.x, 0.0, self.length[:, None])
        self.segment_distance = np.hypot(self.d, self.x - self.closest)

    @property
    def num_lines(self):
        return self.origin.shape[0]

    @property
    def num_targets(self):
        return self.X.shape[0]

    def targets_on_line(self, l):
        """Indices of the targets that an agent on line l can sense from the finite segment."""
        return np.flatnonzero(self.segment_distance[l] < self.r)

    def position(self, l, s):
        """Planar position of the point at arc length s on line l."""
        return self.origin[l] + np.multiply.outer(np.asarray(s, dtype=float), self.direction[l])


def make_graph_problem(lines, X, T, A=1.0, R0=1.0, r=2.0, B=5.0):
    """Problem from segment end points [(p0, p1), ...] and target positions X (n, 2)."""
    lines = np.asarray(lines, dtype=float).reshape(-1, 2, 2)
    X = np.asarray(X, dtype=float).reshape(-1, 2)
    vec = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(vec, axis=1)
    if np.any(length == 0):
        raise ValueError("line segments must have positive length")
    n = X.shape[0]
    return GraphProblem(T=float(T), r=float(r), B=float(B),
                        A=np.broadcast_to(np.asarray(A, dtype=float), (n,)).copy(),
                        R0=np.broadcast_to(np.asarray(R0, dtype=float), (n,)).copy(),
                        X=X, origin=lines[:, 0].copy(), direction=vec / length[:, None],
                        length=length)


def paper_problem(T=100.0):
    """The IFAC 2017 example: 4 lines forming a grid, 8 targets (Fig. 3).

    Line geometry taken from the authors' script (main_grid_4A_FreeTar.m): lines
    1..4 run (0,5)->(20,5), (15,0)->(15,20), (20,15)->(0,15), (5,20)->(5,0), so
    the target sets are T1={1,2,3}, T2={3,4,5}, T3={5,6,7}, T4={7,8,1}.
    """
    lines = [[(0, 5), (20, 5)], [(15, 0), (15, 20)], [(20, 15), (0, 15)], [(5, 20), (5, 0)]]
    X = [(6, 6), (10, 5), (15, 5), (15, 10), (16, 14), (10, 15), (5, 15), (5, 10)]
    return make_graph_problem(lines, X, T=T, A=1.0, R0=1.0, r=2.0, B=5.0)

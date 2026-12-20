"""Tests of the graph-limited scenario (lines in the plane, IFAC 2017).

The golden values are shared with the MATLAB tests (matlab/tests/graphTests.m);
change them only together.
"""
import numpy as np
import pytest

from persistent_monitoring import init_trajectory, ipa_gradient, make_problem
from persistent_monitoring.line1d.ipa import ShortTrajectoryError
from persistent_monitoring.graph import (compositions, default_trajectories, ipa_gradient_graph,
                                         make_graph_problem, optimize_graph, paper_problem)
from persistent_monitoring.graph.model import trajectory_pieces


def test_sweep_uses_finite_segment_and_distinct_stops():
    P = make_graph_problem([[(0, 0), (10, 0)]], [(-1, 0), (2, 0), (11, 0), (11, 1), (20, 0)], T=10)
    assert list(P.targets_on_line(0)) == [0, 1, 2, 3]
    theta, *_, bounds = default_trajectories(P, [1], max_switch=4)
    np.testing.assert_array_equal(theta, [[0, 2, 10, 2]])
    np.testing.assert_array_equal(bounds, [[0, 10]])
    assert P.x[0, 2] == 11  # sensing still uses the true target position


def test_segment_limits_survive_large_steps_after_clamp_expires():
    P = make_graph_problem([[(0, 0), (10, 0)]], [(11, 0)], T=11, R0=10, r=3)
    theta, _, _ = optimize_graph([[9]], [[4]], P, [0], [0], [1], iters=1, step_theta=100,
                                 bounds=np.array([[1, 9]]), clamp_iters=1)
    assert theta[0, 0] == 10
    with pytest.raises(ValueError, match="segments"):
        ipa_gradient_graph([[11]], [[4]], P, [0], [0], [1])


def golden_case(K=40):
    """Deterministic jittered sweeps on the paper problem (no random numbers)."""
    P = paper_problem(100.0)
    k = np.arange(1, K + 1)
    th, W = [], []
    for l in range(4):
        tp = np.sort(P.x[l][P.d[l] < P.r])
        t, w = init_trajectory(tp.min(), tp.max(), 0.5, K, "sweep", tp)
        th.append(t + 0.3 * np.sin(k + l))
        W.append(w + 0.1 * np.cos(k + 2 * l))
    return P, np.array(th), np.array(W), np.arange(4), np.zeros(4), np.ones(4)


def fd(P, th, W, line_of, s0, u0, which, j, k, h=1e-5, **kw):
    a, b = th.copy(), th.copy()
    c, d = W.copy(), W.copy()
    if which == "theta":
        a[j, k] += h; b[j, k] -= h
    else:
        c[j, k] += h; d[j, k] -= h
    jp = ipa_gradient_graph(a, c, P, line_of, s0, u0, **kw)[2]
    jm = ipa_gradient_graph(b, d, P, line_of, s0, u0, **kw)[2]
    return (jp - jm) / (2 * h)


def test_problem_geometry():
    P = paper_problem()
    assert [list(P.targets_on_line(l) + 1) for l in range(4)] == [[1, 2, 3], [3, 4, 5], [5, 6, 7], [1, 7, 8]]
    assert np.allclose(P.x[0, :3], [6, 10, 15]) and np.allclose(P.d[0, :3], [1, 0, 0])
    assert np.allclose(P.x[1, 2:5], [5, 10, 14]) and np.allclose(P.x[2, 4:7], [4, 10, 15])
    assert np.allclose(P.x[3, [6, 7, 0]], [5, 10, 14])
    assert np.allclose(P.position(2, 4.0), [16, 15])


def test_reduces_to_1d():
    """One line, targets on it: same J and gradients as the 1-D code (two agents)."""
    L, T = 45, 150
    tar = np.arange(5, 41, 5)
    P1 = make_problem(L, T, tar, A=0.8, R0=1.0, r=3.0, B=5.0)
    Pg = make_graph_problem([[(0, 0), (L, 0)]], [(x, 0) for x in tar], T=T, A=0.8, R0=1.0, r=3.0, B=5.0)
    a, wa = init_trajectory(5, 40, 0.5, 40, "sweep", tar)
    b, wb = init_trajectory(5, 40, 0.5, 40, "oscillate", tar)
    th, W = np.vstack([a, b + 0.7]), np.vstack([wa, wb * 0.8])
    s0, u0 = np.array([0.0, 45.0]), np.array([1.0, -1.0])
    g1 = ipa_gradient(th, W, P1, s0, u0)
    g2 = ipa_gradient_graph(th, W, Pg, [0, 0], s0, u0)
    assert g2[2] == pytest.approx(g1[2], abs=1e-9)
    assert np.abs(g2[0] - g1[0]).max() < 1e-9 and np.abs(g2[1] - g1[1]).max() < 1e-9


def test_finite_differences_shared_targets():
    """Off-target, jittered trajectories with d > 0 and targets shared by two lines."""
    P, th, W, lo, s0, u0 = golden_case()
    gt, gw, _ = ipa_gradient_graph(th, W, P, lo, s0, u0, max_dt=0.1)
    for j, k in [(0, 0), (0, 3), (1, 2), (2, 1), (3, 0), (3, 2), (2, 4)]:
        assert gt[j, k] == pytest.approx(fd(P, th, W, lo, s0, u0, "theta", j, k, max_dt=0.1), abs=2e-5)
        assert gw[j, k] == pytest.approx(fd(P, th, W, lo, s0, u0, "W", j, k, max_dt=0.1), abs=2e-5)


def test_finite_differences_crossing_lines():
    """Perpendicular lines; target 1 is at d = 1 from line 1 and on line 2 (d = 0)."""
    P = make_graph_problem([[(0, 0), (30, 0)], [(10, -15), (10, 15)]],
                           [(5, 1), (10, 1), (15, 1), (10, 8), (10, -6)], T=80.0, A=1.0, R0=1.0, r=2.5, B=5.0)
    k = np.arange(1, 31)
    t1, w1 = init_trajectory(5, 15, 0.4, 30, "sweep", [5, 10, 15])
    t2, w2 = init_trajectory(9, 22, 0.4, 30, "sweep", [9, 16, 22])        # arc length along line 2
    th = np.vstack([t1 + 0.2 * np.sin(k), t2 + 0.25 * np.cos(k)])
    W = np.vstack([w1 + 0.1 * np.cos(k), w2])
    lo, s0, u0 = np.array([0, 1]), np.array([0.0, 0.0]), np.array([1.0, 1.0])
    gt, gw, _ = ipa_gradient_graph(th, W, P, lo, s0, u0, max_dt=0.1)
    for j, kk in [(0, 0), (0, 2), (0, 5), (1, 1), (1, 4)]:
        assert gt[j, kk] == pytest.approx(fd(P, th, W, lo, s0, u0, "theta", j, kk, max_dt=0.1), abs=2e-5)
        assert gw[j, kk] == pytest.approx(fd(P, th, W, lo, s0, u0, "W", j, kk, max_dt=0.1), abs=2e-5)


def test_step_halving():
    P, th, W, lo, s0, u0 = golden_case()
    a = ipa_gradient_graph(th, W, P, lo, s0, u0, max_dt=0.25)
    b = ipa_gradient_graph(th, W, P, lo, s0, u0, max_dt=0.05)
    assert a[2] == pytest.approx(b[2], abs=1e-5)
    assert np.abs(a[0] - b[0]).max() < 1e-4 and np.abs(a[1] - b[1]).max() < 1e-4


def test_golden_values():
    P, th, W, lo, s0, u0 = golden_case()
    gt, gw, J = ipa_gradient_graph(th, W, P, lo, s0, u0)
    assert J == pytest.approx(GOLDEN["J"], rel=1e-9)
    assert np.linalg.norm(gt) == pytest.approx(GOLDEN["norm_theta"], rel=1e-8)
    assert np.linalg.norm(gw) == pytest.approx(GOLDEN["norm_W"], rel=1e-8)


def test_target_out_of_reach_is_ignored():
    """A target farther than r from every line only grows: R0*T + A*T^2/2."""
    P = make_graph_problem([[(0, 0), (20, 0)]], [(5, 0), (12, 0), (8, 9)], T=50.0, A=1.0, R0=1.0, r=2.0, B=5.0)
    th, W = init_trajectory(5, 12, 0.5, 30, "sweep", [5, 12])
    gt, gw, J = ipa_gradient_graph(th, W, P, [0], [0.0], [1.0])
    P2 = make_graph_problem([[(0, 0), (20, 0)]], [(5, 0), (12, 0)], T=50.0, A=1.0, R0=1.0, r=2.0, B=5.0)
    gt2, gw2, J2 = ipa_gradient_graph(th, W, P2, [0], [0.0], [1.0])
    assert J - J2 == pytest.approx((1.0 * 50 + 50 ** 2 / 2) / 50, abs=1e-9)
    assert np.allclose(gt, gt2) and np.allclose(gw, gw2)


def test_short_trajectory_raises():
    P = paper_problem()
    th, W = init_trajectory(6, 15, 0.5, 2, "sweep", [6, 10, 15])
    with pytest.raises(ShortTrajectoryError):
        ipa_gradient_graph(th, W, P, [0], [0.0], [1.0])


def test_trajectory_pieces_cover_horizon():
    pc = trajectory_pieces([5.0, 10.0, 5.0, 10.0], [1.0, 1.0, 1.0, 1.0], 0.0, 1.0, 20.0)
    assert pc.edges[0] == 0 and pc.edges[-1] == 20.0 and np.all(np.diff(pc.edges) > 0)
    assert list(pc.u[:3]) == [1.0, 0.0, 1.0]          # move, dwell, move
    assert pc.dtheta[0].tolist() == [0.0] * 4          # nothing depends on theta before arrival
    assert pc.dtheta[1][0] == 1.0                      # dwelling at theta_1


def test_compositions_count():
    assert len(compositions(4, 4)) == 1
    assert len(compositions(6, 4)) == 10               # C(5, 3)
    assert all(sum(c) == 6 and min(c) >= 1 for c in compositions(6, 4))


def test_default_trajectories_second_agent_starts_at_far_end():
    P = paper_problem()
    th, W, lo, s0, u0, bd = default_trajectories(P, (2, 1, 1, 1), max_switch=20)
    assert list(lo) == [0, 0, 1, 2, 3] and s0[1] == 20.0 and u0[1] == -1.0
    assert th[0, 0] == 6.0 and th[1, 0] == 15.0


GOLDEN = dict(J=63.97793192351583, norm_theta=11.755426963229464, norm_W=7.066129208351153)


def test_simulation_matches_exact_cost_and_geometry():
    """Euler simulation (animation data) agrees with the exact cost to ~0.1% and follows the lines."""
    from persistent_monitoring.graph import simulate
    P = paper_problem(100.0)
    th, W, lo, s0, u0, _ = default_trajectories(P, (1, 1, 1, 1), max_switch=40)
    res = dict(theta=th, W=W, line_of=lo, s0=s0, u0=u0)
    t, xy, R, J = simulate(P, res, dt=0.01)
    exact = ipa_gradient_graph(th, W, P, lo, s0, u0)[2]
    assert J[-1] == pytest.approx(exact, rel=2e-3)
    assert np.allclose(xy[0, 0], [0, 5]) and np.allclose(xy[1, 0], [15, 0])     # start points of lines 1, 2
    assert np.all(xy[0, :, 1] == 5.0)                                            # agent 1 stays on y = 5
    assert R.shape == (t.size, 8) and np.all(R >= 0)

"""Tests of the threshold-policy scenario (ACC 2019): value, IPA gradient, paper statements."""
import numpy as np
import pytest

from persistent_monitoring.graph_threshold_policy import (
    one_agent_two_node_problem, two_agent_five_node_initial_thresholds, two_agent_five_node_problem, make_threshold_problem, optimize_thresholds, run, one_agent_square_problem,
    one_agent_three_node_problem)


@pytest.mark.parametrize("horizon", [1.0, 2.0])
def test_trip_in_progress_or_arriving_at_horizon(horizon):
    from persistent_monitoring.graph_threshold_policy.plotting import agent_positions

    P = make_threshold_problem(horizon, 1, 3, [0, 1], xy=[(0, 0), (2, 0)])
    trace = run(P, np.zeros((1, 2, 2)), gradient=False, trace=True)
    assert trace["trips"] == [(0, 0, 1, 0, 2)]
    pos = agent_positions(P, trace, [0, horizon / 2, horizon])
    np.testing.assert_allclose(pos[0], [[0, 0], [horizon / 2, 0], [horizon, 0]])


def det_theta(Na, M):
    """Deterministic thresholds (same formula in the MATLAB tests)."""
    a, i, j = np.meshgrid(range(Na), range(M), range(M), indexing="ij")
    return 1.03 + 0.47 * ((7 * a + 3 * i + 5 * j) % 11)


def finite_difference(P, theta, eps=1e-6):
    g = np.zeros_like(theta)
    for idx in np.ndindex(theta.shape):
        e = np.zeros_like(theta)
        e[idx] = eps
        g[idx] = (run(P, theta + e, gradient=False)["J"] - run(P, theta - e, gradient=False)["J"]) / (2 * eps)
    return g


def time_stepped_cost(P, theta, dt=0.002):
    """Independent, naive simulation of the policy (equations (1) and (6)), Euler steps."""
    M, Na = P.num_nodes, P.num_agents
    R, node = P.R0.copy(), [int(s) for s in P.start]
    dest, left = [-1] * Na, [0.0] * Na
    J = 0.0
    for k in range(int(round(P.T / dt))):
        N = np.zeros(M)
        for a in range(Na):
            if node[a] >= 0:
                N[node[a]] += 1
        R = np.maximum(R + (P.A - P.B * N) * dt, 0.0)
        J += R.sum() * dt
        for a in range(Na):
            if node[a] < 0:
                left[a] -= dt
                if left[a] <= 0:
                    node[a] = dest[a]
            else:
                i = node[a]
                if R[i] <= theta[a, i, i]:
                    nxt = next((j for j in P.priority[a][i] if R[j] >= theta[a, i, j]), None)
                    if nxt is not None:
                        node[a], dest[a], left[a] = -1, nxt, P.delta[i, nxt]
    return J / P.T


@pytest.mark.parametrize("make", [one_agent_three_node_problem, one_agent_square_problem, two_agent_five_node_problem])
def test_ipa_matches_finite_differences(make):
    P = make()
    theta = det_theta(P.num_agents, P.num_nodes)
    r = run(P, theta)
    assert np.max(np.abs(r["grad"] - finite_difference(P, theta))) < 1e-6


@pytest.mark.parametrize("make", [one_agent_square_problem, two_agent_five_node_problem])
def test_cost_matches_time_stepped_simulation(make):
    P = make()
    theta = det_theta(P.num_agents, P.num_nodes)
    assert run(P, theta, gradient=False)["J"] == pytest.approx(time_stepped_cost(P, theta), rel=2e-3)


def test_gradient_flag_does_not_change_cost():
    P = two_agent_five_node_problem()
    theta = det_theta(2, 5)
    assert run(P, theta)["J"] == run(P, theta, gradient=False)["J"]


def test_trace_is_consistent():
    P = one_agent_square_problem()
    r = run(P, det_theta(1, 4), trace=True)
    assert r["t"][0] == 0 and r["t"][-1] == P.T and np.all(np.diff(r["t"]) >= 0)
    assert all(t1 - t0 == pytest.approx(P.delta[i, j]) for (_, i, j, t0, t1) in r["trips"])
    # trapezoid rule on the event times is exact because R is piecewise linear
    J = np.sum(np.diff(r["t"]) * (r["R"][1:].sum(1) + r["R"][:-1].sum(1)) / 2) / P.T
    assert J == pytest.approx(r["J"], rel=1e-12)


def test_one_agent_gradient_tends_to_one():
    """Remark 5: for one agent and thresholds on the diagonal only, dJ/dtheta_i -> 1 as T grows."""
    P = one_agent_three_node_problem(T=5000.0)
    theta = np.diag([3.0, 2.0, 1.0])[None]
    assert np.diag(run(P, theta)["grad"][0]) == pytest.approx([1.0, 1.0, 1.0], abs=1e-2)


def test_paper_two_node_example():
    """Fig. 5 (rho = 0.3): dJ/dTheta_d -> [1, 1]; Theorem 1: the optimal diagonal is 0."""
    P = one_agent_two_node_problem(T=5000.0)
    theta = np.diag([3.0, 2.0])[None]
    assert np.diag(run(P, theta)["grad"][0]) == pytest.approx([1.0, 1.0], abs=1e-2)
    theta, _ = optimize_thresholds(one_agent_two_node_problem(T=200.0), theta, iters=100)
    assert np.diag(theta[0]) == pytest.approx([0.0, 0.0])


def test_one_agent_optimal_diagonal_is_zero():
    """Theorem 1: the agent should bring a node to zero uncertainty before leaving."""
    P = one_agent_three_node_problem()
    theta, hist = optimize_thresholds(P, np.diag([3.0, 2.0, 1.0])[None], iters=100)
    assert np.diag(theta[0]) == pytest.approx([0.0, 0.0, 0.0])
    assert hist[-1] < hist[0]


def test_two_agents_do_not_zero_the_diagonal():
    """The paper's counterexample: with several agents the optimal diagonal is not all zero."""
    P = two_agent_five_node_problem()
    theta, hist = optimize_thresholds(P, two_agent_five_node_initial_thresholds(), iters=300, step=2.0)
    assert max(np.diag(theta[0]).max(), np.diag(theta[1]).max()) > 1.0
    assert hist.min() < hist[0]


def test_paper_visiting_sequence_of_agent_1():
    """Section V: with the listed initial thresholds agent 1 visits 1-5-4-2-1-5-..., and after the
    300 iterations of the paper (final thresholds listed there) 1-5-4-2-1-2-..."""
    P = two_agent_five_node_problem()
    final = np.array([
        [[0, 2.38, 5.18, 1.74, 0], [5.70, 0, 18.56, 23.76, 23.94], [23.76, 9.93, 7.25, 23.82, 8.51],
         [12.05, 5.83, 4.56, 8.06, 17.67], [21.70, 21.04, 20.09, 16.07, 0.23]],
        [[0.88, 22.13, 3.33, 10.81, 22.24], [21.37, 19.27, 17.45, 0.17, 25.24], [16.44, 1.15, 0.02, 15.23, 2.21],
         [19.14, 1.86, 22.08, 0.01, 0.87], [13.85, 6.12, 2.27, 2.21, 0.0]]])
    for theta, expected in [(two_agent_five_node_initial_thresholds(), [1, 5, 4, 2, 1, 5]), (final, [1, 5, 4, 2, 1, 2])]:
        trips = run(P, theta, gradient=False, trace=True)["trips"]
        seq = [int(P.start[0]) + 1] + [j + 1 for (a, i, j, t0, t1) in trips if a == 0]
        assert seq[:6] == expected


def test_golden_values():
    """Recorded from this implementation; the MATLAB tests use the same numbers."""
    P = two_agent_five_node_problem()
    r = run(P, det_theta(2, 5))
    assert r["J"] == pytest.approx(GOLDEN["J"], rel=1e-12)
    assert np.linalg.norm(r["grad"]) == pytest.approx(GOLDEN["norm_grad"], rel=1e-10)


def test_bad_priority_is_rejected():
    adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    with pytest.raises(ValueError):
        make_threshold_problem(10, 1, 5, 0, xy=[[0, 0], [1, 0], [2, 0]], adj=adj, priority=[[[1, 2], [0, 2], [1]]])


GOLDEN = dict(J=223.69288949548164, norm_grad=2.7268140324606605)


def test_demo_reports_cost_after_last_update(monkeypatch, capsys):
    from pathlib import Path
    import runpy
    import sys

    demo = Path(__file__).resolve().parents[1] / "examples/graph_threshold_policy/run_threshold_policy_demo.py"
    monkeypatch.setattr(sys, "argv", [str(demo)] + ["five", "1", "--no-plot"])
    state = runpy.run_path(str(demo))
    initial = run(state["P"], state["theta0"], gradient=False)["J"]
    final = run(state["P"], state["theta"], gradient=False)["J"]
    assert final < initial
    assert f"J: {initial:.3f} -> {final:.3f}   (best {final:.3f})" in capsys.readouterr().out


def test_travel_times_without_coordinates():
    delta = [[0, 3, 1], [3, 0, 2], [1, 2, 0]]
    P = make_threshold_problem(5, 1, 3, 0, delta=delta)
    assert P.num_nodes == 3 and P.priority[0][0] == [2, 1]
    result = run(P, np.zeros((1, 3, 3)), trace=True)
    assert result["trips"][0] == (0, 0, 2, 0, 1)
    assert np.isfinite(result["J"])
    with pytest.raises(ValueError, match="square"):
        make_threshold_problem(5, 1, 3, 0, delta=[[0, 1]])
    with pytest.raises(ValueError, match="coordinates"):
        make_threshold_problem(5, 1, 3, 0)

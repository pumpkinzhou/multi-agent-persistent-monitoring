"""Unit tests locking down the model and IPA results.

Three kinds of checks: analytic (closed-form answers), golden (values recorded
from the current implementation, shared with the MATLAB tests - change them only
on purpose) and invariant (finite differences, centralised == decentralised).
"""
import numpy as np
import pytest

from persistent_monitoring import (init_trajectory, ipa_gradient, make_problem,
                                   optimize_trajectories, switch_times)
from persistent_monitoring.line1d.ipa import ShortTrajectoryError
from persistent_monitoring.line1d.model import (depletion_time, first_positive_root,
                                         next_event_time, sensing_profile,
                                         sensing_segment, uncertainty_rate,
                                         update_uncertainty)


# ---- model building blocks (analytic) --------------------------------------
@pytest.mark.parametrize("s, u, expected", [
    (7, 1, 1), (9, 1, 2), (11, 1, 3), (13, 1, 4),
    (10, 1, 3),      # on the kink x: u >= 0 enters piece 3
    (10, -1, 2),     # u < 0 enters piece 2
])
def test_sensing_segment(s, u, expected):
    assert sensing_segment(10, 2, s, u) == expected


def test_sensing_segment_vectorised():
    assert list(sensing_segment(10, 2, [7, 9, 11, 13], [1, 1, 1, 1])) == [1, 2, 3, 4]


def test_sensing_profile():
    assert sensing_profile(10, 2, 9, 1, 2) == pytest.approx((0.5, 0.5))     # 1 away, approaching
    assert sensing_profile(10, 2, 11, 1, 3) == pytest.approx((0.5, -0.5))   # 1 away, receding
    assert sensing_profile(10, 2, 0, 1, 1) == (0.0, 0.0)                    # out of range


def test_uncertainty_rate():
    assert list(uncertainty_rate(1, 5, 2, 10, [], [], [])) == [1]           # no agent
    rate = uncertainty_rate(1, 5, 2, 10, [10], [0], [3])                    # parked: p = 1
    assert np.polyval(rate, 0) == pytest.approx(-4) and np.polyval(rate, 7) == pytest.approx(-4)
    rate = uncertainty_rate(1, 5, 2, 10, [9, 11], [0, 0], [2, 3])           # p = 0.5 each: P = 0.75
    assert np.polyval(rate, 0) == pytest.approx(1 - 5 * 0.75)


def test_first_positive_root():
    assert first_positive_root([1, -3, 2]) == pytest.approx(1)
    assert first_positive_root([-2, 1]) == pytest.approx(0.5)
    assert first_positive_root([1, 0, 1]) == np.inf                         # complex roots
    assert first_positive_root([3]) == np.inf
    assert first_positive_root([1, 3, 2]) == np.inf                         # negative roots only
    assert first_positive_root(np.poly([2, 3, 4])) == pytest.approx(2)      # cubic


def test_update_uncertainty():
    R, aR = update_uncertainty(0.8, 5, 2, 10, 1, [0], [1], [1], [0], 2)     # nobody in range
    assert R == pytest.approx(2.6) and aR == pytest.approx(1 * 2 + 0.8 * 2)
    R, aR = update_uncertainty(1, 5, 2, 10, 1, [10], [0], [3], [1], 0.1)    # parked: depleting
    assert R == pytest.approx(1 - 4 * 0.1) and aR == pytest.approx(0.1 - 4 * 0.1 ** 2 / 2)
    R, aR = update_uncertainty(1, 5, 2, 10, 0, [10], [0], [3], [1], 3)      # R = 0 stays 0
    assert R == 0 and aR == 0


def test_depletion_and_event_times():
    assert depletion_time(1, 5, 2, 10, 1, [10], [0], [3], [1]) == pytest.approx(0.25)
    assert depletion_time(1, 5, 2, 10, 1, [0], [1], [1], [0]) == np.inf     # nobody sensing
    assert next_event_time(1, 5, 2, 10, 1, [7], [1], [1], [0]) == pytest.approx(1)      # crosses x-r
    assert next_event_time(1, 5, 2, 10, 1, [10], [0], [3], [1]) == pytest.approx(0.25)  # depletion
    assert next_event_time(1, 5, 2, 10, 0, [10], [0], [3], [1]) == np.inf   # R = 0, A <= B*P


# ---- trajectory helpers ----------------------------------------------------
def test_switch_times():
    assert list(switch_times([5, 2], [1, 1], 0)) == [5, 6, 9, 10]
    assert list(switch_times(np.array([[4.0]]).T, np.array([[2.0]]).T, 1)) == [3, 5]   # column input


def test_init_trajectory():
    theta, W = init_trajectory(5, 15, 0.5, 6, "sweep", [5, 10, 15])
    assert list(theta) == [5, 10, 15, 10, 5, 10] and np.all(W == 0.5)
    assert list(init_trajectory(5, 15, 1, 5, "sweep", [5, 15])[0]) == [5, 15, 5, 15, 5]
    assert list(init_trajectory(2, 8, 0.5, 5, "oscillate", [])[0]) == [8, 2, 8, 2, 8]
    with pytest.raises(ValueError, match="at least 2 targets"):
        init_trajectory(5, 6, 1, 5, "sweep", [5, 10, 15])
    with pytest.raises(ValueError, match="pattern"):
        init_trajectory(5, 15, 1, 5, "bogus", [5, 10, 15])
    with pytest.raises(ValueError, match="maxSwitch"):
        init_trajectory(5, 15, 1, 0, "sweep", [5, 10, 15])


# ---- ipa_gradient: analytic cases -----------------------------------------
def problem(L, T, tar):
    return make_problem(L=L, T=T, tar=tar, A=1.0, R0=1.0, r=2.0, B=5.0)   # unit-rate targets


def test_far_agent():
    gT, gW, J = ipa_gradient([[0]], [[1e9]], problem(20, 60, [10]), [0], [1])
    assert J == pytest.approx(1 + 60 / 2) and gT[0, 0] == 0 and gW[0, 0] == 0


def test_parked_agent():
    gT, gW, J = ipa_gradient([[10]], [[1e9]], problem(20, 60, [10]), [10], [1])
    assert J == pytest.approx(0.125 / 60, abs=1e-14) and gT[0, 0] == 0 and gW[0, 0] == 0


def test_short_trajectory_error():
    with pytest.raises(ShortTrajectoryError):
        ipa_gradient([[10]], [[1]], problem(20, 60, [10]), [10], [1])


# ---- ipa_gradient: golden values (identical to the MATLAB tests) ------------
@pytest.fixture(scope="module")
def two_agent_case():
    P = problem(20, 60, [5, 7, 9, 13, 15])
    t1, w1 = init_trajectory(5, 10, 0.5, 40, "sweep", P.targets)
    t2, w2 = init_trajectory(10, 15, 0.5, 40, "sweep", P.targets)
    return P, np.vstack((t1, t2)), np.vstack((w1, w2))


def test_golden_one_agent():
    P = problem(20, 60, [5, 7, 9, 13, 15])
    theta, W = init_trajectory(5, 15, 0.5, 40, "sweep", P.targets)
    gT, gW, J = ipa_gradient(theta, W, P, [0], [1])
    assert J == pytest.approx(52.3606262469, abs=1e-8)
    assert np.linalg.norm(gT) == pytest.approx(5.65925291044, abs=1e-8)
    assert np.linalg.norm(gW) == pytest.approx(4.02044793541, abs=1e-8)
    np.testing.assert_allclose(gT[0, :4], [-0.0663293671048, -0.582291666667, 0, -0.942708333333], atol=1e-9)
    np.testing.assert_allclose(gW[0, :4], [0.805119328415, 1.52230186, -0.317017951786, 1.13520287456], atol=1e-9)


def test_golden_two_agents(two_agent_case):
    # MATLAB norm(matrix) is the spectral (2-)norm, hence ord=2 below
    P, theta, W = two_agent_case
    gT, gW, J = ipa_gradient(theta, W, P, [0, 0], [1, 1])
    assert J == pytest.approx(11.3506378455, abs=1e-8)
    assert np.linalg.norm(gT, 2) == pytest.approx(0.70703757552, abs=1e-8)
    assert np.linalg.norm(gW, 2) == pytest.approx(0.628423282299, abs=1e-8)
    np.testing.assert_allclose(gT[:, :3], [[-0.0427042643229, -0.0327690972222, 0.157810485835],
                                           [-0.174379252143, -0.203527213718, -0.40755272224]], atol=1e-9)
    np.testing.assert_allclose(gW[:, :3], [[-0.0295990668403, 0.0724714406271, 0.0789052429175],
                                           [0.168670068381, -0.101763606859, 0.168670068381]], atol=1e-9)


# ---- invariants -----------------------------------------------------------
def test_decentralized_equals_centralized(two_agent_case):
    P, theta, W = two_agent_case
    cT, cW, cJ = ipa_gradient(theta, W, P, [0, 0], [1, 1])
    dT, dW, dJ = ipa_gradient(theta, W, P, [0, 0], [1, 1], mode="decentralized")
    assert cJ == pytest.approx(dJ, abs=1e-12)
    np.testing.assert_allclose(cT, dT, atol=1e-10)
    np.testing.assert_allclose(cW, dW, atol=1e-10)


def test_finite_differences(two_agent_case):
    # Off the targets: on a target the sensing kink makes dp/ds ambiguous (on_target_rule).
    P, theta, W = two_agent_case
    thj = theta + 0.3 * np.sin(np.arange(1, theta.shape[1] + 1))
    s0, u0 = [0, 0], [1, 1]
    jT, jW, _ = ipa_gradient(thj, W, P, s0, u0)
    eps = 1e-5
    err_t = err_w = 0.0
    for n in range(2):
        for k in range(3):
            tp, tm = thj.copy(), thj.copy()
            tp[n, k] += eps
            tm[n, k] -= eps
            fd = (ipa_gradient(tp, W, P, s0, u0)[2] - ipa_gradient(tm, W, P, s0, u0)[2]) / (2 * eps)
            err_t = max(err_t, abs(fd - jT[n, k]))
            Wp, Wm = W.copy(), W.copy()
            Wp[n, k] += eps
            Wm[n, k] -= eps
            fd = (ipa_gradient(thj, Wp, P, s0, u0)[2] - ipa_gradient(thj, Wm, P, s0, u0)[2]) / (2 * eps)
            err_w = max(err_w, abs(fd - jW[n, k]))
    assert err_t < 1e-5 and err_w < 1e-5


def test_unreached_switching_points_have_zero_gradient(two_agent_case):
    P, theta, W = two_agent_case
    gT, gW, _ = ipa_gradient(theta, W, P, [0, 0], [1, 1])
    assert np.all(gT[:, -4:] == 0) and np.all(gW[:, -4:] == 0)


def test_optimizer_reduces_cost(two_agent_case):
    P, theta, W = two_agent_case
    _, _, cost = optimize_trajectories(theta, W, P, [0, 0], [1, 1], iters=8)
    assert cost[-1] < cost[0]


def test_simulate_line_matches_exact_cost():
    """Euler simulation (animation data) agrees with the exact cost to ~0.2%."""
    from persistent_monitoring.line1d import simulate_line
    P = make_problem(45, 150, np.arange(5, 41, 5), A=0.8, R0=1.0, r=3.0, B=5.0)
    th, W = init_trajectory(5, 40, 0.5, 40, "sweep", P.targets)
    t, s, R, J = simulate_line(P, th, W, 0.0, dt=0.01)
    exact = ipa_gradient(th[None, :], W[None, :], P, np.array([0.0]), np.array([1.0]))[2]
    assert J[-1] == pytest.approx(exact, rel=2e-3)
    assert s.shape == (1, t.size) and R.shape == (t.size, 8) and np.all(R >= 0)


def test_decentralized_demo_final_costs(monkeypatch, capsys):
    import runpy
    import sys
    from pathlib import Path

    demo = Path(__file__).resolve().parents[1] / "examples/line1d/run_decentralized_demo.py"
    monkeypatch.setattr(sys, "argv", [str(demo), "1", "--no-animation"])
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    runpy.run_path(str(demo), run_name="__main__")
    costs = [float(line.split("=")[-1]) for line in capsys.readouterr().out.splitlines()]
    np.testing.assert_allclose(costs, [33.4617, 33.4617, 33.2269], atol=5e-5)

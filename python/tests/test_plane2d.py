"""Tests of the elliptical-trajectory scenario: analytic, brute-force, finite-difference and golden checks."""
import numpy as np
import pytest

from persistent_monitoring.plane2d import (
    ellipse_example_parameters, ellipse_example_problem, ellipse_points, make_ellipse_problem, optimize_ellipses, run_euler)


def shifted_theta():
    """The example's initial ellipses moved off any symmetric position."""
    return ellipse_example_parameters() + np.array([[0.13, -0.07, 0.11, 0.05, 0.02], [-0.09, 0.10, -0.06, 0.04, 0.03]])


def brute_force_cost(P, theta, dt=1e-3):
    """Independent time-stepped simulation (midpoint rule for the phase, trapezoid rule for the cost)."""
    anomaly = P.rho0.copy()
    uncertainty = P.R0.copy()
    semi_major, semi_minor = theta[:, 2], theta[:, 3]
    total = 0.0
    for _ in range(int(round(P.T / dt))):
        arc_rate = np.sqrt(semi_major ** 2 * np.sin(anomaly) ** 2 + semi_minor ** 2 * np.cos(anomaly) ** 2)
        mid_anomaly = anomaly + 0.5 * dt / arc_rate
        distance = np.sqrt(((ellipse_points(theta, mid_anomaly)[None] - P.x[:, None]) ** 2).sum(-1))
        detection = 1 - np.prod(1 - np.maximum(0.0, 1 - distance / P.r), axis=1)
        new_uncertainty = np.maximum(0.0, uncertainty + (P.A - P.B * detection) * dt)
        total += 0.5 * (uncertainty + new_uncertainty).sum() * dt
        uncertainty = new_uncertainty
        mid_arc_rate = np.sqrt(semi_major ** 2 * np.sin(mid_anomaly) ** 2 + semi_minor ** 2 * np.cos(mid_anomaly) ** 2)
        anomaly = anomaly + dt / mid_arc_rate
    return total / P.T


def test_unsensed_targets_grow_linearly():
    """An ellipse far from every target: R_i = R_i(0) + A_i t, so J = sum R0 + A T / 2 and the gradient is 0."""
    P = make_ellipse_problem(20.0, [(0, 0), (1, 2)], [1, 2], 5, [1, 3], 1, [0.0])
    result = run_euler(P, np.array([[50.0, 50.0, 2.0, 1.0, 0.3]]), time_step=0.1)
    assert result["J"] == pytest.approx(4 + 3 * 20 / 2, rel=1e-12) and np.all(result["grad"] == 0)


def test_cost_matches_brute_force_and_converges_with_the_time_step():
    P = ellipse_example_problem(T=40.0)
    theta = shifted_theta()
    reference = brute_force_cost(P, theta)
    errors = [abs(run_euler(P, theta, time_step=dt, gradient=False)["J"] - reference) / reference for dt in (0.1, 0.01)]
    assert errors[0] < 1e-2 and errors[1] < 2e-3 and errors[1] < errors[0]


@pytest.mark.parametrize("horizon", [60.0, 6.05])
def test_gradient_matches_finite_differences_of_the_computed_cost(horizon):
    """The centralized gradient (including the phase dependence on a and b) is T times the derivative of the Euler cost."""
    P = ellipse_example_problem(T=horizon)
    theta = shifted_theta()
    grad = run_euler(P, theta)["grad"]
    for index in np.ndindex(*theta.shape):
        step = np.zeros_like(theta)
        step[index] = 1e-6
        derivative = (run_euler(P, theta + step, gradient=False)["J"] - run_euler(P, theta - step, gradient=False)["J"]) / 2e-6
        assert grad[index] == pytest.approx(P.T * derivative, rel=1e-4, abs=1e-2)


def test_gradient_flag_and_trace_are_consistent():
    P = ellipse_example_problem(T=30.0)
    theta = shifted_theta()
    result = run_euler(P, theta, gradient=False)
    assert "grad" not in result and result["J"] == run_euler(P, theta)["J"]
    traced = run_euler(P, theta, trace=True)
    assert traced["R"].shape == (len(traced["t"]), P.num_targets) and np.all(traced["R"] >= 0)
    assert traced["s"].shape == (len(traced["t"]), P.num_agents, 2) and traced["t"][-1] == P.T
    integral = np.trapezoid(traced["R"].sum(axis=1), traced["t"])
    assert integral / P.T == pytest.approx(traced["J"], rel=1e-12)


@pytest.mark.parametrize("dt", [0.1, 0.3, 2.0])
def test_exact_horizon_and_partial_step(dt):
    P = make_ellipse_problem(1, [(0, 0)], 1, 5, 1, 1, [0])
    out = run_euler(P, [[50, 50, 1, 1, 0]], time_step=dt, trace=True)
    assert out["t"][-1] == P.T and np.all(np.diff(out["t"]) > 0)
    assert len(out["t"]) == int(np.ceil(P.T / dt)) + 1
    assert out["J"] == pytest.approx(1.5, rel=1e-12)
    assert out["R"][-1, 0] == pytest.approx(2)
    np.testing.assert_allclose(out["s"][-1, 0], 50 + np.array([np.cos(1), np.sin(1)]))


def test_optimisation_decreases_the_cost():
    P = ellipse_example_problem(T=60.0)
    theta, history = optimize_ellipses(P, ellipse_example_parameters(), iters=60, step=1e-3, alpha=1.0)
    assert history[-1] < 0.6 * history[0] and np.all(np.isfinite(theta))


GOLDEN = dict(J=565.162241862648, norm_grad=6357.791824061957)   # recorded; the checks above validate the implementation


def test_golden_values():
    P = ellipse_example_problem(150.0)
    result = run_euler(P, shifted_theta())
    assert result["J"] == pytest.approx(GOLDEN["J"], rel=1e-9)
    assert np.linalg.norm(result["grad"]) == pytest.approx(GOLDEN["norm_grad"], rel=1e-9)


TWO_ELLIPSES = np.array([[5.13, 4.93, 6.61, 5.05, 0.02], [14.91, 15.10, 6.44, 5.04, np.pi / 2 + 0.03]])


def test_decentralized_gradient():
    """Same cost; with one agent (which always senses the target it depletes) the same gradient; with two agents a different one."""
    P = ellipse_example_problem(30.0)
    central, decentral = run_euler(P, TWO_ELLIPSES), run_euler(P, TWO_ELLIPSES, decentralized=True)
    assert decentral["J"] == central["J"] and not np.allclose(decentral["grad"], central["grad"])
    single = make_ellipse_problem(60.0, [(5, 5), (10, 5)], 1.5, 10.0, 15.0, 5.0, [0.0])
    theta = np.array([[7.0, 6.0, 4.0, 2.0, 0.3]])
    assert np.allclose(run_euler(single, theta, decentralized=True)["grad"], run_euler(single, theta)["grad"], rtol=1e-12, atol=1e-12)



def test_demo_reports_cost_after_last_update(monkeypatch, capsys):
    from pathlib import Path
    import runpy
    import sys

    demo = Path(__file__).resolve().parents[1] / "examples/plane2d/run_ellipse_demo.py"
    monkeypatch.setattr(sys, "argv", [str(demo)] + ["1", "--no-plot"])
    state = runpy.run_path(str(demo))
    initial = run_euler(state["P"], state["theta0"], gradient=False)["J"]
    final = run_euler(state["P"], state["theta"], gradient=False)["J"]
    assert final < initial
    assert f"J: {initial:.3f} -> {final:.3f}   (best {final:.3f})" in capsys.readouterr().out

"""Simulation of the uncertainty dynamics under elliptical trajectories (explicit Euler time stepping) and the IPA gradient.

The agent follows its ellipse at unit speed, rho'(t) = 1 / sqrt(a^2 sin^2 rho + b^2 cos^2 rho).  On each interval of length dt (shortened at T):

  * the agents are at the points of their ellipses with phase rho_k,
  * R_i <- max(R_i + (A_i - B_i P_i) * dt, 0),
  * R_i' = dR_i/dTheta_j <- R_i' + (dR_i/dt)' * dt, and R_i' is reset to 0 while R_i is 0,
  * the phase advances by rho <- rho + dt / sqrt(a^2 sin^2 rho + b^2 cos^2 rho).

The path derivative includes that the phase of an agent moving at unit speed depends on a and b: the
sensitivities d rho/da and d rho/db are propagated along with the phase.  The returned gradient is the sum int sum_i R_i' dt, which is T times
dJ/dTheta for J = (1/T) int sum_i R_i dt, so it is not divided by T.  For the centralized gradient it equals T times
the derivative of the computed cost (finite differences); decentralized=True drops non-local reset events.
"""
import numpy as np

NUM_ELLIPSE_PARAMETERS = 5                         # per agent: X, Y, a, b, phi


def ellipse_points(theta, anomaly):
    """Positions on ellipses: theta (N, 5), anomaly (..., N) -> (..., N, 2)."""
    centre_x, centre_y, semi_major, semi_minor, orientation = (theta[:, k] for k in range(NUM_ELLIPSE_PARAMETERS))
    cos_anomaly, sin_anomaly = np.cos(anomaly), np.sin(anomaly)
    return np.stack([centre_x + semi_major * cos_anomaly * np.cos(orientation) - semi_minor * sin_anomaly * np.sin(orientation),
                     centre_y + semi_major * cos_anomaly * np.sin(orientation) + semi_minor * sin_anomaly * np.cos(orientation)],
                    axis=-1)


def run_euler(P, theta, time_step=0.1, gradient=True, trace=False, decentralized=False):
    """Cost J = (1/T) int sum_i R_i dt and the IPA gradient, by explicit Euler time stepping.

    theta  (N, 5) parameters [X, Y, a, b, phi] of every agent.
    decentralized  False: when R_i reaches 0 the derivatives R_i' of all agents are reset to 0.  True: only
                   those of the agents within the sensing range r of target i at that step.
    Returns dict J, grad (N, 5; T times dJ/dTheta, see the module docstring) and with trace=True t (K+1,),
    R (K+1, M), s (K+1, N, 2).
    """
    theta = np.asarray(theta, dtype=float).reshape(P.num_agents, NUM_ELLIPSE_PARAMETERS)
    num_agents, num_targets = P.num_agents, P.num_targets
    if not np.isfinite(time_step) or time_step <= 0 or not np.isfinite(P.T) or P.T <= 0:
        raise ValueError("time_step and T must be positive and finite")
    times = np.arange(0, P.T, time_step)
    times = np.append(times[times < P.T], P.T)
    num_steps = times.size - 1
    semi_major, semi_minor, orientation = theta[:, 2], theta[:, 3], theta[:, 4]
    cos_orientation, sin_orientation = np.cos(orientation), np.sin(orientation)

    phase = P.rho0.astype(float).copy()
    phase_by_a = np.zeros(num_agents)                       # d rho / d a and d rho / d b, zero at the start
    phase_by_b = np.zeros(num_agents)
    uncertainty = P.R0.copy()
    uncertainty_grad = np.zeros((num_targets, num_agents, NUM_ELLIPSE_PARAMETERS))   # dR_i / dTheta_j
    cost = 0.0
    cost_grad = np.zeros((num_agents, NUM_ELLIPSE_PARAMETERS))
    if trace:
        uncertainty_trace = np.empty((num_steps + 1, num_targets))
        uncertainty_trace[0] = uncertainty
        position_trace = np.empty((num_steps + 1, num_agents, 2))
        position_trace[0] = ellipse_points(theta, phase)
    # Apply the same trapezoidal weights to the cost and its derivative.
    for k, dt in enumerate(np.diff(times)):
        position = ellipse_points(theta, phase)                                 # (N, 2) at t_k
        offset = position[None, :, :] - P.x[:, None, :]                         # agent minus target, (M, N, 2)
        distance = np.sqrt((offset ** 2).sum(-1))                               # (M, N)
        miss_prob = 1.0 - np.maximum(0.0, 1.0 - distance / P.r)                 # 1 - p_ij
        sensing_prob = 1.0 - miss_prob.prod(axis=1)                             # P_i, (M,)
        previous_total = uncertainty.sum()
        uncertainty = np.maximum(uncertainty + (P.A - P.B * sensing_prob) * dt, 0.0)
        if gradient:
            miss_prob_of_others = np.stack([np.prod(np.delete(miss_prob, j, axis=1), axis=1)
                                            for j in range(num_agents)], axis=1)   # (M, N)
            sensed = distance < P.r
            safe_distance = np.where(distance == 0.0, dt / 10, distance)   # guard at distance 0
            weight = np.where(sensed, P.B[:, None] * miss_prob_of_others / (P.r * safe_distance), 0.0)   # (M, N)
            cos_phase, sin_phase = np.cos(phase), np.sin(phase)
            dx, dy = offset[..., 0] * weight, offset[..., 1] * weight           # (M, N)
            rate_grad = np.empty_like(uncertainty_grad)                         # d(dR_i/dt)/dTheta_j at the current phase
            rate_grad[..., 0] = dx
            rate_grad[..., 1] = dy
            rate_grad[..., 2] = cos_phase * (cos_orientation * dx + sin_orientation * dy)
            rate_grad[..., 3] = sin_phase * (-sin_orientation * dx + cos_orientation * dy)
            rate_grad[..., 4] = ((-semi_major * cos_phase * sin_orientation - semi_minor * sin_phase * cos_orientation) * dx
                                 + (semi_major * cos_phase * cos_orientation - semi_minor * sin_phase * sin_orientation) * dy)
            tangent_x = -semi_major * sin_phase * cos_orientation - semi_minor * cos_phase * sin_orientation
            tangent_y = -semi_major * sin_phase * sin_orientation + semi_minor * cos_phase * cos_orientation
            along_path = dx * tangent_x + dy * tangent_y                    # (M, N): d(dR_i/dt)/d rho
            rate_grad[..., 2] += along_path * phase_by_a
            rate_grad[..., 3] += along_path * phase_by_b
            previous_grad = uncertainty_grad.sum(axis=0)
            uncertainty_grad = uncertainty_grad + rate_grad * dt
            depleted = uncertainty == 0.0
            reset = depleted[:, None] & (sensed if decentralized else True)     # (M, N)
            uncertainty_grad = np.where(reset[..., None], 0.0, uncertainty_grad)
            cost_grad += 0.5 * dt * (previous_grad + uncertainty_grad.sum(axis=0))
        cost += 0.5 * dt * (previous_total + uncertainty.sum())
        sin_p, cos_p = np.sin(phase), np.cos(phase)
        speed_term = semi_major ** 2 * sin_p ** 2 + semi_minor ** 2 * cos_p ** 2
        if gradient:
            rate_by_phase = -(semi_major ** 2 - semi_minor ** 2) * sin_p * cos_p * speed_term ** -1.5
            phase_by_a = phase_by_a + dt * (rate_by_phase * phase_by_a - semi_major * sin_p ** 2 * speed_term ** -1.5)
            phase_by_b = phase_by_b + dt * (rate_by_phase * phase_by_b - semi_minor * cos_p ** 2 * speed_term ** -1.5)
        phase = phase + dt / np.sqrt(speed_term)
        if trace:
            uncertainty_trace[k + 1] = uncertainty
            position_trace[k + 1] = ellipse_points(theta, phase)
    result = {"J": cost / P.T}
    if gradient:
        result["grad"] = cost_grad
    if trace:
        result["t"], result["R"], result["s"] = times, uncertainty_trace, position_trace
    return result

# Persistent monitoring — event-driven IPA

Multi-agent persistent monitoring of a finite set of targets.  Implements the
algorithms of:

* Zhou, Yu, Andersson, Cassandras, [*Optimal event-driven multi-agent persistent
  monitoring of a finite set of data sources*](https://par.nsf.gov/servlets/purl/10089830),
  IEEE Transactions on Automatic Control, 2018
  ([doi:10.1109/TAC.2018.2829469](https://doi.org/10.1109/TAC.2018.2829469)).
* Zhou, Cassandras, Yu, Andersson, [*The price of decentralization: event-driven
  optimization for multiagent persistent monitoring tasks*](https://par.nsf.gov/servlets/purl/10328551),
  IEEE Transactions on Control of Network Systems 8(2), 2021
  ([doi:10.1109/TCNS.2020.3047314](https://doi.org/10.1109/TCNS.2020.3047314)).
* Zhou, Cassandras, Yu, Andersson, *Optimal event-driven multi-agent persistent
  monitoring with graph-limited mobility*, IFAC PapersOnLine 50(1), 2181-2186, 2017
  ([doi:10.1016/j.ifacol.2017.08.278](https://doi.org/10.1016/j.ifacol.2017.08.278)).
* Zhou, Cassandras, Yu, Andersson, [*Optimal threshold-based control policies for
  persistent monitoring on graphs*](https://par.nsf.gov/servlets/purl/10122831), American Control
  Conference, 2019 (extended version: [arXiv:1803.02798](https://arxiv.org/abs/1803.02798)).

Agent trajectories are parameterised by
switching points `theta` and dwell times `W`; the gradient of the average
uncertainty `J` w.r.t. these parameters is computed online with infinitesimal
perturbation analysis (IPA) and used in gradient descent.

The same implementation exists in two languages with identical results (the golden-value
tests of both languages use the same numbers, recorded from the MATLAB code for the 1-D, graph and
threshold-policy scenarios and from the Python code for the elliptical trajectories):

* `matlab/` — MATLAB / GNU Octave (tested with Octave 9.2)
* `python/` — Python >= 3.13 with NumPy (`persistent_monitoring` package)

## Layout

One folder per scenario, plus a shared `core`:

| MATLAB (`matlab/`) | Python (`python/persistent_monitoring/`) | Content |
|---|---|---|
| `src/core` | `core/` | `initTrajectory`, `switchTimes`, static plots, `save_animation` (Python), `getOpt` |
| `src/line1d` | `line1d/` | 1-D scenario (TAC 2018): uncertainty model, `ipaGradient` / `ipa_gradient` (centralised or decentralised), `optimizeTrajectories`, `simulateLine` / `simulate_line`, `animateLine` / `animate_line` |
| `src/graph` | `graph/` | graph-limited scenario (IFAC 2017): `graphProblem`, `trajectoryPieces`, `ipaGradientGraph`, `optimizeGraph`, `allocateAgents`, `simulateGraph`, `animateGraph` (Python: `simulate`, `animate_graph`) |
| `src/graph_threshold_policy` | `graph_threshold_policy/` | threshold-based policies on node graphs (ACC 2019): `thresholdProblem` / `make_threshold_problem`, `runThreshold` / `run` (exact simulation + IPA gradient), `optimizeThresholds` / `optimize_thresholds`, `animateThreshold` / `animate_threshold`, `plotUncertainty` |
| `src/plane2d` | `plane2d/` | 2-D elliptical trajectories: `ellipseProblem` / `make_ellipse_problem`, `runEllipseEuler` / `run_euler` (simulation + IPA gradient), `optimizeEllipses` / `optimize_ellipses`, `animateEllipses` / `animate_ellipses`, `plotEllipses` |
| `examples/line1d/` | `python/examples/line1d/` | `runMultiAgentDemo`, `runDecentralizedDemo` (both end with an animation), default problem |
| `examples/graph/` | `python/examples/graph/` | `runGraphDemo` (paper examples 1 and 2) |
| `examples/graph_threshold_policy/` | `python/examples/graph_threshold_policy/` | `runThresholdPolicyDemo` (`two`, `three`, `square`, `five`) |
| `examples/plane2d/` | `python/examples/plane2d/` | `runEllipseDemo` / `run_ellipse_demo.py` |
| `tests/unitTests.m` | `python/tests/test_line1d.py` | analytic / golden-value / invariant tests (1-D) |
| `tests/graphTests.m` | `python/tests/test_graph.py` | same for the graph scenario |
| `tests/thresholdTests.m` | `python/tests/test_graph_threshold_policy.py` | same for the threshold policy |
| `tests/ellipseTests.m` | `python/tests/test_plane2d.py` | same for the elliptical trajectories |

The 1-D functions are also available directly from the top-level package, for example
`from persistent_monitoring import ipa_gradient`.

When upgrading from v0.1.0, import the IPA, model and parameter modules from
persistent_monitoring.line1d, and the trajectory and plotting modules from
persistent_monitoring.core. Top-level 1D imports still work.

## Use

MATLAB / Octave (from `matlab/`):

```matlab
setup                     % adds src/ to the path
runThresholdPolicyDemo    % threshold policies on graphs (set example = 'five' etc.)
thresholdTests            % tests of the threshold-policy scenario
runEllipseDemo            % two agents on elliptical trajectories
ellipseTests              % tests of the elliptical-trajectory scenario
runGraphDemo              % graph-limited example (set example = 2 for six agents)
runMultiAgentDemo         % 3 agents, 8 targets (set numIter = 5 for a quick try)
unitTests                 % lock down model + IPA results
```

Python (from `python/`):

```bash
pip install -e ".[plot,test]"
pytest                                          # unit tests
python examples/line1d/run_multi_agent_demo.py 20      # 20 iterations (add --no-plot to skip figures)
python examples/line1d/run_decentralized_demo.py 20
python examples/graph/run_graph_demo.py 1 300      # graph example 1 (or 2 for six agents)
```

Python naming follows PEP 8 (`ipa_gradient`, `init_trajectory`, `step_W`, `on_target_rule`,
...); the options struct of the MATLAB functions becomes keyword arguments, e.g.
`optimize_trajectories(theta, W, P, s0, u0, iters=50, ipa_options={'mode': 'decentralized'})`.
Python indices are 0-based, so target `x` is stored at index `x` of `P.A` / `P.R0`
(MATLAB: `x+1`).

## Model events

An interval ends at one of two independent kinds of event:

* **Sensing geometry** (`sensingSegment`): an agent crosses x-r, x or x+r, the
  only kinks of p(d) = max(1-|d|/r, 0).  Depends on agent positions only.
* **Saturation of R** (`depletionTime`): R hits 0, or, while R = 0, dR/dt turns
  positive (paper eq. (5): dR/dt = 0 while A <= B*P).  These are roots of the
  *joint* polynomial of all sensing agents, so they are not tied to spatial
  boundaries when several agents sense one target.

Splitting at x -/+ r(1-A/B) and omitting the "R leaves 0" event is correct for
one agent but slightly wrong with several (J off by ~4e-4 relative in an N=3
case, checked against a fine clamped-Euler simulation), so neither is used.
`tests/unitTests.m` locks down the current model and IPA results.

## Decentralised variants

`ipaGradient(..., struct('mode','decentralized'))` is the event-driven scheme of
*The price of decentralization*: each
agent keeps its own event clock and updates its gradient only at its own events,
events of neighbours sharing a target, and communicated non-local depletion
events (R_i = 0).  With `'communicateReset', false` the non-local events are
ignored (the "fully decentralised" counterpart).

* Verified: the decentralised gradient equals the centralised one to ~1e-15
  (Theorem 1) for N = 2..4, on the paper's 3-agent example and on random
  configurations.  Agents sensing a shared target update together, and
  saturation of R is detected jointly.
* Not supported: consecutive identical switching points (zero-length moves).
* Not implemented: a time-driven variant over all targets with a global event
  loop, and an online receding-horizon controller.

## Status

Implemented: the centralised and event-driven decentralised N-agent IPA path.
The number of agents is a parameter and the target uncertainty is one
polynomial model (`uncertaintyRate`).  Checked against Euler simulations,
Theorem 1 and finite differences (`tests/unitTests.m` keeps the key results).

The demos end with an animation of the result (`animateLine` / `animate_line` for 1-D, `animateGraph` /
`animate_graph` for the graph scenario; time-stepped simulation, `--no-animation` / `animate = false` to skip).

Agent dwelling exactly on a target: at `s == x, u == 0` the sensing function has
a kink and dp/ds is undefined.  Ignoring the case (e.g. reusing the previous
increment) gives errors as large as the gradient itself (dJ/dW = 0.037 instead
of 0.142), and it affects the standard initial trajectories, whose switching
points lie exactly on the targets.  `ipaGradient` uses `onTargetRule = 'zero'`
by default (dp/ds = 0, the symmetric subgradient; matches central finite
differences to ~1e-8).

## Graph-limited scenario (IFAC 2017)

Agents move on line segments in the plane (`graph/`); targets are anywhere in 2-D.
For line l a target has a projection `x(l,i)` and a perpendicular distance `d(l,i)`;
sensing is `p = max(1 - sqrt(d^2 + (x-s)^2)/r, 0)` and the joint coverage multiplies
over all agents of all lines, so a target shared by two lines couples them.
Sweeps use distinct closest points on each finite segment. A target beyond an endpoint is
reachable only if its distance to that endpoint is less than the sensing radius. Switching
points stay on the segment throughout optimization, even after the target-span bounds expire.
`paperGraphProblem` / `paper_problem` is the paper's four-line grid with eight targets.

* **Gradient.**  For a parameter of agent j, `d rho/dt = -B p'(s_j(t)) ds_j/dphi G_j(t)`
  with `G_j` the product of `(1-p)` over all other agents, `rho` reset when `R` hits 0,
  and the state sensitivities `ds/dphi` jumping at the agent's own switch events as in 1-D.
  Entering or leaving a range changes `G` only.  `p'` varies in time when `d > 0`, so it
  stays inside the integral (my derivation, checked below; the paper's eq. 15 is the 1-D form).
  The code sums over all targets directly and does not use the paper's per-line regrouping
  (eq. 24), so per-line costs of the paper are not reported, only the total.
* **Numerics.**  Event times are exact (switches, range entry/exit, target projections);
  between events the integrands are integrated with a quadratic interpolant on steps of at
  most `max_dt` (0.25); depletion times are root-finds.
* **Verified** (`tests/graphTests.m`, `python/tests/test_graph.py`): with one line and `d = 0`
  J and gradients equal the 1-D code to ~1e-14; central finite differences agree to ~1e-6
  on jittered off-target trajectories with `d > 0`, targets shared by two lines and
  perpendicular lines; halving `max_dt` changes J by < 1e-5; Python and MATLAB agree on the
  golden values.  On the paper's example the initial sweep gives J = 62.07 here and 62.14 with
  the authors' time-stepped code (`IpaGridPattern_4A.m`, run once in Octave); their gradient
  values are scaled differently and were not used.
* **Examples** (default steps `step_theta = 0.01`, `step_W = 0.02`, 300 iterations, theta
  clamped to the target span for the first 19 iterations; the paper does not state its
  settings, so these are not a reproduction):

  | | this code | paper |
  |---|---|---|
  | example 1, 4 agents | J = 30.40 | 32.59 |
  | example 2, best of 10 allocations | (2,1,2,1), J = 16.24 | extra agents on lines 1 and 3, 15.69 |
  | example 2, worst allocation | (1,1,1,3), J = 25.97 | (3,1,1,1), 21.02 |

  The best allocation matches the paper (extra agents on lines 1 and 3); the worst differs.
  Initial trajectories of the extra agents (start at the far end of the line, sweep in the
  opposite order) are my choice, and the optimiser only finds local optima, so the numbers
  depend on these choices.
* **Animation.**  The demos end with a 3-D animation of the best allocation, as in the authors'
  scripts: bars show the uncertainty of every target, dots the agents.  It uses a time-stepped
  simulation (`simulate` / `simulateGraph`, step 0.01; its J agrees with the exact cost to
  ~0.1% in the tests).  Skip it with `--no-animation` (Python) or `animate = false` (MATLAB). Record it with
  `--save=anim.gif` or `--save=anim.mp4` (Python; `.mp4` needs ffmpeg: a system install or
  `pip install -e ".[video]"`, which pulls `imageio-ffmpeg`) or `videoFile = 'graph.mp4'` (MATLAB only).
* Not implemented: the event-excitation cost for the graph case, decentralised mode.

## Threshold-based policies on graphs (ACC 2019)

A different graph model from the one above: the nodes of the graph are the targets, the edges
have travel times, and an agent that dwells at node `i` is steered by a threshold matrix
`Theta` (one per agent) through the state feedback of equation (6): it stays while
`R_i > theta_ii` and then moves to the first neighbour `j` (in the agent's priority order) with
`R_j >= theta_ij`.  The thresholds are optimised with IPA (equation (24)).

`graph_threshold_policy.run(P, theta)` simulates the hybrid system exactly (event times in closed
form) and returns the cost and the IPA gradient from the event rules of equations (12)-(23).  Tests
(`python/tests/test_graph_threshold_policy.py`):

* the gradient equals central finite differences to ~1e-8 on all example problems,
* the cost agrees with an independent time-stepped simulation (0.2%),
* one agent, two nodes (the paper's example, A/B = 0.3) and three nodes: the diagonal thresholds are
  driven to 0 and `dJ/dtheta_i -> 1` for a long horizon (Theorem 1, Remark 5),
* two agents, five nodes (positions, rates and initial thresholds of the paper's counterexample):
  agent 1 visits 1-5-4-2-1-5-... under the initial thresholds and 1-5-4-2-1-2-... under the final
  thresholds the paper lists, exactly as the paper states, and the optimised diagonal is not zero.

```bash
python examples/graph_threshold_policy/run_threshold_policy_demo.py five 300 --save=five.gif   # Python
```
```matlab
example = 'five'; runThresholdPolicyDemo        % MATLAB / Octave, after setup
```

Python simulations can also use a travel-time matrix (delta) without coordinates.
In that case, the default priority is shortest travel time first, with ties broken
by node index. Supply coordinates (xy) to animate agent positions.

The demo plots the cost history and the node uncertainties `R_i(t)` and animates the run.
The square demo (`R0 = (3, 1, 2, 4)`, `alpha = 0.3`, step 1) reaches J = 36.44 against the
paper's 36.20.  The five-node optimisation does not reproduce the paper's final thresholds or cost
curve; only the visiting sequences above are checked.  The three-node example is an extension, and
the dynamic-programming comparison (J = 31.15) is not implemented.

## Elliptical trajectories in the plane

Each agent moves at unit speed on an ellipse with parameters `[X, Y, a, b, phi]` (centre, semi-axes,
orientation) from a fixed initial phase `rho0`; the target uncertainty follows `dR_i/dt = A_i - B_i P_i(s)` with
a linear sensing model, and the parameters are optimised with the IPA gradient.
`plane2d.run_euler(P, theta, time_step=0.1)` is an explicit-Euler time-stepped simulation: at every step the agents move along their ellipses, `R_i` is updated
and clamped at 0, and the derivatives `R_i'` with respect to all parameters are accumulated and reset while
`R_i = 0`.  The final step is shortened when necessary to end exactly at T. The cost and its
gradient use trapezoidal integration over the same intervals. The gradient is the integral of `sum_i R_i'` (so it is `T` times `dJ/dTheta`, not divided by `T`) and
includes the dependence of the phase of a unit-speed agent on `a` and `b`.
With `decentralized=True` only the agents within sensing range of target `i` reset their derivative when
`R_i` hits 0, the other agents keep it (a fully decentralized rule; the default equals the centralized
gradient).  Tests (`python/tests/test_plane2d.py`):

* the gradient equals central finite differences of the computed cost (all five parameters, ~1e-4),
* the cost agrees with an independent small-step simulation and converges as the time step shrinks,
* targets nobody senses grow linearly (analytic), and golden values are recorded.

```bash
python examples/plane2d/run_ellipse_demo.py 500 [--decentralized] [--no-plot] [--save=anim.gif]   # Python
```
```matlab
runEllipseDemo        % MATLAB / Octave after setup; optional variables numIter, timeStep, decentralized, headless
```
 The MATLAB / Octave port (`runEllipseEuler`, `optimizeEllipses`, `runEllipseDemo`, `ellipseTests`) mirrors the Python code; the golden values in the tests are shared between the two languages.

## Acknowledgments

AI tools were used to review and test the code and to translate implementations between MATLAB and Python.

## License and citation

MIT License (see `LICENSE`).  If you use this code, please cite the relevant paper above
(`CITATION.cff` has the details).

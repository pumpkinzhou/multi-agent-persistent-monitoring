# Persistent monitoring in 1-D — event-driven IPA

Multi-agent persistent monitoring of a finite set of targets.  Implements the
algorithms of:

* Zhou, Yu, Andersson, Cassandras, [*Optimal event-driven multi-agent persistent
  monitoring of a finite set of data sources*](https://par.nsf.gov/servlets/purl/10089830),
  IEEE Transactions on Automatic Control, 2018.
* Zhou, Cassandras, Yu, Andersson, [*The price of decentralization: event-driven
  optimization algorithms for multi-agent persistent monitoring tasks*](https://par.nsf.gov/servlets/purl/10328551),
  IEEE Transactions on Control of Network Systems 8(2), 2021
  ([doi:10.1109/TCNS.2020.3047314](https://doi.org/10.1109/TCNS.2020.3047314)).

Agent trajectories are parameterised by
switching points `theta` and dwell times `W`; the gradient of the average
uncertainty `J` w.r.t. these parameters is computed online with infinitesimal
perturbation analysis (IPA) and used in gradient descent.

The same implementation exists in two languages with identical results (the
Python golden-value tests use numbers recorded from the MATLAB code):

* `matlab/` — MATLAB / GNU Octave (tested with Octave 9.2)
* `python/` — Python >= 3.13 with NumPy (`persistent_monitoring` package)

## Layout

| MATLAB (`matlab/`) | Python (`python/persistent_monitoring/`) | Content |
|---|---|---|
| `src/model` | `model.py` | target uncertainty dynamics `R`: sensing geometry, `dR/dt` polynomial, event times |
| `src/ipa` | `ipa.py` | `ipaGradient` / `ipa_gradient` (N-agent IPA, centralised or event-driven decentralised), `coverageGain`, `optimizeTrajectories` |
| `src/trajectory` | `trajectory.py` | `initTrajectory`, `switchTimes` |
| `src/plotting` | `plotting.py` | trajectory and cost plots |
| `examples/` | `python/examples/` | `runMultiAgentDemo`, `runDecentralizedDemo`, default problem (`exampleParams` / `example_params`) |
| `tests/unitTests.m` | `python/tests/test_unit.py` | analytic / golden-value / invariant tests |

## Use

MATLAB / Octave (from `matlab/`):

```matlab
setup                     % adds src/ to the path
runMultiAgentDemo         % 3 agents, 8 targets (set numIter = 5 for a quick try)
unitTests                 % lock down model + IPA results
```

Python (from `python/`):

```bash
pip install -e ".[plot,test]"
pytest                                          # unit tests
python examples/run_multi_agent_demo.py 20      # 20 iterations (add --no-plot to skip figures)
python examples/run_decentralized_demo.py 20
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

Not implemented: animations, 2-D code, Simulink models, the 1-agent / 2-agent
specific variants, the event-excitation metric, and the single-target boundary
analysis.

Agent dwelling exactly on a target: at `s == x, u == 0` the sensing function has
a kink and dp/ds is undefined.  Ignoring the case (e.g. reusing the previous
increment) gives errors as large as the gradient itself (dJ/dW = 0.037 instead
of 0.142), and it affects the standard initial trajectories, whose switching
points lie exactly on the targets.  `ipaGradient` uses `onTargetRule = 'zero'`
by default (dp/ds = 0, the symmetric subgradient; matches central finite
differences to ~1e-8).

## Acknowledgments

AI tools were used to review and test the paper’s MATLAB code and translate it into Python.

## License

This project is licensed under the [MIT License](LICENSE).

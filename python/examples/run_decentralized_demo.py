"""Centralised vs event-driven decentralised IPA, 2 agents.

Compares, on the same problem and initial trajectories,
  'centralized'                   every agent uses global information
  'decentralized'                 "almost decentralized" scheme of Thm 1
                                  (local events + non-local depletion events)
  'decentralized, ignore resets'  fully local: non-local events ignored
(Zhou, Cassandras, Yu, Andersson, "The price of decentralization").
Theorem 1 says the first two coincide.  The agents sweep overlapping target
ranges (5..25 and 15..30), so the third variant differs.
Run from the python/ folder:  python examples/run_decentralized_demo.py [num_iter]
"""
import sys

import numpy as np

from persistent_monitoring import init_trajectory, make_problem, optimize_trajectories


def main(num_iter=50, T=300):
    P = make_problem(L=45, T=T, tar=np.arange(5, 31, 5), A=0.5, R0=1.0, r=3.0, B=5.0)

    max_switch = 300
    theta = np.zeros((2, max_switch))
    W = np.zeros((2, max_switch))
    theta[0], W[0] = init_trajectory(5, 25, 0.5, max_switch, "sweep", P.targets)
    theta[1], W[1] = init_trajectory(15, 30, 0.5, max_switch, "sweep", P.targets)
    s0 = np.array([0.0, 35.0])
    u0 = np.array([1.0, -1.0])

    variants = [("centralized", {"mode": "centralized"}),
                ("decentralized", {"mode": "decentralized"}),
                ("decentralized, ignore resets", {"mode": "decentralized", "communicate_reset": False})]
    histories = []
    for name, ipa_options in variants:
        _, _, cost = optimize_trajectories(theta, W, P, s0, u0, iters=num_iter, bounds=(5, 30),
                                           alpha_decay=0.7, step_W=0.1, min_W=0.0,
                                           ipa_options=ipa_options)
        histories.append(cost)
        print("%-30s final J = %.4f" % (name, cost[-1]))

    return histories


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 50)

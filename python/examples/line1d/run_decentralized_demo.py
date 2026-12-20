"""Centralised vs event-driven decentralised IPA, 2 agents.

Compares, on the same problem and initial trajectories,
  'centralized'                   every agent uses global information
  'decentralized'                 "almost decentralized" scheme of Thm 1
                                  (local events + non-local depletion events)
  'decentralized, ignore resets'  fully local: non-local events ignored
(Zhou, Cassandras, Yu, Andersson, "The price of decentralization").
Theorem 1 says the first two coincide.  The agents sweep overlapping target
ranges (5..25 and 15..30), so the third variant differs.
Run from the python/ folder:  python examples/line1d/run_decentralized_demo.py [num_iter] [--no-plot] [--no-animation] [--save=anim.gif|anim.mp4]
The three resulting trajectories are animated one above the other.
"""
import sys

import numpy as np

from persistent_monitoring import init_trajectory, ipa_gradient, make_problem, optimize_trajectories


def main(num_iter=50, T=300, animate=True, save=None):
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
    histories, runs = [], []
    for name, ipa_options in variants:
        th, Wn, cost = optimize_trajectories(theta, W, P, s0, u0, iters=num_iter, bounds=(5, 30),
                                           alpha_decay=0.7, step_W=0.1, min_W=0.0,
                                           ipa_options=ipa_options)
        # The optimizer records costs before each update.
        _, _, final_cost = ipa_gradient(th, Wn, P, s0, u0, **ipa_options)
        cost = np.append(cost, final_cost)
        histories.append(cost)
        runs.append(dict(name=name, theta=th, W=Wn, s0=s0))
        print("%-30s final J = %.4f" % (name, cost[-1]))

    if animate:
        import matplotlib.pyplot as plt
        from persistent_monitoring.line1d.animation import animate_line
        from persistent_monitoring.core.plotting import save_animation
        _, anim = animate_line(P, runs, frame_every=25)
        if save:
            save_animation(anim, save)
            print("animation saved to", save)
        plt.show()
    return histories


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--save=")), None)
    animate = "--no-plot" not in sys.argv and "--no-animation" not in sys.argv
    main(int(args[0]) if args else 50, animate=animate, save=save)

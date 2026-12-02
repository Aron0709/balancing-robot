"""Command-line entry point: ``balbot {evaluate,gif,demo,linearize}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _cmd_linearize(_: argparse.Namespace) -> None:
    from balbot.experiments import exp_linearization

    r = exp_linearization()
    print("analytic poles  [1/s]:", np.round(r["poles_analytic"], 3))
    print("MuJoCo FD poles [1/s]:", np.round(r["poles_mujoco_fd"], 3))
    print(f"max |Ad_analytic - Ad_fd| = {r['Ad_max_abs_err']:.2e}, ||dBd||/||Bd|| = {r['Bd_rel_err']:.2%}")


def _cmd_evaluate(a: argparse.Namespace) -> None:
    from balbot.experiments import run_all

    res = run_all(Path(a.out), Path(a.media))
    print(json.dumps(res["push"]["max_impulse_ideal"], indent=2))


def _cmd_gif(a: argparse.Namespace) -> None:
    from balbot.model import SceneOptions
    from balbot.render import make_gif

    res = make_gif(Path(a.out), controllers=a.controllers, fps=a.fps, scene=SceneOptions(bumps=a.bumps))
    for c, r in res.items():
        print(f"{c}: fell={r.fell}, peak pitch {np.rad2deg(r.max_abs_pitch):.1f} deg")


def _cmd_demo(a: argparse.Namespace) -> None:
    from balbot.interactive import run_interactive, run_scripted

    if a.interactive:
        run_interactive(a.controller)
    else:
        run_scripted(a.controller)


def main(argv: list[str] | None = None) -> int:
    """CLI dispatcher."""
    ap = argparse.ArgumentParser(prog="balbot", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("linearize", help="compare hand-derived model with mjd_transitionFD").set_defaults(fn=_cmd_linearize)
    ev = sub.add_parser("evaluate", help="run the full evaluation suite (~2-3 min)")
    ev.add_argument("--out", default="results")
    ev.add_argument("--media", default="media")
    ev.set_defaults(fn=_cmd_evaluate)
    g = sub.add_parser("gif", help="render the side-by-side demo GIF")
    g.add_argument("--out", default="media/demo.gif")
    g.add_argument("--controllers", nargs="+", default=["PID", "LQR", "MPC"])
    g.add_argument("--fps", type=int, default=15)
    g.add_argument("--bumps", action="store_true")
    g.set_defaults(fn=_cmd_gif)
    d = sub.add_parser("demo", help="live viewer: scripted commands, or keyboard with --interactive")
    d.add_argument("--controller", default="LQR", choices=["PID", "LQR", "MPC"])
    d.add_argument("--interactive", action="store_true", help="arrow keys drive, P = push (mjpython on macOS)")
    d.set_defaults(fn=_cmd_demo)
    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

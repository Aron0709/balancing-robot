"""Evaluation suite: every number in the README is produced by this module.

Run ``python -m balbot.experiments`` (or ``balbot evaluate``). Results are
written to ``results/metrics.json`` and plots to ``media/``.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from balbot.controllers import Controller
from balbot.dynamics import continuous_ab, discretize, linear_model
from balbot.linearize import discrete_to_continuous_poles, fd_linearize
from balbot.model import SceneOptions, load_model, params_from_model
from balbot.sensors import EstimatorKind, IMUNoise
from balbot.sim import CONTROL_DT, Push, SimResult, Simulator, make_controller, nominal_design

CONTROLLERS = ("PID", "LQR", "MPC")
COLORS = {"PID": "#257de0", "LQR": "#f47230", "MPC": "#00b894", "MPC (lean limit)": "#6a4ce2"}
LEAN_LIMIT = 0.12  # rad, soft constraint used by the "MPC (lean limit)" variant


def _controller(name: str, scene: SceneOptions | None = None, **kw: Any) -> Controller:
    """Controller designed on the *nominal* model but told the true actuator limits."""
    p, lm = nominal_design()
    if scene is not None:
        p = dataclasses.replace(p, tau_max=2 * scene.torque_limit, k_emf=2 * scene.torque_limit / scene.no_load_speed)
    return make_controller(name, p, lm, **kw)


def survives(
    name: str,
    impulse: float,
    scene: SceneOptions | None = None,
    estimator: EstimatorKind = "ideal",
    noise: IMUNoise | None = None,
    seed: int = 0,
    duration: float = 4.0,
    accel_gate: float | None = 0.5,
    **kw: Any,
) -> bool:
    """Does the robot stay up after a forward push of ``impulse`` N s at t = 0.5 s?"""
    ctrl = _controller(name, scene, **kw)
    sim = Simulator(ctrl, scene, estimator, noise, seed=seed, accel_gate=accel_gate)
    return not sim.run(duration, pushes=[Push(0.5, impulse)]).fell


def max_impulse(name: str, hi: float = 3.0, iters: int = 9, **kw: Any) -> float:
    """Bisection on the largest recoverable push (resolution hi / 2**iters)."""
    lo = 0.0
    if not survives(name, lo, **kw):
        return 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if survives(name, mid, **kw) else (lo, mid)
    return lo


def settling_time(r: SimResult, t0: float, tol_th: float = 0.02, tol_v: float = 0.05) -> float:
    """Time after ``t0`` until |theta| < tol_th and |v| < tol_v for the rest of the run."""
    ok = (np.abs(r.state[:, 1]) < tol_th) & (np.abs(r.state[:, 2]) < tol_v)
    bad = np.where(~ok)[0]
    if len(bad) == 0:
        return 0.0
    last = bad[-1]
    if last >= len(r.t) - 1:
        return float("nan")
    return float(r.t[last + 1] - t0)


# --------------------------------------------------------------------------- 1
def exp_linearization() -> dict[str, Any]:
    """Hand-derived model vs MuJoCo finite-difference linearization."""
    model = load_model()
    p = params_from_model(model)
    fd = fd_linearize(model, n_substeps=int(round(CONTROL_DT / model.opt.timestep)))
    A, B = continuous_ab(p, back_emf=True)
    Ad, Bd = discretize(A, B, CONTROL_DT)
    poles_an = np.sort(np.linalg.eigvals(A).real)
    poles_fd = np.sort(discrete_to_continuous_poles(fd.Ad, CONTROL_DT).real)
    A_comp, _ = continuous_ab(p, back_emf=False)
    return {
        "params": {k: v for k, v in dataclasses.asdict(p).items() if k != "extra"},
        "poles_analytic": poles_an.tolist(),
        "poles_mujoco_fd": poles_fd.tolist(),
        "unstable_pole_rel_err": float(abs(poles_an[-1] - poles_fd[-1]) / poles_an[-1]),
        "Ad_max_abs_err": float(np.max(np.abs(Ad - fd.Ad))),
        "Bd_rel_err": float(np.linalg.norm(Bd - fd.Bd) / np.linalg.norm(Bd)),
        "Bd_rel_err_velocity_rows": float(np.linalg.norm(Bd[2:] - fd.Bd[2:]) / np.linalg.norm(Bd[2:])),
        "poles_compensated_plant": np.sort(np.linalg.eigvals(A_comp).real).tolist(),
        "Ad_analytic": Ad.tolist(),
        "Ad_fd": fd.Ad.tolist(),
        "Bd_analytic": Bd.ravel().tolist(),
        "Bd_fd": fd.Bd.ravel().tolist(),
    }


# --------------------------------------------------------------------------- 2
def exp_push() -> dict[str, Any]:
    """Max recoverable push + response to a moderate 0.8 N s push."""
    out: dict[str, Any] = {
        "max_impulse_ideal": {},
        "max_impulse_kalman_noisy": {},
        "max_impulse_kalman_noisy_no_gate": {},
        "max_impulse_complementary_noisy": {},
        "push_0p8": {},
    }
    for c in CONTROLLERS:
        out["max_impulse_ideal"][c] = max_impulse(c)
        out["max_impulse_kalman_noisy"][c] = max_impulse(c, estimator="kalman", noise=IMUNoise())
        out["max_impulse_kalman_noisy_no_gate"][c] = max_impulse(
            c, estimator="kalman", noise=IMUNoise(), accel_gate=None
        )
        out["max_impulse_complementary_noisy"][c] = max_impulse(c, estimator="complementary", noise=IMUNoise())
        r = Simulator(_controller(c)).run(6.0, pushes=[Push(0.5, 0.8)])
        out["push_0p8"][c] = {
            "fell": r.fell,
            "peak_pitch_deg": float(np.rad2deg(r.max_abs_pitch)),
            "peak_displacement_m": float(np.max(np.abs(r.state[:, 0]))),
            "final_position_m": float(r.state[-1, 0]),
            "settling_time_s": settling_time(r, 0.5),
            "peak_torque_Nm": float(np.max(np.abs(r.tau))),
        }
    return out


# --------------------------------------------------------------------------- 3
def velocity_profile(t: float) -> float:
    """Scripted speed command used for tracking tests [m/s]."""
    if t < 0.5:
        return 0.0
    if t < 3.5:
        return 0.8
    if t < 6.5:
        return -0.4
    return 0.0


def exp_velocity() -> tuple[dict[str, Any], dict[str, SimResult]]:
    """Velocity step tracking for all controllers + the lean-limited MPC."""
    out: dict[str, Any] = {}
    runs: dict[str, SimResult] = {}
    variants: list[tuple[str, str, dict[str, Any]]] = [
        ("PID", "PID", {}),
        ("LQR", "LQR", {}),
        ("MPC", "MPC", {}),
        ("MPC (lean limit)", "MPC", {"theta_max": LEAN_LIMIT}),
    ]
    for label, name, kw in variants:
        r = Simulator(_controller(name, **kw)).run(9.0, v_ref=velocity_profile)
        e = r.state[:, 2] - r.v_ref
        # 10-90 % rise time on the first step (0 -> 0.8 m/s at t = 0.5 s)
        seg = (r.t >= 0.5) & (r.t < 3.5)
        v = r.state[seg, 2]
        ts = r.t[seg]
        t10 = ts[np.argmax(v >= 0.08)] if np.any(v >= 0.08) else np.nan
        t90 = ts[np.argmax(v >= 0.72)] if np.any(v >= 0.72) else np.nan
        out[label] = {
            "fell": r.fell,
            "rms_speed_error_mps": float(np.sqrt(np.mean(e**2))),
            "rise_time_10_90_s": float(t90 - t10),
            "overshoot_pct": float(100 * (np.max(v) - 0.8) / 0.8),
            "peak_pitch_deg": float(np.rad2deg(r.max_abs_pitch)),
        }
        runs[label] = r
    return out, runs


# --------------------------------------------------------------------------- 4
def exp_saturation(limits: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)) -> dict[str, Any]:
    """Max recoverable push as the motor stall torque shrinks."""
    out: dict[str, Any] = {"torque_limits_per_wheel": list(limits)}
    for c in CONTROLLERS:
        out[c] = [max_impulse(c, scene=SceneOptions(torque_limit=tl), iters=8) for tl in limits]
    # does MPC's knowledge of the voltage limit matter?
    out["MPC (no voltage constraint)"] = [
        max_impulse("MPC", scene=SceneOptions(torque_limit=tl), iters=8, voltage_constraint=False) for tl in limits
    ]
    return out


# --------------------------------------------------------------------------- 5
def exp_noise(scales: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0), seeds: int = 3) -> dict[str, Any]:
    """Station keeping for 10 s (with a 0.4 N s push) under increasing IMU noise."""
    out: dict[str, Any] = {"scales": list(scales)}
    for est in ("complementary", "kalman"):
        out[est] = {}
        for c in CONTROLLERS:
            rows = []
            for k in scales:
                m: dict[str, list[float]] = {"est_err": [], "pitch": [], "dtau": [], "drift": [], "fell": []}
                for sd in range(seeds):
                    r = Simulator(_controller(c), None, est, IMUNoise().scaled(k), seed=sd).run(
                        10.0, pushes=[Push(3.0, 0.4)]
                    )
                    m["fell"].append(float(r.fell))
                    sl = r.t > 1.0
                    m["est_err"].append(float(np.sqrt(np.mean((r.est[sl, 1] - r.state[sl, 1]) ** 2))))
                    m["pitch"].append(float(np.sqrt(np.mean(r.state[sl, 1] ** 2))))
                    m["dtau"].append(float(np.sqrt(np.mean(np.diff(r.tau[sl]) ** 2))))
                    m["drift"].append(float(abs(r.state[-1, 0])))
                rows.append(
                    {
                        "scale": k,
                        "falls": int(sum(m["fell"])),
                        "rms_pitch_est_err_deg": float(np.rad2deg(np.mean(m["est_err"]))),
                        "rms_pitch_deg": float(np.rad2deg(np.mean(m["pitch"]))),
                        "rms_dtau_Nm": float(np.mean(m["dtau"])),
                        "final_drift_m": float(np.mean(m["drift"])),
                    }
                )
            out[est][c] = rows
    return out


# --------------------------------------------------------------------------- 6
def exp_robustness(
    masses: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0),
    offsets: tuple[float, ...] = (-0.03, -0.015, 0.0, 0.015, 0.03),
) -> dict[str, Any]:
    """Max recoverable push with an un-modelled payload / COM offset (nominal gains)."""
    out: dict[str, Any] = {"payload_kg": list(masses), "head_offset_m": list(offsets)}
    for c in CONTROLLERS:
        grid = np.zeros((len(masses), len(offsets)))
        for i, mp in enumerate(masses):
            for j, dx in enumerate(offsets):
                sc = SceneOptions(payload_mass=mp, com_offset_x=dx)
                grid[i, j] = max_impulse(c, scene=sc, hi=4.0, iters=6)
        out[c] = grid.tolist()
    return out


# --------------------------------------------------------------------------- 7
def exp_mpc_timing() -> dict[str, Any]:
    """Wall-clock time per MPC solve (10 s velocity-tracking run, 1000 solves)."""
    out: dict[str, Any] = {}
    cases: list[tuple[str, dict[str, Any]]] = [
        ("osqp_condensed_box_only", {"voltage_constraint": False}),
        ("osqp_condensed_box+voltage", {}),
        ("osqp_condensed_box+voltage+lean", {"theta_max": LEAN_LIMIT}),
        ("cvxpy_box+voltage", {"backend": "cvxpy"}),
    ]
    for label, kw in cases:
        ctrl = _controller("MPC", **kw)
        r = Simulator(ctrl).run(10.0, v_ref=velocity_profile, pushes=[Push(7.5, 0.8)])
        st = np.array(r.solve_times) * 1e3
        out[label] = {
            "n": len(st),
            "median_ms": float(np.median(st)),
            "p95_ms": float(np.percentile(st, 95)),
            "p99_ms": float(np.percentile(st, 99)),
            "max_ms": float(np.max(st)),
        }
        iters = getattr(ctrl, "iters", [])
        if iters:
            out[label]["median_iters"] = float(np.median(iters))
            out[label]["p95_iters"] = float(np.percentile(iters, 95))
            out[label]["max_iters"] = int(np.max(iters))
            out[label]["hit_iter_cap"] = int(getattr(ctrl, "n_maxiter", 0))
    # LQR reference
    ctrl = _controller("LQR")
    s = np.zeros(4)
    from balbot.controllers import Reference

    t0 = time.perf_counter()
    for _ in range(2000):
        ctrl(s, Reference())
    out["lqr_ms"] = (time.perf_counter() - t0) / 2000 * 1e3
    return out


# ----------------------------------------------------------------------- plots
def make_plots(res: dict[str, Any], vel_runs: dict[str, SimResult], media: Path) -> None:
    """Static figures for the README."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "axes.edgecolor": "#999999",
            "axes.labelcolor": "#333333",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )

    # velocity tracking
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    r0 = next(iter(vel_runs.values()))
    ax[0].plot(r0.t, r0.v_ref, color="#191919", lw=1.2, ls="--", label="command")
    for label, r in vel_runs.items():
        ax[0].plot(r.t, r.state[:, 2], color=COLORS[label], label=label)
        ax[1].plot(r.t, np.rad2deg(r.state[:, 1]), color=COLORS[label], label=label)
    ax[1].axhline(np.rad2deg(LEAN_LIMIT), color="#999999", lw=1, ls=":")
    ax[1].axhline(-np.rad2deg(LEAN_LIMIT), color="#999999", lw=1, ls=":")
    ax[0].set_ylabel("speed [m/s]")
    ax[1].set_ylabel("pitch [deg]")
    ax[1].set_xlabel("time [s]")
    ax[0].legend(ncol=5, loc="upper right", fontsize=8)
    ax[0].set_title("Velocity tracking (MuJoCo, ideal sensing)", loc="left")
    fig.tight_layout()
    fig.savefig(media / "velocity_tracking.png", dpi=130)
    plt.close(fig)

    # saturation
    sat = res["saturation"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    tl = sat["torque_limits_per_wheel"]
    for c, mk in zip(CONTROLLERS, ("o", "s", "^"), strict=True):
        ax.plot(tl, sat[c], marker=mk, ms=7, color=COLORS[c], label=c)
    ax.set_xlabel("motor stall torque per wheel [N m]")
    ax.set_ylabel("max recoverable push [N s]")
    ax.set_title("Push recovery vs actuator strength", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(media / "saturation.png", dpi=130)
    plt.close(fig)

    # noise
    nz = res["noise"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for est, ls in (("complementary", "--"), ("kalman", "-")):
        for c in CONTROLLERS:
            rows = nz[est][c]
            ax[0].plot(
                nz["scales"],
                [q["rms_pitch_est_err_deg"] for q in rows],
                ls=ls,
                marker="o",
                color=COLORS[c],
                label=f"{c} / {est[:4]}.",
            )
            ax[1].plot(nz["scales"], [q["rms_dtau_Nm"] for q in rows], ls=ls, marker="o", color=COLORS[c])
    ax[0].set_xlabel("IMU noise scale (1 = MPU-6050-like)")
    ax[0].set_ylabel("RMS pitch-estimate error [deg]")
    ax[1].set_xlabel("IMU noise scale")
    ax[1].set_ylabel("RMS torque step |Δτ| [N m]")
    ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title("Estimator accuracy", loc="left")
    ax[1].set_title("Control chatter", loc="left")
    fig.tight_layout()
    fig.savefig(media / "noise.png", dpi=130)
    plt.close(fig)

    # robustness heatmaps
    rb = res["robustness"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    vmax = max(np.max(rb[c]) for c in CONTROLLERS)
    im = None
    for ax_, c in zip(axs, CONTROLLERS, strict=True):
        g = np.array(rb[c])
        im = ax_.imshow(g, cmap="Blues", vmin=0, vmax=vmax, origin="lower", aspect="auto")
        ax_.set_xticks(range(len(rb["head_offset_m"])), [f"{1000 * v:+.0f}" for v in rb["head_offset_m"]])
        ax_.set_yticks(range(len(rb["payload_kg"])), [f"{v:g}" for v in rb["payload_kg"]])
        ax_.set_xlabel("head COM offset [mm]")
        ax_.set_title(c, loc="left")
        ax_.grid(False)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                ax_.text(
                    j,
                    i,
                    f"{g[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if g[i, j] > 0.6 * vmax else "#191919",
                )
    axs[0].set_ylabel("un-modelled payload [kg]")
    assert im is not None
    fig.colorbar(im, ax=axs, label="max push [N s]", shrink=0.9)
    fig.suptitle(
        "Robustness: max recoverable push with un-modelled payload / COM shift (nominal gains)",
        x=0.02,
        y=1.04,
        ha="left",
    )
    fig.savefig(media / "robustness.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def replot(out_dir: Path = Path("results"), media: Path = Path("media")) -> None:
    """Regenerate figures from saved metrics (re-simulates only the cheap velocity runs)."""
    res = json.loads((out_dir / "metrics.json").read_text())
    _, vel_runs = exp_velocity()
    make_plots(res, vel_runs, media)


def run_all(
    out_dir: Path = Path("results"), media: Path = Path("media"), only: Callable[[str], bool] | None = None
) -> dict[str, Any]:
    """Run every experiment, save JSON + plots, return the metrics dict."""
    out_dir.mkdir(exist_ok=True)
    media.mkdir(exist_ok=True)
    res: dict[str, Any] = {}
    t0 = time.time()
    res["linearization"] = exp_linearization()
    print(f"[{time.time() - t0:6.1f}s] linearization done", flush=True)
    res["push"] = exp_push()
    print(f"[{time.time() - t0:6.1f}s] push done", flush=True)
    res["velocity"], vel_runs = exp_velocity()
    print(f"[{time.time() - t0:6.1f}s] velocity done", flush=True)
    res["saturation"] = exp_saturation()
    print(f"[{time.time() - t0:6.1f}s] saturation done", flush=True)
    res["noise"] = exp_noise()
    print(f"[{time.time() - t0:6.1f}s] noise done", flush=True)
    res["robustness"] = exp_robustness()
    print(f"[{time.time() - t0:6.1f}s] robustness done", flush=True)
    res["mpc_timing"] = exp_mpc_timing()
    print(f"[{time.time() - t0:6.1f}s] timing done", flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    make_plots(res, vel_runs, media)
    print(f"[{time.time() - t0:6.1f}s] plots written", flush=True)
    return res


if __name__ == "__main__":
    run_all()
    _ = linear_model  # re-exported for interactive use

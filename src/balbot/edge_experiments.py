"""Edge-case evaluation: ice patches, slopes, motor friction, pushes (baseline LQR vs adaptive LQR).

Run ``python -m balbot.edge_experiments`` (or ``balbot edge``). Every number in
the README's edge-case section comes from ``results/edge_cases.json``.

All runs use the noisy IMU + encoder model with the Kalman pitch filter and an
accelerometer DLPF (the sensor is averaged over the five 2 ms physics steps of
each 10 ms control period, like an MPU-6050's 44 Hz DLPF). Each cell is
evaluated over ``SEEDS`` random seeds: the sensor-noise realisation, the
initial tilt, and the push time, size and direction all change with the seed.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from balbot.controllers import AdaptiveFeatures, AdaptiveLQR, Controller, MotorFrictionParams
from balbot.model import SceneOptions
from balbot.sensors import IMUNoise
from balbot.sim import Push, SimResult, Simulator, make_controller, nominal_design
from balbot.traction import identify_motor_friction, motor_friction_scene

SEEDS = 20
RUNAWAY = 0.5  # m: ending further than this from the reference counts as a runaway
COLORS = {"LQR": "#f47230", "Adaptive": "#257de0", "LQR + friction FF": "#00b894"}

ICE_MUS = (1.0, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05)
SLOPES = (0.0, 3.0, 6.0, 9.0, 12.0, 15.0)
FRICTION_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0)
PUSHES = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)


def drive_and_stop(t: float) -> float:
    """0 -> 0.4 m/s at 1 m/s^2 from t = 0.5 s, cruise, decelerate to 0 by t = 3.0 s (ends near x = 0.8 m)."""
    if t <= 0.5:
        return 0.0
    return float(np.clip(min(t - 0.5, 3.0 - t), 0.0, 0.4))


def make(name: str, motor: MotorFrictionParams | None = None, features: AdaptiveFeatures | None = None) -> Controller:
    """Controllers under test; all designed on the nominal model."""
    p, lm = nominal_design()
    if name == "LQR":
        return make_controller("LQR", p, lm)
    if name == "LQR + friction FF":
        f = AdaptiveFeatures(
            slip_observer=False,
            pitch_comp=False,
            ref_shaping=False,
            traction_control=False,
            gain_schedule=False,
            slope_ff=False,
            friction_ff=True,
        )
        return AdaptiveLQR(p, lm, motor=motor, features=f)
    if name == "Adaptive":
        return AdaptiveLQR(p, lm, motor=motor, features=features)
    raise ValueError(name)


def episode(
    ctrl: Controller,
    scene: SceneOptions,
    seed: int,
    duration: float,
    push_range: tuple[float, float],
    v_ref: Callable[[float], float] | None = None,
    push_t: tuple[float, float] = (5.0, 6.0),
) -> SimResult:
    """One randomized episode (noise, initial tilt, push time/size/direction drawn from ``seed``)."""
    rng = np.random.default_rng(10_000 + seed)
    tilt = float(rng.uniform(-0.03, 0.03))
    t_push = float(rng.uniform(*push_t))
    imp = float(rng.uniform(*push_range))
    direction = float(rng.choice([-1.0, 1.0]))
    sim = Simulator(ctrl, scene, "kalman", IMUNoise(), seed=seed, initial_pitch=tilt, imu_lpf=True)
    pushes = [Push(t_push, imp, direction=direction)] if imp > 0 else []
    return sim.run(duration, v_ref=v_ref, pushes=pushes)


def metrics(r: SimResult, tail: float = 3.0) -> dict[str, float | bool]:
    """Survival, final position error, oscillation over the last ``tail`` seconds."""
    w = r.t >= r.t[-1] - tail
    err = float(abs(r.state[-1, 0] - r.x_ref[-1]))
    return {
        "fell": bool(r.fell),
        "runaway": bool((not r.fell) and err > RUNAWAY),
        "pos_err": err,
        "pitch_std_deg": float(np.rad2deg(np.std(r.state[w, 1]))),
        "x_ptp": float(np.ptp(r.state[w, 0])),
    }


def summarize(ms: list[dict[str, float | bool]]) -> dict[str, float]:
    """Aggregate over seeds; continuous metrics over the runs that stayed up."""
    ok = [m for m in ms if not m["fell"]]
    good = [m for m in ok if not m["runaway"]]

    def mean(key: str, pool: list[dict[str, float | bool]]) -> float:
        return float(np.mean([float(m[key]) for m in pool])) if pool else float("nan")

    def median(key: str, pool: list[dict[str, float | bool]]) -> float:
        return float(np.median([float(m[key]) for m in pool])) if pool else float("nan")

    return {
        "n": len(ms),
        "survival": len(ok) / len(ms),
        "success": len(good) / len(ms),  # upright AND within RUNAWAY of the reference
        "pos_err_median": median("pos_err", ok),
        "pos_err_mean": mean("pos_err", ok),
        "pitch_std_deg": mean("pitch_std_deg", ok),
        "x_ptp": mean("x_ptp", ok),
    }


# --------------------------------------------------------------------------- 1
def exp_ice(seeds: int = SEEDS) -> dict[str, Any]:
    """Drive onto an ice patch (x = 0.3..4 m) and stop on it, then a small push."""
    out: dict[str, Any] = {}
    for mu in ICE_MUS:
        scene = SceneOptions(ice_patches=((0.3, 4.0, mu),))
        row = {}
        for name in ("LQR", "Adaptive"):
            ms = [metrics(episode(make(name), scene, s, 9.0, (0.05, 0.15), v_ref=drive_and_stop)) for s in range(seeds)]
            row[name] = summarize(ms)
        out[str(mu)] = row
    return out


def exp_slope(seeds: int = SEEDS) -> dict[str, Any]:
    """Hold position on an incline (full grip) for 10 s, push at 5-6 s."""
    out: dict[str, Any] = {}
    p, _ = nominal_design()
    for a in SLOPES:
        scene = SceneOptions(slope_deg=a)
        row: dict[str, Any] = {}
        for name in ("LQR", "Adaptive"):
            ms, slope_err = [], []
            for s in range(seeds):
                c = make(name)
                r = episode(c, scene, s, 10.0, (0.1, 0.3))
                ms.append(metrics(r))
                if isinstance(c, AdaptiveLQR) and not r.fell:
                    slope_err.append(abs(np.rad2deg(c.log.slope_hat[-1]) - a))
            row[name] = summarize(ms)
            if slope_err:
                row[name]["slope_est_abs_err_deg"] = float(np.mean(slope_err))
        out[str(a)] = row
    return out


def exp_slope_ice(seeds: int = SEEDS) -> dict[str, Any]:
    """Incline x uniform friction, hold position 10 s (no push). mu < tan(slope) cannot be held by anyone."""
    out: dict[str, Any] = {}
    for a in (0.0, 5.0, 10.0):
        for mu in (1.0, 0.3, 0.2, 0.15):
            scene = SceneOptions(slope_deg=a, friction=mu)
            row = {}
            for name in ("LQR", "Adaptive"):
                ms = [metrics(episode(make(name), scene, s, 10.0, (0.0, 0.0))) for s in range(seeds)]
                row[name] = summarize(ms)
            out[f"{a}/{mu}"] = row
    return out


def exp_motor_friction(seeds: int = SEEDS) -> dict[str, Any]:
    """Station keeping for 12 s with Coulomb + viscous gear friction and a PWM deadzone."""
    out: dict[str, Any] = {}
    for lv in FRICTION_LEVELS:
        scene = motor_friction_scene(lv)
        ident, info = identify_motor_friction(scene)
        row: dict[str, Any] = {"identified": dataclasses.asdict(ident), "bench": info}
        for name in ("LQR", "LQR + friction FF", "Adaptive"):
            ms = [metrics(episode(make(name, motor=ident), scene, s, 12.0, (0.0, 0.0)), tail=6.0) for s in range(seeds)]
            row[name] = summarize(ms)
        out[str(lv)] = row
    return out


def exp_push(seeds: int = SEEDS) -> dict[str, Any]:
    """Survival vs push impulse on full grip and on mu = 0.3 (no driving; push at 1-2 s, 5 s run)."""
    out: dict[str, Any] = {}
    for mu in (1.0, 0.3):
        for imp in PUSHES:
            scene = SceneOptions(friction=mu)
            row = {}
            for name in ("LQR", "Adaptive"):
                ms = [metrics(episode(make(name), scene, s, 5.0, (imp, imp), push_t=(1.0, 2.0))) for s in range(seeds)]
                row[name] = summarize(ms)
            out[f"{mu}/{imp}"] = row
    return out


def exp_ablation(seeds: int = SEEDS) -> dict[str, Any]:
    """Ice scenario at mu = 0.15 and 0.1: one feature removed (or an optional one added) at a time."""
    variants = {
        "full (default)": AdaptiveFeatures(),
        "no slip observer": AdaptiveFeatures(slip_observer=False),
        "+ motion-compensated pitch": AdaptiveFeatures(pitch_comp=True),
        "no reference shaping": AdaptiveFeatures(ref_shaping=False),
        "+ traction limit (friction cone)": AdaptiveFeatures(traction_control=True),
        "+ gain schedule on mu_hat": AdaptiveFeatures(gain_schedule=True),
        "+ traction limit + gain schedule": AdaptiveFeatures(traction_control=True, gain_schedule=True),
        "no slope/disturbance FF": AdaptiveFeatures(slope_ff=False),
    }
    out: dict[str, Any] = {}
    for mu in (0.15, 0.1, 0.07):
        scene = SceneOptions(ice_patches=((0.3, 4.0, mu),))
        out[str(mu)] = {
            k: summarize(
                [
                    metrics(episode(make("Adaptive", features=f), scene, s, 9.0, (0.05, 0.15), v_ref=drive_and_stop))
                    for s in range(seeds)
                ]
            )
            for k, f in variants.items()
        }
    return out


# --------------------------------------------------------------------- plots
def make_plots(res: dict[str, Any], media: Path) -> None:
    """Survival-vs-friction, drift-vs-slope and limit-cycle-vs-friction-level figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    media.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    ice = res["ice"]
    mus = [float(k) for k in ice]
    for name in ("LQR", "Adaptive"):
        axs[0].plot(mus, [100 * ice[k][name]["success"] for k in ice], "o-", color=COLORS[name], label=name)
    axs[0].set_xscale("log")
    axs[0].set_xticks(mus, [f"{m:g}" for m in mus])
    axs[0].minorticks_off()
    axs[0].set_xlabel("ice-patch friction coefficient μ")
    axs[0].set_ylabel("upright and within 0.5 m [%]")
    axs[0].set_title("Drive onto ice, stop, small push")
    axs[0].invert_xaxis()
    axs[0].legend(frameon=False)
    sl = res["slope"]
    angles = [float(k) for k in sl]
    for name in ("LQR", "Adaptive"):
        axs[1].plot(angles, [100 * sl[k][name]["pos_err_median"] for k in sl], "o-", color=COLORS[name], label=name)
    axs[1].set_xlabel("incline [deg]")
    axs[1].set_ylabel("final position error, median [cm]")
    axs[1].set_title("Hold position on a slope (+ push)")
    axs[1].legend(frameon=False)
    mf = res["motor_friction"]
    lv = [float(k) for k in mf]
    for name in ("LQR", "LQR + friction FF", "Adaptive"):
        axs[2].plot(lv, [100 * mf[k][name]["x_ptp"] for k in mf], "o-", color=COLORS[name], label=name)
    axs[2].set_xlabel("gear friction level (1 = 0.04 N m + 6 % deadzone)")
    axs[2].set_ylabel("limit cycle, x peak-to-peak [cm]")
    axs[2].set_title("Station keeping with motor friction")
    axs[2].legend(frameon=False)
    for a in axs:
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(media / "edge_cases.png", dpi=130)
    plt.close(fig)


def run_all(out_dir: Path = Path("results"), media: Path = Path("media"), seeds: int = SEEDS) -> dict[str, Any]:
    """Run every edge-case experiment, write JSON + plot."""
    t0 = time.time()
    res: dict[str, Any] = {"seeds": seeds}
    for key, fn in (
        ("ice", exp_ice),
        ("slope", exp_slope),
        ("slope_ice", exp_slope_ice),
        ("motor_friction", exp_motor_friction),
        ("push", exp_push),
        ("ablation", exp_ablation),
    ):
        t = time.time()
        res[key] = fn(seeds)
        print(f"{key}: {time.time() - t:.0f} s", flush=True)
    res["wall_time_s"] = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edge_cases.json").write_text(json.dumps(res, indent=1))
    make_plots(res, media)
    return res


def replot(out_dir: Path = Path("results"), media: Path = Path("media")) -> None:
    """Redraw the figure from the saved JSON without re-running anything."""
    make_plots(json.loads((out_dir / "edge_cases.json").read_text()), media)


if __name__ == "__main__":
    run_all()

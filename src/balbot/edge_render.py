"""Before/after GIF for the edge cases: baseline LQR vs adaptive LQR on ice and on a slope."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from balbot.controllers import AdaptiveLQR, Controller
from balbot.edge_experiments import drive_and_stop, make
from balbot.model import SceneOptions
from balbot.render import label_frame
from balbot.sensors import IMUNoise
from balbot.sim import Push, Simulator
from balbot.traction import identify_motor_friction, motor_friction_scene

ICE_SCENE = SceneOptions(ice_patches=((0.3, 4.0, 0.1),), markers=(0.8,))
SLOPE_SCENE = motor_friction_scene(1.0, SceneOptions(slope_deg=10.0, markers=(0.0,)))


def render_panel(
    ctrl: Controller,
    scene: SceneOptions,
    title: str,
    duration: float,
    v_ref: Callable[[float], float] | None,
    pushes: list[Push],
    seed: int,
    camera: str = "iso",
    width: int = 320,
    height: int = 250,
    fps: int = 15,
) -> tuple[list[np.ndarray], list[float], bool]:
    """Simulate one episode and return labelled frames, frame times and whether it fell."""
    sim = Simulator(ctrl, scene, "kalman", IMUNoise(), seed=seed, initial_pitch=0.0, imu_lpf=True)
    renderer = mujoco.Renderer(sim.model, height=height, width=width)
    every = max(1, int(round(1.0 / (fps * sim.dt))))
    counter = {"k": 0}
    times: list[float] = []
    fell: dict[str, float | None] = {"t": None}
    x_ref = {"x": 0.0}
    jl, jr = sim.model.joint("wheel_l").dofadr[0], sim.model.joint("wheel_r").dofadr[0]

    def cb(data: mujoco.MjData, t: float) -> np.ndarray | None:
        x_ref["x"] += (v_ref(t) if v_ref else 0.0) * sim.dt
        st = sim.true_state()
        if abs(st[1]) > 0.7 and fell["t"] is None:
            fell["t"] = t
        counter["k"] += 1
        if counter["k"] % every:
            return None
        times.append(t)
        renderer.update_scene(data, camera=camera)
        img = renderer.render()
        # ground-truth slip: tyre surface speed vs axle speed
        v_tyre = sim.r * (0.5 * (data.qvel[jl] + data.qvel[jr]) + st[3])
        slipping = abs(v_tyre - st[2]) > 0.1
        lines = [
            f"t = {t:4.1f} s   pitch {np.rad2deg(st[1]):+5.1f} deg",
            f"position error {100 * (st[0] - x_ref['x']):+6.1f} cm",
        ]
        if isinstance(ctrl, AdaptiveLQR) and ctrl.log.mu_hat:
            mu = ctrl.log.mu_hat[-1]
            mu_s = "high" if mu >= 1.0 else f"{mu:.2f}"
            lines.append(f"mu_hat {mu_s}   slope_hat {np.rad2deg(ctrl.log.slope_hat[-1]):+4.1f} deg")
        alert = "FELL" if fell["t"] is not None else ("WHEEL SLIP" if slipping else None)
        return label_frame(img, title, lines, alert=alert)

    res = sim.run(duration, v_ref=v_ref, pushes=pushes, frame_cb=cb, stop_on_fall=False)
    renderer.close()
    return res.frames, times, res.fell


def make_edge_gif(path: Path, fps: int = 15, ice_seed: int = 0, slope_seed: int = 0) -> dict[str, bool]:
    """2 x 2 GIF: rows = (ice patch mu = 0.1, 10 deg slope with gear friction), cols = (LQR, adaptive)."""
    motor, _ = identify_motor_friction(SLOPE_SCENE)
    rows = []
    fell: dict[str, bool] = {}
    specs = [
        ("ice", ICE_SCENE, drive_and_stop, [Push(5.0, 0.1)], ice_seed, "ice mu=0.1", None, "iso"),
        ("slope", SLOPE_SCENE, None, [Push(4.0, 0.25, direction=-1.0)], slope_seed, "10 deg slope", motor, "side"),
    ]
    for key, scene, vref, pushes, seed, tag, mot, cam in specs:
        panels = []
        for name, label in (("LQR", "LQR baseline"), ("Adaptive", "Adaptive LQR")):
            ctrl = make(name, motor=mot)
            frames, times, f = render_panel(
                ctrl, scene, f"{label} | {tag}", 8.0, vref, pushes, seed, camera=cam, fps=fps
            )
            panels.append(frames)
            fell[f"{key}/{name}"] = f
        n = min(len(p) for p in panels)
        sep = np.full((panels[0][0].shape[0], 4, 3), 255, dtype=np.uint8)
        rows.append([np.concatenate([panels[0][i], sep, panels[1][i]], axis=1) for i in range(n)])
    n = min(len(r) for r in rows)
    hsep = np.full((4, rows[0][0].shape[1], 3), 255, dtype=np.uint8)
    frames = [np.concatenate([rows[0][i], hsep, rows[1][i]], axis=0) for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_dt = float(times[1] - times[0])
    imageio.mimsave(path, frames, duration=frame_dt, loop=0, palettesize=128, subrectangles=True)  # type: ignore[arg-type]
    Image.fromarray(frames[int(6.5 / frame_dt)]).save(path.with_name(path.stem + "_frame.png"))
    return fell


if __name__ == "__main__":
    print(make_edge_gif(Path("media/edge_cases.gif")))

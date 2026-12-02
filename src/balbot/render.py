"""Offscreen rendering of scripted demos to GIF (with on-screen labels)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from balbot.model import SceneOptions
from balbot.sensors import IMUNoise
from balbot.sim import Push, SimResult, Simulator, make_controller, nominal_design

DEMO_PUSH = Push(t=6.0, impulse=0.8, duration=0.1)


def demo_v_ref(t: float) -> float:
    """Scripted speed command for the demo: balance, drive, stop, (push), reverse."""
    if 1.0 <= t < 4.0:
        return 0.5
    if 8.0 <= t < 10.0:
        return -0.4
    return 0.0


def demo_yaw_ref(t: float) -> float:
    """A gentle turn while driving forward."""
    return 0.6 if 2.0 <= t < 3.5 else 0.0


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in (
        "DejaVuSans-Bold.ttf",
        "Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def label_frame(img: np.ndarray, title: str, lines: Sequence[str], alert: str | None = None) -> np.ndarray:
    """Draw a controller label and a few status lines onto an RGB frame."""
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    big, small = _font(22), _font(13)
    dr.rectangle([0, 0, im.width, 30], fill=(25, 25, 25))
    dr.text((8, 3), title, font=big, fill=(255, 255, 255))
    y = im.height - 18 * len(lines) - 6
    for ln in lines:
        dr.text((8, y), ln, font=small, fill=(20, 20, 20))
        y += 18
    if alert:
        w = dr.textlength(alert, font=big)
        y0 = im.height - 40
        dr.rectangle([im.width - w - 18, y0, im.width - 4, y0 + 28], fill=(236, 70, 71))
        dr.text((im.width - w - 11, y0 + 2), alert, font=big, fill=(255, 255, 255))
    return np.asarray(im)


def render_controller(
    name: str,
    duration: float = 12.0,
    width: int = 320,
    height: int = 260,
    fps: int = 20,
    camera: str = "iso",
    scene: SceneOptions | None = None,
    noisy: bool = True,
) -> tuple[list[np.ndarray], SimResult]:
    """Simulate the scripted demo for one controller and return labelled frames."""
    p, lm = nominal_design()
    ctrl = make_controller(name, p, lm)
    sim = Simulator(
        ctrl,
        scene,
        estimator="kalman" if noisy else "ideal",
        noise=IMUNoise() if noisy else None,
        initial_pitch=0.08,
    )
    renderer = mujoco.Renderer(sim.model, height=height, width=width)
    every = max(1, int(round(1.0 / (fps * sim.dt))))
    opt = mujoco.MjvOption()
    counter = {"k": 0}
    times: list[float] = []

    def cb(data: mujoco.MjData, t: float) -> np.ndarray | None:
        counter["k"] += 1
        if counter["k"] % every:
            return None
        times.append(t)
        renderer.update_scene(data, camera=camera, scene_option=opt)
        img = renderer.render()
        th = np.rad2deg(np.arctan2(-data.xmat[sim.body][6], data.xmat[sim.body][8]))
        v = demo_v_ref(t)
        pushing = DEMO_PUSH.t - 0.05 <= t < DEMO_PUSH.t + 0.6
        return label_frame(
            img,
            name,
            [f"t = {t:4.1f} s   cmd {v:+.1f} m/s", f"pitch {th:+5.1f} deg"],
            alert="PUSH!" if pushing else None,
        )

    res = sim.run(
        duration, v_ref=demo_v_ref, yaw_rate_ref=demo_yaw_ref, pushes=[DEMO_PUSH], frame_cb=cb, stop_on_fall=False
    )
    renderer.close()
    res.frame_times = times  # type: ignore[attr-defined]
    return res.frames, res


def make_gif(
    path: Path,
    controllers: Sequence[str] = ("PID", "LQR", "MPC"),
    duration: float = 12.0,
    fps: int = 20,
    scene: SceneOptions | None = None,
) -> dict[str, SimResult]:
    """Side-by-side GIF, one panel per controller."""
    panels, results = [], {}
    for c in controllers:
        frames, res = render_controller(c, duration=duration, fps=fps, scene=scene)
        panels.append(frames)
        results[c] = res
    n = min(len(f) for f in panels)
    sep = np.full((panels[0][0].shape[0], 3, 3), 255, dtype=np.uint8)
    frames = []
    for i in range(n):
        row: list[np.ndarray] = []
        for j, f in enumerate(panels):
            if j:
                row.append(sep)
            row.append(f[i])
        frames.append(np.concatenate(row, axis=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    ft = np.array(results[controllers[0]].frame_times)  # type: ignore[attr-defined]
    frame_dt = float(ft[1] - ft[0])
    imageio.mimsave(path, list(frames), duration=frame_dt, loop=0, palettesize=128, subrectangles=True)  # type: ignore[arg-type]
    idx = int(np.searchsorted(ft, DEMO_PUSH.t + 0.25))
    Image.fromarray(frames[idx]).save(path.with_name(path.stem + "_frame.png"))
    return results

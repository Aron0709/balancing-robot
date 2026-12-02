"""Live MuJoCo viewer demos.

* ``run_scripted``   -- replays the scripted demo command sequence in real time.
* ``run_interactive`` -- keyboard teleoperation:
    UP / DOWN    speed +/- 0.1 m/s        LEFT / RIGHT  yaw rate +/- 0.3 rad/s
    S            stop (zero commands)     P             push the robot (0.6 N s)

On macOS the passive viewer must be launched with ``mjpython`` (shipped with
the ``mujoco`` wheel): ``.venv/bin/mjpython -m balbot.cli demo --interactive``.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from balbot.controllers import Reference
from balbot.render import DEMO_PUSH, demo_v_ref, demo_yaw_ref
from balbot.sensors import IMUNoise
from balbot.sim import YAW_KP, Simulator, make_controller, nominal_design

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262


def control_step(sim: Simulator, cmd: dict[str, float], x_ref: float, push_force: float = 6.0) -> float:
    """One 100 Hz control period of the live demo; returns the updated position reference."""
    m, d = sim.model, sim.data
    meas = sim.sensors.corrupt(sim._ideal_measurement())
    st = sim.true_state()
    est = sim.estimator.estimate(meas, st[1], st[3])
    x_ref += cmd["v"] * sim.dt
    x_ref = float(np.clip(x_ref, est[0] - 0.5, est[0] + 0.5))  # leash: never chase a far-away reference
    tau = sim.ctrl(est, Reference(x=x_ref, v=cmd["v"]))
    dtau = YAW_KP * (cmd["w"] - float(meas.gyro[2]))
    tw = np.array([tau / 2 - dtau / 2, tau / 2 + dtau / 2])
    d.ctrl[:] = np.clip((tw + sim.k_emf * meas.wheel_rate) / sim.tau_stall, -1, 1)
    for _ in range(sim.n_sub):
        d.xfrc_applied[sim.body, :] = 0.0
        if d.time < cmd["push_until"]:
            f = np.array([push_force, 0.0, 0.0])
            d.xfrc_applied[sim.body, :3] = f
            d.xfrc_applied[sim.body, 3:] = np.cross(d.geom_xpos[sim.head] - d.xipos[sim.body], f)
        mujoco.mj_step(m, d)
    return x_ref


def _loop(name: str, interactive: bool) -> None:
    p, lm = nominal_design()
    sim = Simulator(make_controller(name, p, lm), estimator="kalman", noise=IMUNoise(), initial_pitch=0.05)
    sim.reset()
    m, d = sim.model, sim.data
    cmd = {"v": 0.0, "w": 0.0, "push_until": -1.0}

    def key(code: int) -> None:
        if code == KEY_UP:
            cmd["v"] = min(cmd["v"] + 0.1, 1.0)
        elif code == KEY_DOWN:
            cmd["v"] = max(cmd["v"] - 0.1, -1.0)
        elif code == KEY_LEFT:
            cmd["w"] += 0.3
        elif code == KEY_RIGHT:
            cmd["w"] -= 0.3
        elif code == ord("S"):
            cmd["v"] = cmd["w"] = 0.0
        elif code == ord("P"):
            cmd["push_until"] = d.time + 0.1

    import mujoco.viewer

    x_ref = 0.0
    with mujoco.viewer.launch_passive(m, d, key_callback=key if interactive else None) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()
            t = d.time
            if not interactive:
                cmd["v"], cmd["w"] = demo_v_ref(t % 12.0), demo_yaw_ref(t % 12.0)
                if abs((t % 12.0) - DEMO_PUSH.t) < sim.dt / 2:
                    cmd["push_until"] = t + DEMO_PUSH.duration
            x_ref = control_step(sim, cmd, x_ref)
            viewer.sync()
            time.sleep(max(0.0, sim.dt - (time.perf_counter() - t0)))


def run_scripted(name: str = "LQR") -> None:
    """Real-time viewer replaying the scripted demo (loops every 12 s)."""
    _loop(name, interactive=False)


def run_interactive(name: str = "LQR") -> None:
    """Keyboard teleoperation in the MuJoCo viewer."""
    _loop(name, interactive=True)

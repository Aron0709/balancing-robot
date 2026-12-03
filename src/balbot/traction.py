"""Motor-friction identification bench and edge-case scene presets.

``identify_motor_friction`` plays the role of a bench test on the real motor:
the chassis is clamped in the air (``SceneOptions(fixed_base=True)``) and the
wheels spin freely. Two experiments separate the three parameters:

1. **Steady-state duty sweep.** At constant duty ``u`` the wheel settles where
   ``tau_stall (u - d0) = (k_emf + d_nom + b) w + c``. A line fit of ``w``
   against ``u`` gives the viscous term ``b`` from the slope and the combined
   offset ``tau_stall d0 + c`` from the intercept. Deadzone and Coulomb
   friction are indistinguishable here, because both oppose a driven motor.
2. A coast-down test was meant to separate the two (the deadzone does not act
   at zero duty), but on this motor the back-EMF braking time constant is
   ~6.5 ms and MuJoCo's soft ``frictionloss`` constraint behaves viscously at
   low speed, so the fit was not usable (see README, "What failed"). The
   offset is therefore identified as one lumped breakaway torque, which the
   compensator applies in the direction of motion (or of the commanded torque
   when the wheel is still): exactly how deadzone and Coulomb friction both
   act when the motor is driving.

The identified values, not the true ones, are what the adaptive controller
uses for its feed-forward.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from balbot.controllers.adaptive import MotorFrictionParams
from balbot.model import MOTOR_DAMPING, SceneOptions, load_model


def _bench(scene: SceneOptions) -> tuple[mujoco.MjModel, mujoco.MjData]:
    m = load_model(dataclasses.replace(scene, fixed_base=True, ice_patches=(), slope_deg=0.0))
    return m, mujoco.MjData(m)


def _apply(scene: SceneOptions, duty: float) -> float:
    """Plant deadzone (the bench drives the same H-bridge)."""
    return float(np.sign(duty) * max(abs(duty) - scene.motor_deadzone, 0.0))


def identify_motor_friction(scene: SceneOptions) -> tuple[MotorFrictionParams, dict[str, float]]:
    """Bench identification of Coulomb, viscous and deadzone parameters of one wheel motor."""
    m, d = _bench(scene)
    jid = m.joint("wheel_l").dofadr[0]
    tau_stall = float(m.actuator_gainprm[0, 0])
    k_emf = -float(m.actuator_biasprm[0, 2])
    dt = m.opt.timestep

    # 1. steady-state sweep (positive and negative duty)
    us, ws = [], []
    for u in (0.2, 0.3, 0.4, 0.5, 0.6, -0.2, -0.3, -0.4, -0.5, -0.6):
        mujoco.mj_resetData(m, d)
        d.ctrl[:] = _apply(scene, u)
        samples = []
        for k in range(int(1.0 / dt)):
            mujoco.mj_step(m, d)
            if k * dt > 0.6:
                samples.append(d.qvel[jid])
        w_ss = abs(float(np.mean(samples)))
        if w_ss > 1.0:  # a stalled wheel carries no information about the line
            us.append(abs(u))
            ws.append(w_ss)
    A = np.column_stack([np.array(us), np.ones(len(us))])
    slope, intercept = np.linalg.lstsq(A, np.array(ws), rcond=None)[0]
    damping_total = tau_stall / slope  # k_emf + d_nom + b
    b = damping_total - k_emf - MOTOR_DAMPING
    offset = -intercept * damping_total  # tau_stall d0 + c

    params = MotorFrictionParams(coulomb=float(max(offset, 0.0)), viscous=max(float(b), 0.0), deadzone=0.0)
    info = {
        "fit_slope_rad_s_per_duty": float(slope),
        "fit_offset_Nm": float(offset),
        "true_coulomb": scene.motor_coulomb,
        "true_viscous": scene.motor_viscous,
        "true_deadzone": scene.motor_deadzone,
    }
    return params, info


def motor_friction_scene(level: float, base: SceneOptions | None = None) -> SceneOptions:
    """Gear-motor friction scaled by ``level`` (1 = a typical small spur-gear motor).

    Level 1: 0.04 N m Coulomb (5 % of stall torque), 0.003 N m s/rad extra viscous
    friction, 6 % PWM deadzone.
    """
    b = base or SceneOptions()
    return dataclasses.replace(b, motor_coulomb=0.04 * level, motor_viscous=0.003 * level, motor_deadzone=0.06 * level)

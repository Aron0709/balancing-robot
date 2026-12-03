"""Closed-loop simulation harness: MuJoCo plant + sensors + estimator + controller."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from balbot.controllers import AdaptiveLQR, Controller, LQRController, MPCController, PIDController, Reference
from balbot.dynamics import LinearModel, linear_model
from balbot.model import RobotParams, SceneOptions, load_model, params_from_model
from balbot.sensors import EstimatorKind, IMUNoise, RawMeasurement, SensorModel, StateEstimator

CONTROL_DT = 0.01  # s (100 Hz control loop)
FALL_ANGLE = 0.7  # rad (~40 deg): beyond this the robot is considered fallen
YAW_KP = 0.08  # N m per rad/s of yaw-rate error (differential torque)

ControllerName = str  # "PID" | "LQR" | "MPC"


@dataclass(frozen=True)
class Push:
    """Horizontal force pulse at the robot's "head": ``impulse`` N s over ``duration`` s."""

    t: float
    impulse: float
    duration: float = 0.1
    direction: float = 1.0  # +1 pushes toward +x (forward), -1 backward


@dataclass
class SimResult:
    """Logged trajectories (one row per control step)."""

    t: np.ndarray
    state: np.ndarray  # true planar state [x, theta, x_dot, theta_dot]
    est: np.ndarray  # estimated state fed to the controller
    tau: np.ndarray  # commanded total torque (before plant clamp)
    v_ref: np.ndarray
    x_ref: np.ndarray
    yaw: np.ndarray
    fell: bool
    fall_time: float | None
    solve_times: list[float] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)

    @property
    def max_abs_pitch(self) -> float:
        """Peak |theta| over the run [rad]."""
        return float(np.max(np.abs(self.state[:, 1])))


def make_controller(name: ControllerName, p: RobotParams, lm: LinearModel, **kw: object) -> Controller:
    """Factory for the three controllers designed on the nominal linear model."""
    if name == "PID":
        return PIDController(lm.dt, p.tau_max)
    if name == "LQR":
        return LQRController(lm, p.tau_max)
    if name == "MPC":
        backend = kw.get("backend", "osqp")
        horizon = int(kw.get("horizon", 30))  # type: ignore[call-overload]
        k_emf = p.k_emf if kw.get("voltage_constraint", True) else None
        theta_max = kw.get("theta_max")
        return MPCController(
            lm,
            p.tau_max,
            horizon=horizon,
            backend=backend,  # type: ignore[arg-type]
            k_emf=k_emf,
            wheel_radius=p.r,
            theta_max=None if theta_max is None else float(theta_max),  # type: ignore[arg-type]
        )
    raise ValueError(f"unknown controller {name!r}")


def nominal_design(dt: float = CONTROL_DT) -> tuple[RobotParams, LinearModel]:
    """Parameters and linear model of the *nominal* robot (what the controllers know)."""
    p = params_from_model(load_model(SceneOptions()))
    return p, linear_model(p, dt)


def true_pitch(data: mujoco.MjData, body_id: int) -> float:
    """Chassis pitch (ZYX Euler) from the body rotation matrix."""
    R = data.xmat[body_id].reshape(3, 3)
    return float(np.arctan2(-R[2, 0], R[2, 2]))


def true_yaw(data: mujoco.MjData, body_id: int) -> float:
    """Chassis heading angle."""
    R = data.xmat[body_id].reshape(3, 3)
    return float(np.arctan2(R[1, 0], R[0, 0]))


class Simulator:
    """Runs one closed-loop episode."""

    def __init__(
        self,
        controller: Controller,
        scene: SceneOptions | None = None,
        estimator: EstimatorKind = "ideal",
        noise: IMUNoise | None = None,
        seed: int = 0,
        initial_pitch: float = 0.0,
        accel_gate: float | None = 0.5,
        imu_lpf: bool = False,
    ) -> None:
        self.scene = scene or SceneOptions()
        # average the accelerometer over the physics sub-steps (an IMU's anti-aliasing DLPF).
        # Off by default so the original evaluation is reproduced bit-for-bit.
        self.imu_lpf = imu_lpf
        self._acc_sum = np.zeros(3)
        self.model = load_model(self.scene)
        self.data = mujoco.MjData(self.model)
        self.ctrl = controller
        self.dt = controller.dt
        self.n_sub = int(round(self.dt / self.model.opt.timestep))
        self.r = float(self.model.geom_size[self.model.geom("wheel_l").id][0])
        self.body = self.model.body("chassis").id
        self.sensors = SensorModel(noise or IMUNoise.none(), self.dt, np.random.default_rng(seed))
        self.estimator = StateEstimator(estimator, self.dt, self.r, gate=accel_gate)
        self.initial_pitch = initial_pitch
        self.head = self.model.geom("head").id
        self.tau_stall = float(self.model.actuator_gainprm[0, 0])
        self.k_emf = -float(self.model.actuator_biasprm[0, 2])
        names = ("gyro", "accel", "enc_l", "enc_r", "encvel_l", "encvel_r")
        self._sid = {n: int(self.model.sensor(n).adr[0]) for n in names}
        a = np.deg2rad(self.scene.slope_deg)
        self.slope_t = np.array([np.cos(a), 0.0, np.sin(a)])  # uphill unit tangent
        self.slope_n = np.array([-np.sin(a), 0.0, np.cos(a)])
        self.wheel_geoms = (self.model.geom("wheel_l").id, self.model.geom("wheel_r").id)
        self.wheel_bodies = (self.model.body("wheel_l").id, self.model.body("wheel_r").id)
        self.deadzone = self.scene.motor_deadzone

    def _update_friction_map(self) -> None:
        """Apply the spatial friction map to each wheel (wheel geoms have contact priority)."""
        if not self.scene.ice_patches:
            return
        for g, b in zip(self.wheel_geoms, self.wheel_bodies, strict=True):
            s = float(self.data.xpos[b] @ self.slope_t)
            self.model.geom_friction[g, 0] = self.scene.friction_at(s)

    def plant_duty(self, duty: np.ndarray) -> np.ndarray:
        """H-bridge + motor static friction deadzone: |duty| below the threshold produces nothing."""
        if self.deadzone <= 0:
            return duty
        return np.sign(duty) * np.maximum(np.abs(duty) - self.deadzone, 0.0)

    def reset(self) -> None:
        """Reset plant, controller and estimator."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        # tilt about the axle: rotate chassis by initial pitch about y
        th = self.initial_pitch
        d.qpos[3:7] = [np.cos(th / 2), 0.0, np.sin(th / 2), 0.0]
        d.qpos[0:3] = (self.r - 1e-4) * self.slope_n
        self._update_friction_map()
        mujoco.mj_forward(m, d)
        self.ctrl.reset()
        self.estimator.reset(th)

    def _ideal_measurement(self) -> RawMeasurement:
        sd, s = self.data.sensordata, self._sid
        accel = sd[s["accel"] : s["accel"] + 3].copy()
        if self.imu_lpf and self.data.time > 0:
            accel = self._acc_sum / self.n_sub
        return RawMeasurement(
            gyro=sd[s["gyro"] : s["gyro"] + 3].copy(),
            accel=accel,
            wheel_angle=np.array([sd[s["enc_l"]], sd[s["enc_r"]]]),
            wheel_rate=np.array([sd[s["encvel_l"]], sd[s["encvel_r"]]]),
        )

    def true_state(self) -> np.ndarray:
        """Ground-truth planar state; x and x_dot are measured along the slope (= world x on flat floor)."""
        d = self.data
        th = true_pitch(d, self.body)
        yaw = true_yaw(d, self.body)
        v_h = d.qvel[0] * np.cos(yaw) + d.qvel[1] * np.sin(yaw)
        v = v_h * self.slope_t[0] + d.qvel[2] * self.slope_t[2]
        x = d.qpos[0] * self.slope_t[0] + d.qpos[2] * self.slope_t[2]
        # free-joint angular velocity is expressed in the body frame
        return np.array([x, th, v, d.qvel[4]])

    def run(
        self,
        duration: float,
        v_ref: Callable[[float], float] | None = None,
        yaw_rate_ref: Callable[[float], float] | None = None,
        pushes: Sequence[Push] = (),
        frame_cb: Callable[[mujoco.MjData, float], np.ndarray | None] | None = None,
        stop_on_fall: bool = True,
    ) -> SimResult:
        """Simulate ``duration`` seconds; ``frame_cb`` may return rendered frames."""
        self.reset()
        m, d = self.model, self.data
        n = int(round(duration / self.dt))
        log_t, log_s, log_e, log_u, log_vr, log_xr, log_yaw = [], [], [], [], [], [], []
        frames: list[np.ndarray] = []
        x_ref = 0.0
        fell, fall_t = False, None
        for k in range(n):
            t = k * self.dt
            vr = v_ref(t) if v_ref else 0.0
            yr = yaw_rate_ref(t) if yaw_rate_ref else 0.0
            meas = self.sensors.corrupt(self._ideal_measurement())
            st = self.true_state()
            est = self.estimator.estimate(meas, st[1], st[3])
            adaptive = self.ctrl if isinstance(self.ctrl, AdaptiveLQR) else None
            if adaptive is not None:
                est = adaptive.observe(meas, est)
            x_ref += vr * self.dt
            tau = self.ctrl(est, Reference(x=x_ref, v=vr))
            dtau = YAW_KP * (yr - float(meas.gyro[2]))
            tau_wheel = np.array([tau / 2 - dtau / 2, tau / 2 + dtau / 2])  # left, right
            # motor driver: back-EMF compensation (feed-forward on encoder speed),
            # then the voltage (duty-cycle) limit of the H-bridge
            duty = (tau_wheel + self.k_emf * meas.wheel_rate) / self.tau_stall
            if adaptive is not None:
                duty = adaptive.compensate_duty(duty, tau_wheel, meas.wheel_rate, self.tau_stall)
            d.ctrl[:] = self.plant_duty(np.clip(duty, -1.0, 1.0))
            log_t.append(t)
            log_s.append(st)
            log_e.append(est)
            log_u.append(tau)
            log_vr.append(vr)
            log_xr.append(x_ref)
            log_yaw.append(true_yaw(d, self.body))
            self._acc_sum[:] = 0.0
            ia = self._sid["accel"]
            for i in range(self.n_sub):
                ts = t + i * m.opt.timestep
                d.xfrc_applied[self.body, :] = 0.0
                for p in pushes:
                    if p.t <= ts < p.t + p.duration:
                        f = np.array([p.direction * p.impulse / p.duration, 0.0, 0.0])
                        arm = d.geom_xpos[self.head] - d.xipos[self.body]
                        d.xfrc_applied[self.body, :3] += f
                        d.xfrc_applied[self.body, 3:] += np.cross(arm, f)
                self._update_friction_map()
                mujoco.mj_step(m, d)
                self._acc_sum += d.sensordata[ia : ia + 3]
            if frame_cb is not None:
                fr = frame_cb(d, t)
                if fr is not None:
                    frames.append(fr)
            if abs(true_pitch(d, self.body)) > FALL_ANGLE and not fell:
                fell, fall_t = True, t
                if stop_on_fall:
                    break
        solve_times = list(getattr(self.ctrl, "solve_times", []))
        return SimResult(
            t=np.array(log_t),
            state=np.array(log_s),
            est=np.array(log_e),
            tau=np.array(log_u),
            v_ref=np.array(log_vr),
            x_ref=np.array(log_xr),
            yaw=np.array(log_yaw),
            fell=fell,
            fall_time=fall_t,
            solve_times=solve_times,
            frames=frames,
        )


def quick_run(
    name: ControllerName,
    duration: float = 5.0,
    scene: SceneOptions | None = None,
    estimator: EstimatorKind = "ideal",
    noise: IMUNoise | None = None,
    pushes: Sequence[Push] = (),
    v_ref: Callable[[float], float] | None = None,
    initial_pitch: float = 0.0,
    seed: int = 0,
) -> SimResult:
    """Convenience wrapper: nominal design, possibly perturbed plant."""
    p, lm = nominal_design()
    ctrl = make_controller(name, p, lm)
    sim = Simulator(ctrl, scene, estimator, noise, seed=seed, initial_pitch=initial_pitch)
    return sim.run(duration, v_ref=v_ref, pushes=pushes)


__all__ = [
    "CONTROL_DT",
    "LQRController",
    "MPCController",
    "PIDController",
    "Push",
    "SimResult",
    "Simulator",
    "make_controller",
    "nominal_design",
    "quick_run",
]

"""Traction- and friction-aware LQR for ice, slopes and real (frictional) gear motors.

The baseline LQR trusts wheel odometry: ``x = r (phi + theta)``. That is only
true while the tyres roll without slipping. On a low-friction patch a large
torque spins the wheel, the encoders report a velocity the body does not have,
and the LQR "corrects" a phantom error, typically by spinning the wheel even
harder, until the robot falls or runs away. This module adds four pieces:

1. :class:`SlipObserver`, a 2-state Kalman filter fusing the IMU (horizontal
   specific force, integrated) with encoder velocity. Encoder readings whose
   innovation fails a chi-square-style gate are rejected and flagged as slip,
   so the state fed to the LQR comes from inertial dead-reckoning while the
   wheels slip. It also yields a slip ratio.
2. Friction estimation: slip onset gives an upper bound on the friction
   coefficient (the torque that broke traction), the measured body acceleration
   during slip gives the kinetic coefficient. mu_hat sets the acceleration limit
   of the reference trajectory. A motion-compensated pitch filter, hard
   traction control (torque clipped to the estimated friction cone) and an LQR
   gain schedule on mu_hat are implemented but off by default, because the
   evaluation showed they reduce survival.
3. :class:`DisturbanceObserver`: a least-squares fit of a constant along-slope
   force and a constant wheel-torque offset to the one-step prediction residual
   of the linear model. The slope force gives the incline estimate and an
   equilibrium feed-forward (lean into the hill + holding torque).
4. Motor friction compensation from *identified* parameters
   (see :func:`balbot.traction.identify_motor_friction`): Coulomb + viscous
   torque feed-forward and deadzone inversion in the motor driver.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from balbot.controllers.base import Reference
from balbot.controllers.lqr import DEFAULT_Q, dlqr
from balbot.dynamics import LinearModel, discretize
from balbot.model import RobotParams
from balbot.sensors import GRAVITY, PitchKalmanFilter, RawMeasurement

FloatArray = NDArray[np.float64]

IMU_HEIGHT = 0.16  # m, IMU site above the axle (model.py)


@dataclass(frozen=True)
class MotorFrictionParams:
    """Per-wheel gearbox friction model: tau_f = coulomb sgn(w) + viscous w, plus a PWM deadzone."""

    coulomb: float = 0.0  # N m
    viscous: float = 0.0  # N m s/rad (in addition to the nominal gearbox damping)
    deadzone: float = 0.0  # duty fraction


@dataclass(frozen=True)
class AdaptiveFeatures:
    """Switches for ablations."""

    slip_observer: bool = True  # fuse IMU + encoders, reject slipping encoder data
    pitch_comp: bool = False  # motion-compensated accelerometer pitch (needs slip_observer); off: see README
    ref_shaping: bool = True  # acceleration-limited reference, limit scaled by mu_hat
    # Off by default: both were implemented and evaluated, and both *lowered* survival on ice
    # (clipping torque to the friction cone removes the reaction torque a spinning wheel still
    # applies to the chassis). See the ablation table in the README.
    traction_control: bool = False  # limit torque to the estimated friction cone
    gain_schedule: bool = False  # LQR gain scheduled on mu_hat
    slope_ff: bool = True  # disturbance observer + equilibrium feed-forward
    friction_ff: bool = True  # motor friction / deadzone compensation


class SlipObserver:
    """KF on x = [w, b]: w = horizontal velocity of the IMU point, b = accelerometer offset.

    Prediction integrates the horizontal specific force ``a_h`` (gravity-free,
    since pitch is referenced to gravity); the measurement is the encoder
    velocity transported to the IMU point, ``r (phi_dot + theta_dot) + h cos(theta) theta_dot``.
    """

    def __init__(
        self,
        dt: float,
        r: float,
        h: float = IMU_HEIGHT,
        q_v: float = 0.02,
        q_b: float = 2e-4,
        r_enc: float = 0.02**2,
        gate_sigma: float = 3.5,
        gate_min: float = 0.10,
        hold: float = 0.15,
        confirm: int = 3,
        slip_speed: float = 0.12,
    ) -> None:
        self.dt, self.r, self.h = dt, r, h
        self.F = np.array([[1.0, -dt], [0.0, 1.0]])
        self.Q = np.diag([q_v * dt, q_b * dt])
        self.R = r_enc
        self.gate_sigma, self.gate_min = gate_sigma, gate_min
        self.hold_steps = int(round(hold / dt))
        self.confirm, self.slip_speed = confirm, slip_speed
        self.reset()

    def reset(self) -> None:
        """Zero velocity, zero offset, nothing slipping."""
        self.x = np.zeros(2)
        self.P = np.diag([0.01, 0.05])
        self.offset = 0.0  # accumulated encoder-vs-body position error [m]
        self.slip = False
        self.slip_ratio = 0.0
        self._since_slip = 10**6
        self._violations = 0
        self.a_h = 0.0
        self.innov = 0.0

    def update(self, meas: RawMeasurement, theta: float, theta_dot: float) -> tuple[float, float]:
        """Return (fused axle velocity, encoder axle velocity)."""
        acc = meas.accel
        self.a_h = float(np.cos(theta) * acc[0] + np.sin(theta) * acc[2])
        self.x = self.F @ self.x + np.array([self.a_h * self.dt, 0.0])
        self.P = self.F @ self.P @ self.F.T + self.Q
        v_enc = self.r * (float(np.mean(meas.wheel_rate)) + theta_dot)
        lever = self.h * np.cos(theta) * theta_dot
        z = v_enc + lever
        nu = z - self.x[0]
        S = self.P[0, 0] + self.R
        self.innov = float(nu)
        raw_slip = abs(nu) > max(self.gate_sigma * np.sqrt(S), self.gate_min)
        if not raw_slip:
            K = self.P[:, 0] / S
            self.x = self.x + K * nu
            self.P = self.P - np.outer(K, self.P[0, :])
            self._violations = 0
            self._since_slip += 1
        else:
            # a single outlier (quantization, pitch-estimate glitch) is rejected but not called slip
            self._violations += 1
            if self._violations >= self.confirm and abs(nu) > self.slip_speed:
                self._since_slip = 0
            else:
                self._since_slip += 1
        self.slip = self._since_slip <= self.hold_steps
        v_body = float(self.x[0]) - lever
        if self.slip:
            self.offset += (v_enc - v_body) * self.dt
        self.slip_ratio = (v_enc - v_body) / max(abs(v_enc), abs(v_body), 0.1)
        return v_body, v_enc


class DisturbanceObserver:
    """Estimates d = [f_slope (N, along x), tau_offset (N m)] from one-step model residuals."""

    # per-sample residual fits are very noisy (encoder-differentiated velocities): ~23 N / 0.7 N m
    # standard deviation. Winsorize each sample before the low-pass so one transient can't hijack it.
    CLIP = (60.0, 2.0)
    F_MAX = 0.35  # |f| <= F_MAX * m g  (inclines up to ~20 deg)

    def __init__(self, p: RobotParams, lm: LinearModel, tau_f: float = 2.0) -> None:
        a = p.M + p.m_w + p.I_w / p.r**2
        b = p.M * p.l
        c = p.I_b + p.M * p.l**2
        Einv = np.linalg.inv(np.array([[a, b], [b, c]]))
        Bc = np.zeros((4, 3))
        Bc[:, 0:1] = lm.B
        Bc[2:4, 1] = Einv @ np.array([1.0, 0.0])  # along-slope force on the x coordinate
        Bc[2:4, 2] = Einv @ np.array([1.0 / p.r, -1.0])  # torque offset enters like the motor torque
        Ad, Bd_all = discretize(lm.A, Bc, lm.dt)
        self.Ad = Ad
        self.Bu = Bd_all[:, 0]
        self.pinv = np.linalg.pinv(Bd_all[:, 1:])
        self.alpha = lm.dt / tau_f
        self.f_max = self.F_MAX * (p.M + p.m_w) * p.g
        self.reset()

    def reset(self) -> None:
        """Forget the disturbance estimate."""
        self.d = np.zeros(2)
        self._prev: tuple[FloatArray, float] | None = None

    def update(self, s: FloatArray, freeze: bool) -> None:
        """One step with the current state estimate; ``freeze`` skips the estimate update."""
        if self._prev is not None and not freeze:
            s0, u0 = self._prev
            res = s - self.Ad @ s0 - self.Bu * u0
            raw = np.clip(self.pinv @ res - self.d, -np.array(self.CLIP), np.array(self.CLIP))
            self.d = self.d + self.alpha * raw
            self.d[0] = float(np.clip(self.d[0], -self.f_max, self.f_max))

    def set_input(self, s: FloatArray, u: float) -> None:
        """Remember the state and the torque applied from it (for the next residual)."""
        self._prev = (s.copy(), u)


@dataclass
class AdaptiveLog:
    """Per-step diagnostics (one entry per control step)."""

    slip: list[bool] = field(default_factory=list)
    slip_ratio: list[float] = field(default_factory=list)
    mu_hat: list[float] = field(default_factory=list)
    slope_hat: list[float] = field(default_factory=list)
    tau_offset: list[float] = field(default_factory=list)
    tau_limit: list[float] = field(default_factory=list)


class AdaptiveLQR:
    """LQR + slip observer + traction control + gain schedule + slope and motor-friction feed-forward."""

    name = "Adaptive LQR"

    MU_GRID = (0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8)
    MU_MAX = 2.0  # "unknown / high grip": no traction limit

    def __init__(
        self,
        p: RobotParams,
        lm: LinearModel,
        motor: MotorFrictionParams | None = None,
        features: AdaptiveFeatures | None = None,
        traction_margin: float = 0.85,
        mu_recover_rate: float = 0.6,
    ) -> None:
        self.p, self.dt = p, lm.dt
        self.f = features or AdaptiveFeatures()
        self.motor = motor or MotorFrictionParams()
        self.tau_max = p.tau_max
        self.m_tot = p.M + p.m_w
        self.normal = self.m_tot * p.g
        self.margin = traction_margin
        self.recover = mu_recover_rate
        self.K_nom, _ = dlqr(lm.Ad, lm.Bd, DEFAULT_Q, np.array([[1 / 1.6**2]]))
        # gain schedule: Bryson weight on torque = friction-limited torque budget
        self._log_mu = np.log(np.array(self.MU_GRID))
        Ks = []
        for mu in self.MU_GRID:
            tl = min(p.tau_max, mu * self.normal * p.r)
            Ks.append(dlqr(lm.Ad, lm.Bd, DEFAULT_Q, np.array([[1 / tl**2]]))[0][0])
        self._K_grid = np.array(Ks)
        self.slip_obs = SlipObserver(lm.dt, p.r)
        self.pitch_kf = PitchKalmanFilter(lm.dt)
        self.a_max_nominal = 2.0  # m/s^2, reference acceleration limit with full grip
        # motion compensation only in the low-grip regime: with the aggressive nominal gains the
        # compensated pitch loop limit-cycled (see README, "What failed")
        self.a_lpf, self.comp_gain, self.comp_mu = 0.1, 1.0, 0.6
        self.a_source = "diff"
        self._A_row = np.asarray(lm.A[2], dtype=np.float64)
        self._B_row = float(lm.B[2, 0])
        self.dob = DisturbanceObserver(p, lm)
        self.log = AdaptiveLog()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Clear observers and the friction estimate."""
        self.slip_obs.reset()
        self.dob.reset()
        self.pitch_kf.reset()
        self._pitch_init = False
        self._v_prev = 0.0
        self._a_lin = 0.0
        self._thd_prev = 0.0
        self._ref_x: float | None = None
        self._ref_v = 0.0
        self.mu_hat = self.MU_MAX
        self._mu_kin = 1.0
        self._no_slip_steps = 0
        self._was_slipping = False
        self._last_tau = 0.0
        self._tau_hist: list[float] = [0.0]
        self._s = np.zeros(4)
        self.log = AdaptiveLog()

    @property
    def slope_hat(self) -> float:
        """Estimated incline [rad], positive = uphill toward +x."""
        f = float(self.dob.d[0])
        return float(np.arcsin(np.clip(-f / (self.m_tot * self.p.g), -1.0, 1.0)))

    def gain(self) -> FloatArray:
        """LQR gain for the current friction estimate."""
        if not self.f.gain_schedule or self.mu_hat >= self.MU_GRID[-1]:
            return self.K_nom[0]
        lm = np.log(max(self.mu_hat, self.MU_GRID[0]))
        return np.array([np.interp(lm, self._log_mu, self._K_grid[:, i]) for i in range(4)])

    def traction_limit(self) -> float:
        """Largest total wheel torque that the estimated friction cone can transmit."""
        if not self.f.traction_control:
            return self.tau_max
        lim = self.margin * self.mu_hat * self.normal * np.cos(self.slope_hat) * self.p.r
        return float(min(self.tau_max, max(lim, 0.02)))

    # --------------------------------------------------------------- observer
    def observe(self, meas: RawMeasurement, est: FloatArray) -> FloatArray:
        """Correct the encoder-based estimate ``[x, th, xd, thd]`` and update mu_hat / disturbance."""
        s = np.array(est, dtype=np.float64)
        if self.f.slip_observer and self.f.pitch_comp:
            # motion-compensated pitch: remove the IMU's own linear acceleration from the
            # accelerometer before using it as a gravity reference
            if not self._pitch_init:
                self.pitch_kf.reset(float(s[1]))
                self._pitch_init = True
            th_prev = float(self.pitch_kf.x[0])
            thdd = (float(s[3]) - self._thd_prev) / self.dt
            self._thd_prev = float(s[3])
            a_imu = self._a_lin + IMU_HEIGHT * thdd * np.cos(th_prev)  # horizontal accel of the IMU point
            a_imu *= self.comp_gain if self.mu_hat < self.comp_mu else 0.0
            c, sn = np.cos(th_prev), np.sin(th_prev)
            acc = meas.accel.copy()
            acc[0] -= c * a_imu
            acc[2] -= sn * a_imu
            th, thd = self.pitch_kf.update(float(meas.gyro[1]), acc)
            s[1], s[3] = th, thd
        if self.f.slip_observer:
            v_body, _ = self.slip_obs.update(meas, float(s[1]), float(s[3]))
            if self.slip_obs.slip:
                s[2] = v_body
            s[0] -= self.slip_obs.offset
            v_now = float(s[2])
            if self.a_source == "model":
                # axle acceleration predicted by the linear model from the state and the applied torque
                a_new = float(self._A_row @ self._s + self._B_row * self._last_tau)
            else:
                a_new = (v_now - self._v_prev) / self.dt
            self._a_lin += self.a_lpf * (a_new - self._a_lin)
            self._v_prev = v_now
            self._update_mu(self.slip_obs.slip)
        slipping = self.f.slip_observer and (
            self.slip_obs.slip or self._no_slip_steps < 50 or self.slip_obs._violations > 0
        )
        sat = abs(self._last_tau) >= 0.98 * self.traction_limit()
        transient = abs(s[3]) > 0.6 or abs(s[1]) > 0.2  # pushes / hard manoeuvres: not a slow disturbance
        self.dob.update(s, freeze=(not self.f.slope_ff) or slipping or sat or transient)
        self._s = s
        lg = self.log
        lg.slip.append(bool(self.slip_obs.slip))
        lg.slip_ratio.append(float(self.slip_obs.slip_ratio))
        lg.mu_hat.append(float(self.mu_hat))
        lg.slope_hat.append(self.slope_hat)
        lg.tau_offset.append(float(self.dob.d[1]))
        return s

    def _update_mu(self, slipping: bool) -> None:
        g = self.p.g
        self._tau_hist.append(abs(self._last_tau))
        if slipping:
            if not self._was_slipping:
                # the largest torque of the last 50 ms broke traction: an upper bound on mu N r
                mu_onset = max(self._tau_hist[-6:]) / (self.normal * self.p.r)
                self.mu_hat = min(self.mu_hat, max(mu_onset, 0.03))
            slip_speed = abs(self.slip_obs.innov)
            if slip_speed > 0.2:
                # sliding: the body's along-slope acceleration is set by kinetic friction (+ gravity)
                a_along = self.slip_obs.a_h - float(self.slip_obs.x[1])
                mu_meas = abs(a_along + g * np.sin(self.slope_hat)) / (g * np.cos(self.slope_hat))
                self._mu_kin += 0.2 * (mu_meas - self._mu_kin)
                self.mu_hat = float(np.clip(min(self.mu_hat, 1.2 * self._mu_kin + 0.02), 0.03, self.MU_MAX))
            self._no_slip_steps = 0
        else:
            self._no_slip_steps += 1
            self._mu_kin = self.mu_hat
            if self._no_slip_steps > 50:  # 0.5 s of good traction: probe for more grip
                self.mu_hat = min(self.MU_MAX, self.mu_hat * (1.0 + self.recover * self.dt))
        self._was_slipping = slipping

    # ------------------------------------------------------------ controller
    def shape_reference(self, ref: Reference) -> Reference:
        """Acceleration-limited tracking of the commanded trajectory (limit scales with mu_hat)."""
        if self._ref_x is None:
            self._ref_x, self._ref_v = ref.x, ref.v
        a_max = min(self.a_max_nominal, 0.35 * self.mu_hat * self.p.g)
        v_des = ref.v + 1.0 * (ref.x - self._ref_x)
        dv = float(np.clip(v_des - self._ref_v, -a_max * self.dt, a_max * self.dt))
        self._ref_v += dv
        self._ref_x += self._ref_v * self.dt
        return Reference(x=self._ref_x, v=self._ref_v)

    def __call__(self, s: FloatArray, ref: Reference) -> float:
        p = self.p
        if self.f.ref_shaping:
            ref = self.shape_reference(ref)
        tau_eq, th_eq = 0.0, 0.0
        if self.f.slope_ff:
            f_hat, tau_off = float(self.dob.d[0]), float(self.dob.d[1])
            tau_tot = -f_hat * p.r
            th_eq = tau_tot / (p.M * p.g * p.l)
            tau_eq = tau_tot - tau_off
        err = s - np.array([ref.x, th_eq, ref.v, 0.0])
        u = tau_eq - float(self.gain() @ err)
        lim = self.traction_limit()
        u = float(np.clip(u, -lim, lim))
        self.log.tau_limit.append(lim)
        self._last_tau = u
        self.dob.set_input(s, u)
        return u

    def compensate_duty(
        self, duty: FloatArray, tau_wheel: FloatArray, wheel_rate: FloatArray, tau_stall: float
    ) -> FloatArray:
        """Motor-driver feed-forward: Coulomb + viscous friction torque, then deadzone inversion."""
        if not self.f.friction_ff:
            return duty
        m = self.motor
        w_eps, tau_eps, duty_eps = 0.5, 0.01, 0.01
        sgn = np.where(np.abs(wheel_rate) > w_eps, np.sign(wheel_rate), np.clip(tau_wheel / tau_eps, -1.0, 1.0))
        out = duty + (m.coulomb * sgn + m.viscous * wheel_rate) / tau_stall
        return np.asarray(out + m.deadzone * np.clip(out / duty_eps, -1.0, 1.0), dtype=np.float64)


__all__ = [
    "GRAVITY",
    "AdaptiveFeatures",
    "AdaptiveLQR",
    "DisturbanceObserver",
    "MotorFrictionParams",
    "SlipObserver",
]

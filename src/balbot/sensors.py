"""Simulated sensors (IMU + wheel encoders) and pitch estimators.

A real balancing robot never measures pitch directly. It has

* a MEMS gyro (rate, with white noise and a slowly varying bias), and
* a MEMS accelerometer (specific force, i.e. gravity *plus* the robot's own
  linear acceleration, with white noise), and
* quadrature encoders on the motor shafts (quantized wheel angle relative to
  the chassis).

Pitch is fused from gyro and accelerometer with a complementary filter or a
2-state Kalman filter (pitch + gyro bias). Axle position/speed come from the
encoders plus the pitch estimate (wheel angle is measured *relative to the
chassis*, so x = r (phi + theta)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class IMUNoise:
    """Noise model; defaults roughly match an MPU-6050 class IMU at 100 Hz."""

    gyro_std: float = 0.005  # rad/s white noise per sample
    gyro_bias: float = 0.02  # rad/s constant bias (≈1.1 deg/s)
    gyro_bias_walk: float = 0.0005  # rad/s per sqrt(s) random walk
    accel_std: float = 0.08  # m/s^2 white noise per sample
    encoder_cpr: int = 1440  # counts per wheel revolution (quantization)

    @staticmethod
    def none() -> IMUNoise:
        """Noise-free, bias-free, unquantized sensors."""
        return IMUNoise(0.0, 0.0, 0.0, 0.0, 0)

    def scaled(self, k: float) -> IMUNoise:
        """Scale every noise/bias magnitude by ``k`` (quantization unchanged)."""
        return IMUNoise(
            self.gyro_std * k,
            self.gyro_bias * k,
            self.gyro_bias_walk * k,
            self.accel_std * k,
            self.encoder_cpr,
        )


@dataclass
class RawMeasurement:
    """One sample of all sensors (body-frame IMU, relative wheel angles)."""

    gyro: np.ndarray  # (3,) rad/s
    accel: np.ndarray  # (3,) m/s^2
    wheel_angle: np.ndarray  # (2,) rad, wheel relative to chassis
    wheel_rate: np.ndarray  # (2,) rad/s


class SensorModel:
    """Corrupts ideal MuJoCo sensor readings with noise, bias and quantization."""

    def __init__(self, noise: IMUNoise, dt: float, rng: np.random.Generator) -> None:
        self.noise = noise
        self.dt = dt
        self.rng = rng
        self.bias = np.array([0.0, noise.gyro_bias, 0.0])
        self._prev_angle: np.ndarray | None = None

    def corrupt(self, ideal: RawMeasurement) -> RawMeasurement:
        """Return a noisy copy of ``ideal``."""
        n = self.noise
        self.bias = self.bias + n.gyro_bias_walk * np.sqrt(self.dt) * self.rng.standard_normal(3)
        gyro = ideal.gyro + self.bias + n.gyro_std * self.rng.standard_normal(3)
        accel = ideal.accel + n.accel_std * self.rng.standard_normal(3)
        ang = ideal.wheel_angle.copy()
        rate = ideal.wheel_rate.copy()
        if n.encoder_cpr > 0:
            q = 2 * np.pi / n.encoder_cpr
            ang = np.round(ang / q) * q
            # speed from differentiated counts, as on a real microcontroller
            rate = ideal.wheel_rate if self._prev_angle is None else (ang - self._prev_angle) / self.dt
            self._prev_angle = ang
        return RawMeasurement(gyro=gyro, accel=accel, wheel_angle=ang, wheel_rate=rate)


GRAVITY = 9.81


def accel_trust(accel: np.ndarray, gate: float | None) -> float:
    """Down-weighting factor in (0, 1] for the accelerometer.

    The accelerometer only measures gravity when the IMU is not accelerating.
    During a push or hard braking |a| departs from g; the measurement is then
    trusted less: w = 1 / (1 + (||a|| - g)^2 / gate^2). ``gate=None`` disables it.
    """
    if gate is None:
        return 1.0
    dev = float(np.linalg.norm(accel)) - GRAVITY
    return 1.0 / (1.0 + (dev / gate) ** 2)


def accel_pitch(accel: np.ndarray) -> float:
    """Pitch from the gravity direction in the body frame (valid when not accelerating)."""
    return float(np.arctan2(-accel[0], accel[2]))


class ComplementaryFilter:
    """theta <- alpha (theta + omega dt) + (1 - alpha) theta_acc."""

    name = "complementary"

    def __init__(self, dt: float, tau: float = 0.5, gate: float | None = 0.5) -> None:
        self.dt = dt
        self.alpha = tau / (tau + dt)
        self.gate = gate
        self.theta = 0.0
        self.rate = 0.0

    def reset(self, theta0: float = 0.0) -> None:
        """Reset the pitch estimate."""
        self.theta = theta0
        self.rate = 0.0

    def update(self, gyro_y: float, accel: np.ndarray) -> tuple[float, float]:
        """Return (pitch, pitch rate) estimates."""
        w = (1 - self.alpha) * accel_trust(accel, self.gate)
        self.theta = (1 - w) * (self.theta + gyro_y * self.dt) + w * accel_pitch(accel)
        self.rate = gyro_y
        return self.theta, self.rate


class PitchKalmanFilter:
    """2-state KF, x = [theta, gyro_bias]; gyro is the input, accel pitch the measurement."""

    name = "kalman"

    def __init__(
        self,
        dt: float,
        q_theta: float = 1e-5,
        q_bias: float = 1e-6,
        r_acc: float = 0.1**2,
        gate: float | None = 0.5,
    ) -> None:
        self.dt = dt
        self.F = np.array([[1.0, -dt], [0.0, 1.0]])
        self.G = np.array([dt, 0.0])
        self.Qn = np.diag([q_theta, q_bias])
        self.Rn = r_acc
        self.gate = gate
        self.reset()

    def reset(self, theta0: float = 0.0) -> None:
        """Reset state and covariance."""
        self.x = np.array([theta0, 0.0])
        self.P = np.diag([0.01, 0.01**2])
        self.rate = 0.0

    def update(self, gyro_y: float, accel: np.ndarray) -> tuple[float, float]:
        """Predict with the gyro, correct with accelerometer pitch."""
        self.x = self.F @ self.x + self.G * gyro_y
        self.P = self.F @ self.P @ self.F.T + self.Qn
        H = np.array([1.0, 0.0])
        y = accel_pitch(accel) - H @ self.x
        S = H @ self.P @ H + self.Rn / accel_trust(accel, self.gate)
        Kk = self.P @ H / S
        self.x = self.x + Kk * y
        self.P = (np.eye(2) - np.outer(Kk, H)) @ self.P
        self.rate = gyro_y - self.x[1]
        return float(self.x[0]), float(self.rate)


EstimatorKind = Literal["ideal", "complementary", "kalman"]


class StateEstimator:
    """Builds the planar state [x, theta, x_dot, theta_dot] from raw sensors."""

    def __init__(self, kind: EstimatorKind, dt: float, wheel_radius: float, gate: float | None = 0.5) -> None:
        self.kind = kind
        self.r = wheel_radius
        self.filter: ComplementaryFilter | PitchKalmanFilter | None
        if kind == "complementary":
            self.filter = ComplementaryFilter(dt, gate=gate)
        elif kind == "kalman":
            self.filter = PitchKalmanFilter(dt, gate=gate)
        else:
            self.filter = None

    def reset(self, theta0: float = 0.0) -> None:
        """Reset the pitch filter."""
        if self.filter is not None:
            self.filter.reset(theta0)

    def estimate(self, meas: RawMeasurement, true_theta: float, true_rate: float) -> np.ndarray:
        """Return the planar state estimate.

        For ``kind == "ideal"`` the true pitch/rate are used (perfect sensing).
        """
        if self.filter is None:
            th, thd = true_theta, true_rate
        else:
            th, thd = self.filter.update(float(meas.gyro[1]), meas.accel)
        phi = float(np.mean(meas.wheel_angle))
        phid = float(np.mean(meas.wheel_rate))
        return np.array([self.r * (phi + th), th, self.r * (phid + thd), thd])

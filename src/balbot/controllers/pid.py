"""Cascaded PID: outer PI velocity loop -> pitch set-point -> inner PID pitch loop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from balbot.controllers.base import Reference


@dataclass
class PIDGains:
    """Gains for the cascade (units: N m / rad, N m / (rad s), rad / (m/s), ...)."""

    kp: float = 9.0
    ki: float = 0.0
    kd: float = 0.9
    kp_v: float = 0.12
    ki_v: float = 0.03
    kp_x: float = 0.0  # optional position term in the outer loop (station keeping)
    theta_ref_max: float = 0.15  # rad, outer-loop lean limit
    i_max: float = 0.5  # anti-windup clamp on the inner integrator [rad s]


class PIDController:
    """Classic two-loop balancing controller.

    * inner loop  tau = kp e + ki int(e) + kd d(theta)/dt,   e = theta - theta_ref
      (derivative on measurement, i.e. on the gyro rate, to avoid kick)
    * outer loop  theta_ref = kp_v (v_ref - v) + ki_v int(v_ref - v)

    Leaning forward (theta_ref > 0) produces forward acceleration, so a
    positive speed error asks for a forward lean.
    """

    name = "PID"

    def __init__(self, dt: float, tau_max: float, gains: PIDGains | None = None) -> None:
        self.dt = dt
        self.tau_max = tau_max
        self.g = gains or PIDGains()
        self.reset()

    def reset(self) -> None:
        """Zero integrators."""
        self.i_theta = 0.0
        self.i_v = 0.0

    def __call__(self, s: np.ndarray, ref: Reference) -> float:
        g = self.g
        x, th, v, thd = (float(c) for c in s)
        ev = (ref.v - v) + g.kp_x * (ref.x - x)
        theta_ref_unsat = g.kp_v * ev + g.ki_v * self.i_v
        theta_ref = float(np.clip(theta_ref_unsat, -g.theta_ref_max, g.theta_ref_max))
        if theta_ref == theta_ref_unsat:  # conditional integration anti-windup
            self.i_v += ev * self.dt
        e = th - theta_ref
        u_unsat = g.kp * e + g.ki * self.i_theta + g.kd * thd
        u = float(np.clip(u_unsat, -self.tau_max, self.tau_max))
        if u == u_unsat:
            self.i_theta = float(np.clip(self.i_theta + e * self.dt, -g.i_max, g.i_max))
        return u

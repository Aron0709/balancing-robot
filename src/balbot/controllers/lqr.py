"""Discrete-time infinite-horizon LQR."""

from __future__ import annotations

import numpy as np
import scipy.linalg

from balbot.controllers.base import Reference
from balbot.dynamics import LinearModel

# Bryson-style weights: 1 / (max acceptable deviation)^2
DEFAULT_Q = np.diag([1 / 0.25**2, 1 / 0.05**2, 1 / 0.5**2, 1 / 1.0**2])
DEFAULT_R = np.array([[1 / 1.6**2]])


def dlqr(Ad: np.ndarray, Bd: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve the discrete algebraic Riccati equation; return (K, P) with u = -K x."""
    P = scipy.linalg.solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K, P


class LQRController:
    """u = -K (s - s_ref), clipped to the actuator limit."""

    name = "LQR"

    def __init__(
        self,
        lm: LinearModel,
        tau_max: float,
        Q: np.ndarray | None = None,
        R: np.ndarray | None = None,
    ) -> None:
        self.dt = lm.dt
        self.Q = DEFAULT_Q if Q is None else Q
        self.R = DEFAULT_R if R is None else R
        self.K, self.P = dlqr(lm.Ad, lm.Bd, self.Q, self.R)
        self.tau_max = tau_max
        self.closed_loop_poles = np.linalg.eigvals(lm.Ad - lm.Bd @ self.K)

    def reset(self) -> None:
        """LQR is stateless."""

    def __call__(self, s: np.ndarray, ref: Reference) -> float:
        err = s - np.array([ref.x, 0.0, ref.v, 0.0])
        u = float(-(self.K @ err)[0])
        return float(np.clip(u, -self.tau_max, self.tau_max))

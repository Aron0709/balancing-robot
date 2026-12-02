"""Analytic linearized model of the wheeled inverted pendulum (WIP).

State  s = [x, theta, x_dot, theta_dot]
  x      axle position along the floor [m]
  theta  chassis pitch, positive = leaning forward (+x) [rad]
Input  u = tau, the *sum* of both wheel motor torques [N m]

Derivation (Lagrange, see README for the full write-up)::

    a = M + m_w + I_w / r^2        (effective translational mass)
    b = M l                         (coupling)
    c = I_b + M l^2                 (body pitch inertia about the axle)

    [a        b cos(th)] [x_dd ]   [ M l sin(th) th_d^2 + tau_eff / r ]
    [b cos(th)   c     ] [th_dd] = [ M g l sin(th)      - tau_eff     ]

with tau_eff = tau - d (x_d / r - th_d) (viscous gearbox damping acting on
the wheel-relative-to-body angle). Linearizing about th = 0, th_d = 0 gives
E q_dd = K q + F q_d + G tau, which is solved for q_dd below.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.signal

from balbot.model import RobotParams

NX = 4
NU = 1


@dataclass(frozen=True)
class LinearModel:
    """Continuous (A, B) and ZOH-discretized (Ad, Bd) linear models."""

    A: np.ndarray
    B: np.ndarray
    Ad: np.ndarray
    Bd: np.ndarray
    dt: float

    @property
    def open_loop_poles(self) -> np.ndarray:
        """Continuous-time eigenvalues of A."""
        return np.sort_complex(np.linalg.eigvals(self.A))


def continuous_ab(p: RobotParams, back_emf: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time linearization about the upright equilibrium.

    By default the input is the *torque* the motor driver produces after
    back-EMF compensation, so only gearbox damping ``d`` appears. With
    ``back_emf=True`` the motor's speed-dependent torque loss is included as
    extra damping (the raw plant seen from a constant-voltage input).
    """
    d = p.d + (p.k_emf if back_emf else 0.0)
    a = p.M + p.m_w + p.I_w / p.r**2
    b = p.M * p.l
    c = p.I_b + p.M * p.l**2
    E = np.array([[a, b], [b, c]])
    # generalized forces, linear part: K q + F q_dot + G tau
    K = np.array([[0.0, 0.0], [0.0, p.M * p.g * p.l]])
    F = np.array(
        [
            [-d / p.r**2, d / p.r],
            [d / p.r, -d],
        ]
    )
    G = np.array([[1.0 / p.r], [-1.0]])
    Einv = np.linalg.inv(E)
    A = np.zeros((NX, NX))
    A[0:2, 2:4] = np.eye(2)
    A[2:4, 0:2] = Einv @ K
    A[2:4, 2:4] = Einv @ F
    B = np.zeros((NX, NU))
    B[2:4, :] = Einv @ G
    return A, B


def discretize(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order-hold discretization via the matrix exponential."""
    n, m = B.shape
    blk = np.zeros((n + m, n + m))
    blk[:n, :n] = A
    blk[:n, n:] = B
    e = scipy.linalg.expm(blk * dt)
    return e[:n, :n], e[:n, n:]


def linear_model(p: RobotParams, dt: float) -> LinearModel:
    """Build the analytic linear model, discretized at the control period ``dt``."""
    A, B = continuous_ab(p)
    Ad, Bd = discretize(A, B, dt)
    return LinearModel(A=A, B=B, Ad=Ad, Bd=Bd, dt=dt)


def nonlinear_rhs(p: RobotParams, s: np.ndarray, tau: float) -> np.ndarray:
    """Full nonlinear planar WIP dynamics s_dot = f(s, tau) (for tests/analysis)."""
    _, th, xd, thd = s
    a = p.M + p.m_w + p.I_w / p.r**2
    b = p.M * p.l
    c = p.I_b + p.M * p.l**2
    tau_eff = tau - p.d * (xd / p.r - thd)
    E = np.array([[a, b * np.cos(th)], [b * np.cos(th), c]])
    rhs = np.array(
        [
            p.M * p.l * np.sin(th) * thd**2 + tau_eff / p.r,
            p.M * p.g * p.l * np.sin(th) - tau_eff,
        ]
    )
    qdd = np.linalg.solve(E, rhs)
    return np.array([xd, thd, qdd[0], qdd[1]])


__all__ = ["LinearModel", "continuous_ab", "discretize", "linear_model", "nonlinear_rhs", "scipy"]

"""Numerical linearization of the full 3-D MuJoCo model with ``mjd_transitionFD``.

MuJoCo linearizes the *whole* contact-rich simulator (free-floating chassis,
two wheel hinges, soft frictional contacts) around a state. We project that
16-dimensional tangent-space model onto the 4-state planar WIP coordinates to
check the hand derivation in :mod:`balbot.dynamics`.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from balbot.model import WHEEL_RADIUS

# indices in the free-joint + 2 hinges tangent space (nv = 8)
IX, IZ, IPITCH, IWL, IWR = 0, 2, 4, 6, 7


@dataclass(frozen=True)
class FDLinearization:
    """Discrete-time A, B from MuJoCo, reduced to the planar 4-state model."""

    A_full: np.ndarray
    B_full: np.ndarray
    Ad: np.ndarray
    Bd: np.ndarray
    dt: float


def settle(model: mujoco.MjModel, data: mujoco.MjData, steps: int = 500) -> None:
    """Let the upright robot settle onto the floor (contact penetration)."""
    mujoco.mj_resetData(model, data)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _maps(nv: int, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Embedding T (reduced -> full tangent) and projection P (full -> reduced)."""
    T = np.zeros((2 * nv, 4))
    for off, (ix, ith) in ((0, (0, 1)), (nv, (2, 3))):
        # x: chassis translation + wheel spin x / r (relative to chassis)
        T[off + IX, ix] = 1.0
        T[off + IWL, ix] = 1.0 / r
        T[off + IWR, ix] = 1.0 / r
        # theta: chassis pitch, wheels counter-rotate relative to the chassis so
        # that the contact point does not slide
        T[off + IPITCH, ith] = 1.0
        T[off + IWL, ith] = -1.0
        T[off + IWR, ith] = -1.0
    P = np.zeros((4, 2 * nv))
    P[0, IX] = P[1, IPITCH] = 1.0
    P[2, nv + IX] = P[3, nv + IPITCH] = 1.0
    return T, P


def fd_linearize(model: mujoco.MjModel, n_substeps: int = 1, eps: float = 1e-6) -> FDLinearization:
    """Linearize the simulator about the settled upright pose.

    ``n_substeps`` composes several physics steps so the result can be
    compared with a model discretized at a longer control period.
    """
    data = mujoco.MjData(model)
    settle(model, data)
    nv, nu = model.nv, model.nu
    A = np.zeros((2 * nv, 2 * nv))
    B = np.zeros((2 * nv, nu))
    mujoco.mjd_transitionFD(model, data, eps, True, A, B, None, None)
    Ak = np.eye(2 * nv)
    Bk = np.zeros((2 * nv, nu))
    for _ in range(n_substeps):
        Bk = A @ Bk + B
        Ak = A @ Ak
    T, P = _maps(nv, WHEEL_RADIUS)
    # ctrl is normalized voltage; per-wheel torque per unit ctrl is gainprm[0].
    # Split the total torque evenly between the two motors.
    split = np.array([[0.5], [0.5]]) / model.actuator_gainprm[0, 0]
    Ad = P @ Ak @ T
    Bd = P @ Bk @ split
    return FDLinearization(A_full=A, B_full=B, Ad=Ad, Bd=Bd, dt=model.opt.timestep * n_substeps)


def discrete_to_continuous_poles(Ad: np.ndarray, dt: float) -> np.ndarray:
    """Map discrete eigenvalues z to continuous s = log(z) / dt."""
    z = np.linalg.eigvals(Ad).astype(complex)
    return np.sort_complex(np.log(z) / dt)

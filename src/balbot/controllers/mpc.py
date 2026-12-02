"""Linear MPC with actuator-torque constraints.

Two interchangeable back-ends solve the same QP:

* ``"osqp"``  -- condensed QP built by hand (dense H, f) and solved with OSQP
  directly. Only the linear term changes between steps, so the KKT matrix is
  factorized once and every step is a warm-started solve.
* ``"cvxpy"`` -- the sparse (non-condensed) formulation written in CVXPY with
  ``Parameter`` objects (DPP), also solved by OSQP. Easier to read/extend,
  slower because of CVXPY's per-call canonicalization overhead.

Cost: sum_k (s_k - r_k)' Q (s_k - r_k) + R u_k^2  +  (s_N - r_N)' P (s_N - r_N)
with P the LQR Riccati solution (so the unconstrained MPC equals LQR) and
subject to

* the driver current limit          |u_k| <= tau_max, and optionally
* the battery-voltage limit of a DC motor with back-EMF constant k:
  |u_k + k w_k| <= tau_max, where w_k = x_dot_k / r - theta_dot_k is the
  predicted wheel speed relative to the chassis. This is a *state-dependent*
  input constraint: the faster the wheels spin, the less torque is left in
  the direction of motion. An LQR can only clip; the MPC plans around it.
* an optional *soft* lean limit |theta_k| <= theta_max + e_k, e_k >= 0 with an
  exact-penalty (L1 + L2) cost on the slack e. LQR has no way to express this
  except by globally detuning its weights.
"""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
import osqp
import scipy.sparse as sp

from balbot.controllers.base import Reference
from balbot.controllers.lqr import DEFAULT_Q, DEFAULT_R, dlqr
from balbot.dynamics import LinearModel


class MPCController:
    """Receding-horizon controller; ``solve_times`` records wall time per step [s]."""

    name = "MPC"

    def __init__(
        self,
        lm: LinearModel,
        tau_max: float,
        horizon: int = 30,
        Q: np.ndarray | None = None,
        R: np.ndarray | None = None,
        backend: Literal["osqp", "cvxpy"] = "osqp",
        k_emf: float | None = None,
        wheel_radius: float = 0.05,
        theta_max: float | None = None,
        slack_weight: tuple[float, float] = (2e2, 2e3),
        max_iter: int = 500,
    ) -> None:
        self.dt = lm.dt
        self.N = horizon
        self.tau_max = tau_max
        self.Q = DEFAULT_Q if Q is None else Q
        self.R = DEFAULT_R if R is None else R
        self.Ad, self.Bd = lm.Ad, lm.Bd
        _, self.P = dlqr(self.Ad, self.Bd, self.Q, self.R)
        self.backend = backend
        self.k_emf = k_emf
        self.theta_max = theta_max
        self.slack_weight = slack_weight
        self.c_w = np.array([0.0, 0.0, 1.0 / wheel_radius, -1.0])  # wheel speed rel. chassis
        self.solve_times: list[float] = []
        self.iters: list[int] = []  # OSQP ADMM iterations per solve (load-independent cost)
        self.n_fail = 0
        self.n_maxiter = 0
        self.max_iter = max_iter
        if backend == "osqp":
            self._setup_condensed()
        else:
            self._setup_cvxpy()

    # ------------------------------------------------------------------ osqp
    def _setup_condensed(self) -> None:
        n, N = 4, self.N
        A, B = self.Ad, self.Bd
        Sx = np.zeros((n * N, n))
        Su = np.zeros((n * N, N))
        Ak = np.eye(n)
        for k in range(N):
            Ak = A @ Ak
            Sx[k * n : (k + 1) * n] = Ak
            for j in range(k + 1):
                Su[k * n : (k + 1) * n, j] = (np.linalg.matrix_power(A, k - j) @ B)[:, 0]
        Qbar = np.kron(np.eye(N), self.Q)
        Qbar[-n:, -n:] = self.P
        Rbar = np.kron(np.eye(N), self.R)
        H = Su.T @ Qbar @ Su + Rbar
        H = 0.5 * (H + H.T)
        self._Sx, self._Su, self._Qbar = Sx, Su, Qbar
        self._F = Su.T @ Qbar  # f = F (Sx s0 - r)
        nz = N if self.theta_max is None else 2 * N  # decision vector [U; slack]
        rows: list[np.ndarray] = [np.eye(N, nz)]
        if self.k_emf is not None:
            # w_k = c' s_k ; s_0 given, s_k = Sx[k-1] s0 + Su[k-1] U for k >= 1
            Cw = np.zeros((N, N))
            self._cw_sx = np.zeros((N, n))
            self._cw_sx[0] = self.c_w
            for k in range(1, N):
                Cw[k] = self.c_w @ Su[(k - 1) * n : k * n]
                self._cw_sx[k] = self.c_w @ Sx[(k - 1) * n : k * n]
            rows.append(np.hstack([np.eye(N) + self.k_emf * Cw, np.zeros((N, nz - N))]))
        Hz = H
        if self.theta_max is not None:
            S_th = Su[1::n]  # predicted theta_{k+1} rows
            self._sx_th = Sx[1::n]
            rows.append(np.hstack([S_th, -np.eye(N)]))  # theta - e <= theta_max
            rows.append(np.hstack([S_th, np.eye(N)]))  # theta + e >= -theta_max
            rows.append(np.hstack([np.zeros((N, N)), np.eye(N)]))  # e >= 0
            Hz = np.block([[H, np.zeros((N, N))], [np.zeros((N, N)), self.slack_weight[1] * np.eye(N)]])
        Acon = np.vstack(rows)
        self._nz = nz
        self._ncon = Acon.shape[0]
        lo, hi = self._bounds(np.zeros(n))
        self._solver = osqp.OSQP()
        self._solver.setup(
            P=sp.csc_matrix(np.triu(Hz)),
            q=np.zeros(nz),
            A=sp.csc_matrix(Acon),
            l=lo,
            u=hi,
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-4,
            polish=False,
            warm_starting=True,
            # hard iteration cap = bounded worst-case latency; the (slightly
            # sub-optimal) ADMM iterate is still used when the cap is hit
            max_iter=self.max_iter,
        )
        self._u_prev = np.zeros(N)

    def _bounds(self, s0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        N, tm = self.N, self.tau_max
        lo, hi = [-tm * np.ones(N)], [tm * np.ones(N)]
        if self.k_emf is not None:
            off = self.k_emf * (self._cw_sx @ s0)
            lo.append(-tm - off)
            hi.append(tm - off)
        if self.theta_max is not None:
            th = self._sx_th @ s0
            inf = np.inf * np.ones(N)
            lo += [-inf, -self.theta_max - th, np.zeros(N)]
            hi += [self.theta_max - th, inf, inf]
        return np.concatenate(lo), np.concatenate(hi)

    def _solve_condensed(self, s0: np.ndarray, rtraj: np.ndarray) -> float:
        q = self._F @ (self._Sx @ s0 - rtraj.reshape(-1))
        if self.theta_max is not None:
            q = np.r_[q, self.slack_weight[0] * np.ones(self.N)]
        lo, hi = self._bounds(s0)
        self._solver.update(q=q, l=lo, u=hi)
        # shifted previous solution as warm start
        self._solver.warm_start(x=np.r_[self._u_prev[1:], self._u_prev[-1], np.zeros(self._nz - self.N)])
        res = self._solver.solve(raise_error=False)
        u = None if res.x is None else res.x[: self.N]
        self.iters.append(int(res.info.iter))
        status = str(res.info.status).lower()
        if "max" in status and "iter" in status:
            self.n_maxiter += 1
        elif "infeasible" in status or "non_cvx" in status or "nonconvex" in status:
            u = None
        if u is None or not np.all(np.isfinite(u)):
            self.n_fail += 1
            # infeasible/failed: fall back to clipped first move of last plan
            return float(np.clip(self._u_prev[1], -self.tau_max, self.tau_max))
        self._u_prev = np.asarray(u)
        return float(u[0])

    # ----------------------------------------------------------------- cvxpy
    def _setup_cvxpy(self) -> None:
        import cvxpy as cp

        n, N = 4, self.N
        self._x = cp.Variable((n, N + 1))
        self._u = cp.Variable((1, N))
        self._s0 = cp.Parameter(n)
        self._r = cp.Parameter((n, N + 1))
        cost = 0
        cons = [self._x[:, 0] == self._s0]
        Ls = np.linalg.cholesky(self.Q)
        Lp = np.linalg.cholesky(self.P)
        for k in range(N):
            cost += cp.sum_squares(Ls.T @ (self._x[:, k + 1] - self._r[:, k + 1])) if k < N - 1 else 0
            cost += float(self.R[0, 0]) * cp.square(self._u[0, k])
            cons += [self._x[:, k + 1] == self.Ad @ self._x[:, k] + self.Bd @ self._u[:, k]]
        cost += cp.sum_squares(Lp.T @ (self._x[:, N] - self._r[:, N]))
        cons += [cp.abs(self._u) <= self.tau_max]
        if self.k_emf is not None:
            w = self.c_w @ self._x[:, :N]
            cons += [cp.abs(self._u[0, :] + self.k_emf * w) <= self.tau_max]
        if self.theta_max is not None:
            e = cp.Variable(N, nonneg=True)
            cons += [cp.abs(self._x[1, 1:]) <= self.theta_max + e]
            cost += self.slack_weight[0] * cp.sum(e) + 0.5 * self.slack_weight[1] * cp.sum_squares(e)
        self._prob = cp.Problem(cp.Minimize(cost), cons)

    def _solve_cvxpy(self, s0: np.ndarray, rtraj: np.ndarray) -> float:
        import cvxpy as cp

        self._s0.value = s0
        self._r.value = np.c_[s0 * 0, rtraj.T]
        self._prob.solve(solver=cp.OSQP, warm_start=True, eps_abs=1e-5, eps_rel=1e-5)
        if self._u.value is None:
            return 0.0
        return float(self._u.value[0, 0])

    # -------------------------------------------------------------- interface
    def reset(self) -> None:
        """Forget warm starts and timing statistics."""
        self.solve_times = []
        self.iters = []
        self.n_fail = 0
        self.n_maxiter = 0
        if self.backend == "osqp":
            self._u_prev = np.zeros(self.N)

    def reference_trajectory(self, ref: Reference) -> np.ndarray:
        """(N, 4) reference: position advances at the commanded speed."""
        k = np.arange(1, self.N + 1)
        r = np.zeros((self.N, 4))
        r[:, 0] = ref.x + ref.v * self.dt * k
        r[:, 2] = ref.v
        return r

    def __call__(self, s: np.ndarray, ref: Reference) -> float:
        rtraj = self.reference_trajectory(ref)
        t0 = time.perf_counter()
        if self.backend == "osqp":
            u = self._solve_condensed(np.asarray(s, float), rtraj)
        else:
            u = self._solve_cvxpy(np.asarray(s, float), rtraj)
        self.solve_times.append(time.perf_counter() - t0)
        return float(np.clip(u, -self.tau_max, self.tau_max))

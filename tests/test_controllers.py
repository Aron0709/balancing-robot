import numpy as np
import pytest

from balbot.controllers import LQRController, MPCController, Reference
from balbot.sim import Push, Simulator, make_controller, nominal_design


@pytest.fixture(scope="module")
def design():
    return nominal_design()


def test_lqr_closed_loop_stable(design):
    p, lm = design
    c = LQRController(lm, p.tau_max)
    assert np.all(np.abs(c.closed_loop_poles) < 1.0)


def test_unconstrained_mpc_equals_lqr(design):
    """With the DARE terminal cost and inactive constraints, MPC == LQR."""
    p, lm = design
    lqr = LQRController(lm, p.tau_max)
    mpc = MPCController(lm, p.tau_max, horizon=20)
    for s in ([0, 0.01, 0, 0], [0.05, -0.02, 0.1, 0.05]):
        s = np.array(s, float)
        assert mpc(s, Reference()) == pytest.approx(lqr(s, Reference()), abs=2e-3)


def test_cvxpy_and_osqp_backends_agree(design):
    p, lm = design
    a = MPCController(lm, p.tau_max, horizon=15, k_emf=p.k_emf)
    b = MPCController(lm, p.tau_max, horizon=15, k_emf=p.k_emf, backend="cvxpy")
    s = np.array([0.0, 0.15, 0.3, 0.0])
    assert a(s, Reference()) == pytest.approx(b(s, Reference()), abs=1e-2)


def test_mpc_respects_torque_limit(design):
    p, lm = design
    mpc = MPCController(lm, p.tau_max, horizon=20, k_emf=p.k_emf)
    u = mpc(np.array([0.0, 0.4, 0.0, 0.0]), Reference())
    assert abs(u) <= p.tau_max + 1e-6


@pytest.mark.parametrize("name", ["PID", "LQR", "MPC"])
def test_balances_and_recovers_small_push(design, name):
    p, lm = design
    sim = Simulator(make_controller(name, p, lm), initial_pitch=0.08)
    r = sim.run(3.0, pushes=[Push(1.0, 0.4)])
    assert not r.fell
    assert abs(r.state[-1, 1]) < 0.05


def test_huge_push_topples_robot(design):
    p, lm = design
    r = Simulator(make_controller("LQR", p, lm)).run(3.0, pushes=[Push(0.5, 4.0)])
    assert r.fell


def test_mpc_lean_limit(design):
    p, lm = design

    def v(t: float) -> float:
        return 0.8 if t > 0.2 else 0.0

    lqr = Simulator(make_controller("LQR", p, lm)).run(2.0, v_ref=v)
    mpc = Simulator(make_controller("MPC", p, lm, theta_max=0.12)).run(2.0, v_ref=v)
    assert mpc.max_abs_pitch < 0.14 < lqr.max_abs_pitch

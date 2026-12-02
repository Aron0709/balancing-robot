import numpy as np

from balbot.dynamics import continuous_ab, discretize, linear_model, nonlinear_rhs
from balbot.linearize import discrete_to_continuous_poles, fd_linearize
from balbot.model import load_model, params_from_model


def test_params_physical():
    p = params_from_model(load_model())
    assert 1.0 < p.M < 2.0
    assert 0.05 < p.l < 0.2
    assert p.tau_max == 1.6


def test_one_unstable_pole():
    p = params_from_model(load_model())
    poles = linear_model(p, 0.01).open_loop_poles
    assert np.sum(poles.real > 1e-6) == 1


def test_linear_matches_nonlinear_jacobian():
    p = params_from_model(load_model())
    A, B = continuous_ab(p)
    eps = 1e-6
    J = np.zeros((4, 4))
    for i in range(4):
        e = np.zeros(4)
        e[i] = eps
        J[:, i] = (nonlinear_rhs(p, e, 0.0) - nonlinear_rhs(p, -e, 0.0)) / (2 * eps)
    Jb = (nonlinear_rhs(p, np.zeros(4), eps) - nonlinear_rhs(p, np.zeros(4), -eps)) / (2 * eps)
    np.testing.assert_allclose(J, A, atol=1e-6)
    np.testing.assert_allclose(Jb, B[:, 0], atol=1e-6)


def test_hand_derivation_matches_mujoco_fd():
    """The hand-derived model must agree with mjd_transitionFD on the full 3-D sim."""
    model = load_model()
    p = params_from_model(model)
    fd = fd_linearize(model, n_substeps=5)
    A, B = continuous_ab(p, back_emf=True)
    Ad, Bd = discretize(A, B, 0.01)
    s_an = np.sort(np.linalg.eigvals(A).real)
    s_fd = np.sort(discrete_to_continuous_poles(fd.Ad, 0.01).real)
    assert abs(s_an[-1] - s_fd[-1]) / s_an[-1] < 0.01  # unstable pole within 1 %
    assert np.max(np.abs(Ad - fd.Ad)) < 0.02
    assert np.linalg.norm(Bd[2:] - fd.Bd[2:]) / np.linalg.norm(Bd[2:]) < 0.03

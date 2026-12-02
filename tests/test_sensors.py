import numpy as np

from balbot.sensors import ComplementaryFilter, IMUNoise, PitchKalmanFilter, accel_pitch
from balbot.sim import Simulator, make_controller, nominal_design


def _accel(theta: float) -> np.ndarray:
    return np.array([-9.81 * np.sin(theta), 0.0, 9.81 * np.cos(theta)])


def test_accel_pitch_sign_convention():
    assert abs(accel_pitch(_accel(0.1)) - 0.1) < 1e-12


def test_mujoco_accelerometer_matches_convention():
    """Static robot tilted forward by 0.1 rad: the MuJoCo accelerometer must read +0.1."""
    import mujoco

    p, lm = nominal_design()
    sim = Simulator(make_controller("LQR", p, lm), initial_pitch=0.1)
    sim.reset()
    m, d = sim.model, sim.data
    d.qpos[2] = 0.5  # lift off the floor: no contact forces
    mujoco.mj_forward(m, d)
    d.qacc[:] = 0.0  # held static -> accelerometer sees only gravity
    mujoco.mj_rnePostConstraint(m, d)
    mujoco.mj_sensorAcc(m, d)
    assert abs(accel_pitch(sim._ideal_measurement().accel) - 0.1) < 1e-6


def test_kalman_removes_gyro_bias_cf_does_not():
    dt, bias, theta = 0.01, 0.02, 0.05
    kf, cf = PitchKalmanFilter(dt), ComplementaryFilter(dt)
    kf.reset(theta)
    cf.reset(theta)
    for _ in range(3000):
        kf.update(bias, _accel(theta))
        cf.update(bias, _accel(theta))
    assert abs(kf.x[1] - bias) < 2e-3
    assert abs(kf.x[0] - theta) < 1e-3
    assert abs(cf.theta - theta) > 5e-3  # CF keeps a bias-induced offset


def test_balances_with_noisy_imu():
    p, lm = nominal_design()
    r = Simulator(make_controller("LQR", p, lm), estimator="kalman", noise=IMUNoise(), seed=3).run(4.0)
    assert not r.fell
    assert np.sqrt(np.mean((r.est[100:, 1] - r.state[100:, 1]) ** 2)) < np.deg2rad(1.0)

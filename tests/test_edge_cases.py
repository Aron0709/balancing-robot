"""Fast tests for the ice / slope / motor-friction edge cases (each sim is a few seconds of sim time)."""

import numpy as np
import pytest

from balbot.controllers import AdaptiveFeatures, AdaptiveLQR, LQRController, Reference
from balbot.controllers.adaptive import SlipObserver
from balbot.edge_experiments import drive_and_stop, make
from balbot.model import SceneOptions
from balbot.sensors import IMUNoise, RawMeasurement
from balbot.sim import Simulator, nominal_design
from balbot.traction import identify_motor_friction, motor_friction_scene


@pytest.fixture(scope="module")
def design():
    return nominal_design()


def test_friction_map_applies_patch_to_wheels():
    sc = SceneOptions(ice_patches=((-1.0, 1.0, 0.07),))
    assert sc.friction_at(0.0) == 0.07 and sc.friction_at(2.0) == 1.0
    sim = Simulator(make("LQR"), sc)
    sim.reset()
    for g in sim.wheel_geoms:
        assert sim.model.geom_friction[g, 0] == pytest.approx(0.07)


def test_robot_starts_resting_on_slope():
    sim = Simulator(make("LQR"), SceneOptions(slope_deg=12.0))
    r = sim.run(0.5)
    assert not r.fell
    assert abs(r.state[0, 0]) < 1e-3  # slope coordinate starts at 0
    # wheel centre stays one radius above the inclined plane
    n = sim.slope_n
    assert float(sim.data.xpos[sim.wheel_bodies[0]] @ n) == pytest.approx(sim.r, abs=2e-3)


def test_deadzone_plant():
    sim = Simulator(make("LQR"), SceneOptions(motor_deadzone=0.1))
    out = sim.plant_duty(np.array([0.05, -0.3]))
    assert out == pytest.approx([0.0, -0.2])


def _meas(wheel_rate: float, accel_x: float = 0.0) -> RawMeasurement:
    return RawMeasurement(
        gyro=np.zeros(3),
        accel=np.array([accel_x, 0.0, 9.81]),
        wheel_angle=np.zeros(2),
        wheel_rate=np.array([wheel_rate, wheel_rate]),
    )


def test_slip_observer_flags_spinning_wheel_not_consistent_motion():
    obs = SlipObserver(0.01, 0.05)
    for _ in range(100):  # standing still, consistent
        obs.update(_meas(0.0), 0.0, 0.0)
    assert not obs.slip
    for _ in range(10):  # wheels spin at 10 rad/s (0.5 m/s) but the IMU feels no acceleration
        v_body, v_enc = obs.update(_meas(10.0), 0.0, 0.0)
    assert obs.slip
    assert abs(v_body) < 0.05 and v_enc == pytest.approx(0.5)
    assert obs.slip_ratio > 0.8


def test_single_outlier_is_not_slip():
    obs = SlipObserver(0.01, 0.05)
    for _ in range(50):
        obs.update(_meas(0.0), 0.0, 0.0)
    obs.update(_meas(10.0), 0.0, 0.0)
    assert not obs.slip


def test_adaptive_without_features_equals_lqr(design):
    p, lm = design
    off = AdaptiveFeatures(
        slip_observer=False, ref_shaping=False, traction_control=False, gain_schedule=False, slope_ff=False
    )
    a, b = AdaptiveLQR(p, lm, features=off), LQRController(lm, p.tau_max)
    for s in ([0, 0.01, 0, 0], [0.05, -0.02, 0.1, 0.05]):
        s = np.array(s, float)
        assert a(s, Reference()) == pytest.approx(b(s, Reference()), abs=1e-9)


def test_slope_estimate_and_position_hold():
    c = make("Adaptive")
    sim = Simulator(c, SceneOptions(slope_deg=8.0), "kalman", IMUNoise(), seed=0, imu_lpf=True)
    r = sim.run(8.0)
    assert not r.fell
    assert np.rad2deg(c.slope_hat) == pytest.approx(8.0, abs=1.5)
    assert abs(r.state[-1, 0]) < 0.08
    base = Simulator(make("LQR"), SceneOptions(slope_deg=8.0), "kalman", IMUNoise(), seed=0, imu_lpf=True).run(8.0)
    assert base.state[-1, 0] < -0.3  # the plain LQR settles well downhill


def test_motor_friction_identification():
    sc = motor_friction_scene(1.0)
    ident, _ = identify_motor_friction(sc)
    tau_stall = 0.8
    assert ident.viscous == pytest.approx(sc.motor_viscous, rel=0.05)
    # deadzone and Coulomb friction are identified as one breakaway torque
    assert ident.coulomb == pytest.approx(sc.motor_coulomb + tau_stall * sc.motor_deadzone, rel=0.05)


def test_friction_feedforward_kills_limit_cycle():
    sc = motor_friction_scene(1.0)
    ident, _ = identify_motor_friction(sc)
    ptp = {}
    for name in ("LQR", "LQR + friction FF"):
        r = Simulator(make(name, motor=ident), sc, "kalman", IMUNoise(), seed=1, initial_pitch=0.03).run(8.0)
        w = r.t > 4.0
        ptp[name] = np.ptp(r.state[w, 0])
    assert ptp["LQR"] > 0.08
    assert ptp["LQR + friction FF"] < 0.5 * ptp["LQR"]


def test_ice_patch_baseline_falls_adaptive_survives():
    sc = SceneOptions(ice_patches=((0.3, 4.0, 0.1),))
    res = {}
    for name in ("LQR", "Adaptive"):
        sim = Simulator(make(name), sc, "kalman", IMUNoise(), seed=0, imu_lpf=True)
        res[name] = sim.run(6.0, v_ref=drive_and_stop)
    assert res["LQR"].fell
    assert not res["Adaptive"].fell
    assert abs(res["Adaptive"].state[-1, 0] - res["Adaptive"].x_ref[-1]) < 0.15

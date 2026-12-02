from balbot.interactive import control_step
from balbot.sim import Simulator, make_controller, nominal_design


def test_live_demo_control_step_balances_headless():
    p, lm = nominal_design()
    sim = Simulator(make_controller("LQR", p, lm), initial_pitch=0.05)
    sim.reset()
    cmd = {"v": 0.3, "w": 0.2, "push_until": -1.0}
    x_ref = 0.0
    for _ in range(200):
        x_ref = control_step(sim, cmd, x_ref)
    assert abs(sim.true_state()[1]) < 0.3
    assert sim.true_state()[0] > 0.1

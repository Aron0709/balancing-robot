# balbot: a self-balancing robot in MuJoCo (PID vs LQR vs MPC)

**A two-wheeled inverted pendulum simulated in MuJoCo with real contact physics. I derive its dynamics by hand, check them against MuJoCo's own numerical linearization, and compare a cascaded PID, a discrete LQR and a constrained linear MPC. All three run on noisy simulated IMU data fused with a Kalman filter.**

![PID, LQR and MPC side by side: balancing from a 4.6° initial tilt, driving and turning, recovering from a 0.8 N·s shove, reversing](media/demo.gif)

*Same scripted run for each controller. All three use noisy IMU and encoder data through the Kalman filter, and the 0.8 N·s push hits the "head". Regenerate with `balbot gif`.*

---

## Contents
- [Architecture](#architecture)
- [The robot](#the-robot)
- [Dynamics: derivation and verification](#dynamics-derivation-and-verification)
- [Controllers](#controllers)
- [State estimation](#state-estimation)
- [Results](#results)
- [What failed and how I fixed it](#what-failed-and-how-i-fixed-it)
- [How to run](#how-to-run)
- [Next steps](#next-steps)

## Architecture

```mermaid
flowchart LR
    subgraph Plant["MuJoCo plant (500 Hz)"]
        M[MJCF robot<br/>free-floating chassis<br/>2 wheel hinges + contact] --> S[gyro / accel / encoders]
    end
    S --> N["sensor model<br/>noise, gyro bias + drift,<br/>encoder quantization"]
    N --> E["pitch estimator<br/>complementary / Kalman<br/>+ encoder odometry"]
    E -->|"ŝ = [x, θ, ẋ, θ̇]"| C{"controller (100 Hz)<br/>PID | LQR | MPC"}
    R["command<br/>v_ref, yaw-rate_ref"] --> C
    C -->|total torque τ| D["motor driver<br/>yaw split + back-EMF comp.<br/>voltage & current limits"]
    D -->|PWM duty| M
    H["hand-derived linear model<br/>(A, B) → ZOH (A_d, B_d)"] -.design.-> C
    F["mjd_transitionFD"] -.verifies.-> H
```

| Module | Role |
|---|---|
| `model.py` | MJCF generator (terrain, payload/COM perturbations), reads physical parameters back from the compiled model |
| `dynamics.py` | hand-derived linear and nonlinear wheeled-inverted-pendulum model, ZOH discretization |
| `linearize.py` | `mjd_transitionFD` on the full 3-D sim, projected onto the planar 4-state model |
| `controllers/` | `PIDController`, `LQRController`, `MPCController` (OSQP-direct or CVXPY back-end) |
| `sensors.py` | IMU/encoder corruption, complementary filter, 2-state Kalman filter |
| `sim.py` | closed-loop harness: pushes, commands, fall detection, logging |
| `experiments.py` | the evaluation suite that produces every number below (`results/metrics.json`) |
| `render.py`, `interactive.py` | GIF rendering and live MuJoCo-viewer demos (scripted or keyboard) |

## The robot

The MJCF is generated in code (`model.py`). The chassis is attached with a free joint, so the simulation runs in full 3-D: pitch, yaw, roll, bounce and wheel slip are all present. Rolling comes from frictional contact (elliptic cones, μ = 1), not from a kinematic constraint.

| Part | Value |
|---|---|
| chassis mass (frame, 450 g battery, motors, PCB, 350 g "head") | 1.37 kg |
| axle → chassis COM | 0.116 m |
| chassis pitch inertia about its COM | 0.0133 kg m² |
| wheels | 2 × 0.15 kg, r = 0.05 m, track 0.20 m |
| motors | DC gear motor per wheel: stall torque 0.8 N m, no-load speed 35 rad/s (≈ 1.75 m/s), gearbox damping 0.002 N m s/rad |

The motors are modelled as DC motors, not ideal torque sources. MuJoCo `general` actuators implement `τ = τ_stall · duty − (τ_stall/ω₀) · ω` (back-EMF), and `forcerange` caps the torque at the driver's current limit. The motor driver in `sim.py` cancels back-EMF using the encoder speed, so the controllers can command torque, until the battery voltage runs out. That last part turned out to matter a lot (see [what failed](#what-failed-and-how-i-fixed-it)).

## Dynamics: derivation and verification

**Coordinates:** `x` is the axle position, `θ` the chassis pitch (positive = leaning forward) and `τ` the total motor torque. The motor acts *between* chassis and wheel, so the wheel's angle relative to the chassis is `φ = x/r − θ`.

**Energies** (M = chassis mass, l = axle→COM distance, I_b = chassis pitch inertia, m_w and I_w = both wheels combined):

```
T = ½ M [ẋ² + 2 l ẋ θ̇ cos θ + l² θ̇²] + ½ I_b θ̇²        (chassis)
  + ½ m_w ẋ² + ½ I_w (ẋ / r)²                               (wheels, rolling without slip)
V = M g l cos θ
```

**Generalized forces:** the virtual work of the motor is `τ_eff δφ = τ_eff (δx/r − δθ)`, with `τ_eff = τ − d φ̇` (gearbox damping). This gives `Q_x = τ_eff / r` and `Q_θ = −τ_eff`.

**Lagrange's equations:**

```
a ẍ + b cos θ θ̈ − b sin θ θ̇² = τ_eff / r
b cos θ ẍ + c θ̈ − M g l sin θ = −τ_eff

a = M + m_w + I_w / r²   (effective translating mass)      = 1.820 kg
b = M l                  (coupling)                         = 0.1585 kg m
c = I_b + M l²           (chassis inertia about the axle)   = 0.0317 kg m²
```

**Linearizing** about `θ = θ̇ = 0` gives `E q̈ = K q + F q̇ + G τ`, with `E = [[a, b], [b, c]]`, `K = diag(0, M g l)`, `G = [1/r, −1]ᵀ` and `F` holding the damping terms. With the state `s = [x, θ, ẋ, θ̇]`:

```
ṡ = A s + B τ,   A = [[0, I], [E⁻¹K, E⁻¹F]],   B = [[0], [E⁻¹G]]
```

This model is discretized with an exact zero-order hold (matrix exponential) at the 100 Hz control rate.

**Verification against MuJoCo.** `linearize.py` lets the robot settle onto the floor, then calls `mujoco.mjd_transitionFD` on the full contact-rich model (16 tangent-space states, 2 inputs). It composes five 2 ms steps into one 10 ms step and projects the result onto `[x, θ, ẋ, θ̇]`. The embedding moves the wheels' relative angle by `δx/r − δθ` so the contact point does not slide. Because MuJoCo's input is motor duty, the back-EMF damping term is included on the analytic side for this comparison:

| | analytic (hand derivation) | MuJoCo `mjd_transitionFD` |
|---|---|---|
| continuous poles [1/s] | -33.590, -4.518, 0.000, 6.266 | -33.297, -4.518, 0.000, 6.264 |
| unstable pole, relative error | | **0.036 %** |
| max abs. entry difference, A_d (10 ms) | | 0.0118 |
| relative difference, B_d | | 0.91 % |

The ~1 % difference in `B_d` comes from MuJoCo's semi-implicit integrator: position is updated with the *new* velocity, so an input step moves position by `dt·Δv` rather than ZOH's `½dt²·Δv`. With back-EMF compensation, the plant the controllers see has poles {-10.295, -0.864, 0.000, 8.597} 1/s. The unstable pole at 8.6 1/s corresponds to a fall time constant of about 0.12 s. A unit test (`test_hand_derivation_matches_mujoco_fd`) keeps the derivation and the simulator from drifting apart.

## Controllers

All three are designed on the *nominal* linear model and run at 100 Hz. A separate yaw-rate P-loop (`Δτ = 0.08 (ψ̇_ref − ψ̇_gyro)`) splits the torque between the wheels. Velocity commands are integrated into a position reference `x_ref`.

**1. Cascaded PID (`controllers/pid.py`)**
- Outer PI loop on speed: `θ_ref = 0.12 (v_ref − v) + 0.03 ∫(v_ref − v)`, clamped to ±0.15 rad. Leaning forward is the only way to accelerate forward, so a positive speed error asks for a forward lean.
- Inner PD loop on pitch: `τ = 9.0 (θ − θ_ref) + 0.9 θ̇_gyro`. The derivative acts on the gyro measurement, not the error, so set-point steps don't cause a kick. `Kp` is ~6× the gravity stiffness `M g l = 1.55 N m/rad`.
- Anti-windup by conditional integration.
- The PID holds speed, not position, so it drifts after a push.

**2. Discrete LQR (`controllers/lqr.py`)**
- `scipy.linalg.solve_discrete_are` on `(A_d, B_d)` with Bryson weights `Q = diag(1/0.25², 1/0.05², 1/0.5², 1/1²)`, `R = 1/1.6²`.
- Result: `K = [−2.01, −12.12, −2.99, −1.11]`, closed-loop |z| = {0.118, 0.824, 0.991, 0.991}.
- The output is clipped to the actuator limit.

**3. Linear MPC (`controllers/mpc.py`)**
- Horizon N = 30 (0.3 s), same `Q`, `R`. The terminal cost is the DARE solution `P`, so **when no constraint is active, MPC = LQR exactly** (unit-tested).
- Constraints:
  - current limit `|τ_k| ≤ 1.6 N m`
  - battery-voltage limit `|τ_k + k_emf ω_k| ≤ 1.6 N m`. This is a state-dependent input constraint (the faster the wheels spin, the less forward torque is left), written in terms of the predicted wheel speed `ω_k = ẋ_k/r − θ̇_k`.
  - optional soft lean limit `|θ_k| ≤ θ_max + e_k`, with an L1 + L2 penalty on the slack `e_k ≥ 0`.
- Two back-ends solve the same QP:
  - **OSQP-direct:** the condensed QP is built by hand. The Hessian is factorized once; each step only updates `q`, `l`, `u` and warm-starts from the shifted previous plan, with a hard iteration cap for bounded latency.
  - **CVXPY:** a readable sparse formulation with DPP parameters.

## State estimation

- **Sensor model** (`sensors.py`), roughly an MPU-6050 at 100 Hz:
  - gyro: white noise 0.005 rad/s, constant bias 0.02 rad/s (1.15 °/s) plus a random walk
  - accelerometer: 0.08 m/s² white noise
  - encoders: 1440 counts per revolution; speed comes from differentiating counts
- **Accelerometer pitch:** `θ_acc = atan2(−a_x, a_z)`. A test checks this sign convention against MuJoCo's accelerometer.
- **Complementary filter:** `θ ← (1−w)(θ + ω dt) + w θ_acc`, time constant 0.5 s.
- **Kalman filter:** two states `[θ, b_gyro]`. The gyro is the input and accelerometer pitch is the measurement, so the filter **estimates and removes the gyro bias**.
- **Accelerometer gating (both filters):** the accelerometer's weight is scaled by `1 / (1 + ((‖a‖ − g)/0.5)²)`, because during a shove or hard braking it measures the robot's acceleration, not gravity (see failures).
- **Odometry:** the encoder measures the wheel angle *relative to the chassis*, so `x = r (φ + θ̂)`.

## Results

All numbers come from `python -m balbot.experiments` (raw output in [`results/metrics.json`](results/metrics.json)). "Push" means a 0.1 s horizontal force pulse on the robot's head (0.25 m above the axle). A run counts as a fall when |θ| > 40°. Max recoverable impulse is found by bisection.

### Head-to-head

| Metric | PID | LQR | MPC |
|---|---|---|---|
| max recoverable push, ideal sensing [N·s] | 1.21 | 1.24 | 1.24 |
| max recoverable push, noisy IMU + Kalman [N·s] | 1.23 | 1.25 | 1.25 |
| … Kalman *without* accel gating [N·s] | 1.10 | 1.17 | 1.17 |
| … complementary filter [N·s] | 1.23 | 1.25 | 1.25 |
| 0.8 N·s push: peak pitch [°] | 6.3 | 13.8 | 13.9 |
| 0.8 N·s push: peak displacement [m] | 0.96 | 0.44 | 0.44 |
| 0.8 N·s push: settling time (|θ|<1.1°, |v|<5 cm/s) [s] | not within 5.5 s | 3.99 | 3.98 |
| 0.8 N·s push: final position [m] | +0.50 | -0.01 | -0.01 |
| velocity steps: RMS speed error [m/s] | 0.460 | 0.355 | 0.352 |
| velocity steps: 10–90 % rise time, 0→0.8 m/s [s] | 1.44 | 0.60 | 0.63 |
| velocity steps: peak pitch [°] | 7.5 | 18.5 | 18.0 |
| noisy IMU (Kalman): RMS pitch [°] | 1.73 | 2.50 | 2.50 |
| noisy IMU (Kalman): RMS torque step [N m] | 0.047 | 0.145 | 0.145 |
| compute per step (median, busy machine) [ms] | not measured (a handful of multiplies) | 0.028 | 0.30 |

### Velocity tracking

![velocity tracking](media/velocity_tracking.png)

The command is +0.8 m/s, then −0.4 m/s, then 0. Two different trade-offs show up:

- **LQR/MPC track the integrated position ramp**, so they overshoot in speed to make up lost distance. They are fast (0.6 s rise) but lean up to 18°.
- **The PID tracks speed only**, with its lean clamped. It is gentle (≤ 7.5°) but slow (1.44 s rise) and has visible error during the −0.4 m/s segment.
- **MPC with a soft 7° lean limit** (peak 7.3°, RMS speed error 0.502 m/s, rise 0.90 s) does what the LQR cannot express without detuning every other behaviour: it rides the constraint for as long as needed, then releases it.

### Torque saturation: the actuator, not the controller, sets the limit

![saturation](media/saturation.png)

| stall torque per wheel [N m] | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 |
|---|---|---|---|---|---|---|
| PID | 0.64 | 0.83 | 0.97 | 1.05 | 1.12 | 1.21 |
| LQR | 0.64 | 0.83 | 0.97 | 1.08 | 1.15 | 1.23 |
| MPC | 0.64 | 0.83 | 0.97 | 1.08 | 1.15 | 1.23 |
| MPC (no voltage constraint) | 0.64 | 0.83 | 0.97 | 1.08 | 1.15 | 1.23 |

LQR and both MPC variants give **identical** max recoverable pushes at every torque limit (bisection resolution 0.012 N·s); the PID is within 0.03 N·s. Halving the motors' stall torque costs far more push tolerance than any choice of controller buys. Near the limit every controller commands full torque in the same direction, so the trajectories coincide. This is the "bang" part of a bang-bang solution that no amount of optimisation can improve.

### Sensor noise and estimators

![noise](media/noise.png)

Station-keeping for 10 s with a 0.4 N·s push, 3 seeds per point. Noise scale 1 = the MPU-6050-like defaults; bias and noise scale together.

| estimator | controller | noise ×0: est. err [°] / drift [m] | noise ×1: est. err [°] / drift [m] | noise ×2: est. err [°] / drift [m] | noise ×4: est. err [°] / drift [m] |
|---|---|---|---|---|---|
| complementary | PID | 0.83 / 0.05 | 1.09 / 0.34 | 1.61 / 0.78 | 3.19 / 1.83 |
| complementary | LQR | 0.90 / 0.00 | 1.19 / 0.07 | 1.69 / 0.15 | 3.19 / 0.35 |
| complementary | MPC | 0.90 / 0.00 | 1.19 / 0.07 | 1.69 / 0.15 | 3.19 / 0.35 |
| kalman | PID | 1.14 / 0.06 | 1.14 / 0.00 | 1.18 / 0.06 | 1.43 / 0.19 |
| kalman | LQR | 1.34 / 0.01 | 1.40 / 0.01 | 1.48 / 0.01 | 1.66 / 0.02 |
| kalman | MPC | 1.34 / 0.01 | 1.40 / 0.01 | 1.48 / 0.01 | 1.66 / 0.02 |

Falls across all 72 runs: **0**. With zero noise and bias, the complementary filter is actually more accurate (0.83–0.90° vs 1.14–1.34°). The Kalman filter is tuned for a biased gyro, and that tuning costs a little accuracy here. Its error grows roughly linearly with noise, though, because it cannot remove gyro bias. The Kalman filter's error stays nearly flat, and the bias-induced drift disappears. The PID produces about 3× less torque chatter than LQR/MPC (lower effective derivative gain), at the price of slower disturbance rejection.

### Robustness to model errors

![robustness](media/robustness.png)

All gains are designed for the nominal robot. An un-modelled payload (0–2 kg, on top at 0.30 m) and a fore/aft shift of the head mass (±30 mm) are added to the *plant* only.

Every cell has a positive margin (5×5 cells; bisection up to 4 N·s, so 3.94 means "hit the ceiling"). Adding payload *raises* the recoverable impulse, because a heavier robot gains less speed from the same impulse (the metric is momentum, not Δv). The interesting axis is the COM shift: a forward shift of the head (+30 mm) costs the nominal robot PID 16 %, LQR 11 %, MPC 11 % of its push margin, versus the nominal COM. LQR and MPC are identical in every cell. The PID is better with a backward COM shift (plausibly because its speed integrator re-centres the lean, while LQR also fights the position offset) and worse with a forward one. With a heavy payload and +30 mm shift, the PID's margin is 3.12 N·s vs LQR's 3.94 N·s.

### MPC runtime per control step

| solver | constraints | median [ms] | p95 [ms] | p99 [ms] | max [ms] | median / p95 / max OSQP iterations |
|---|---|---|---|---|---|---|
| OSQP direct | torque box | 0.18 | 0.96 | 15.02 | 84.2 | 25 / 25 / 125 |
| OSQP direct | box + voltage | 0.30 | 3.11 | 48.30 | 138.7 | 25 / 25 / 125 |
| OSQP direct | box + voltage + soft lean | 0.62 | 19.35 | 61.65 | 170.8 | 25 / 125 / 500 |
| CVXPY → OSQP | box + voltage | 51.00 | 149.57 | 240.00 | 485.6 | n/a |

LQR for comparison: 27.6 µs per step. Each case is 1000 solves (10 s of velocity tracking plus a push), N = 30, on an Apple M3. **Caveat:** these were measured while ~9 other heavy jobs shared the laptop, so the tails (p99/max) include OS scheduling noise. The iteration counts do not depend on load. The machine load average was ~220 during this run, which also inflates the medians. In an earlier, quieter spot-check (50 solves, torque box only), the medians were 0.066 ms for OSQP direct vs 1.69 ms for CVXPY. Either way, the hand-condensed formulation is more than an order of magnitude faster, because CVXPY pays canonicalization overhead on every call. The iteration cap (500) bounds the worst case for the lean-limited MPC.

## What failed and how I fixed it

1. **The PID "survived" 10 N·s pushes.** The first model used ideal torque motors, and the push was applied at the chassis COM. Under a huge shove the PID, which only regulates speed, simply drove away and was scored as recovered, keeping peak pitch at 0.148 rad. 10 N·s on a 1.67 kg robot corresponds to ~6 m/s, and no real gear motor on a 5 cm wheel spins that fast. I replaced the ideal motors with a DC model (back-EMF via MuJoCo's affine actuator bias, voltage-limited duty, current limit through `forcerange`), added back-EMF compensation in the driver, and moved the push to the head. After that, every controller's limit became physically plausible (~1.2 N·s).
2. **The Kalman-filtered robot fell from a 0.8 N·s push that the ideal-sensing robot shrugged off.** During the shove the accelerometer reads the push acceleration as tilt, and the KF (tuned to trust it, `σ = 0.03 rad`) dragged the pitch estimate off by up to 20° (measured RMS error 3.6° over the run). Fix: down-weight the accelerometer when ‖a‖ departs from g, and raise its nominal σ to 0.1 rad. On a probe run, the LQR's max recoverable push with noisy sensors went from 0.73 to 1.25 N·s. The gated vs ungated numbers are in the head-to-head table.
3. **MPC did not beat LQR on push recovery**, even after I added the back-EMF voltage constraint and tried longer horizons (60 and 100 steps). I bisected max impulse against stall torque from 0.2 to 0.8 N m. Every recoverable push is identical to three decimals for LQR, MPC with the voltage constraint, and MPC without it. Near the limit all controllers saturate the motors in the same direction and the outcome is decided by the hardware. Longer horizons also caused OSQP infeasibility and fallbacks (16 at N = 60, 50 at N = 100 in a top-speed test). I kept N = 30 and report the null result instead of tuning until MPC "wins". MPC's real advantage here is expressing a *state* constraint (the lean limit).
4. **Lean-limited MPC had solve-time spikes.** With slack weights of 2e3/2e4, 1e-5 tolerances and a 10 000-iteration cap, the soft-constrained QP had a p95 solve time of 134 ms and a max of 485 ms on a 9 s tracking run. That blows the 10 ms budget. Counting iterations showed the cause: OSQP's ADMM converges slowly on some steps of the ill-conditioned condensed QP (median 25 iterations, p95 400, max 3 175, even with lower slack weights). The fix was to lower the slack weights by 10×, loosen the tolerance to 1e-4 and cap iterations at 500, using the ADMM iterate when the cap is hit. That trades bounded latency for a slightly softer constraint: peak lean 7.25° instead of 7.04°, with the limit at 6.9°.
5. **Complementary filter plus PID drifts across the room.** The CF cannot see gyro bias, so the pitch estimate settles ~0.5° off. The speed-only PID then holds a constant lean and creeps away (1.8 m in 10 s at 4× noise). LQR has a position state and mostly fights it. The KF removes the root cause.
6. **Smaller issues.**
   - My first test of the accelerometer convention read the sensor right after reset. The wheel-floor penetration impulse made `a_z` 15 m/s², so the test failed. It now holds the robot static in the air (`qacc = 0`) and checks MuJoCo's accelerometer against `atan2(−a_x, a_z)` to 1e-6.
   - GIF frame timing assumed exactly 15 fps, but the step decimation gives 14.3 fps. The timing is now read from the simulation timestamps.
   - The test that forgot to clear a push flag pushed the robot for a whole second, which no controller survives.

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                              # 20 tests, ~20 s
balbot linearize                    # hand derivation vs mjd_transitionFD
balbot evaluate                     # full suite -> results/metrics.json + media/*.png (~10 min on a busy laptop)
balbot gif                          # media/demo.gif
balbot demo --controller MPC        # live viewer, scripted commands
mjpython -m balbot.cli demo --interactive   # keyboard: arrows drive/turn, P = push, S = stop (macOS needs mjpython)
```

Headless Linux: `MUJOCO_GL=egl`. This is what CI uses (`.github/workflows/tests.yml`: ruff, mypy, pytest).

## Next steps

- **Hardware realism:** motor electrical time constant, encoder and IMU latency, and a one-sample compute delay. These would erode the LQR's phase margin and are the obvious next test.
- **Nonlinear MPC (or MPC with a terminal set)** to obtain recursive feasibility near top speed, where the linear model breaks down.
- **Feed-forward from accelerometer compensation:** subtract the encoder-derived axle acceleration from `a_x` instead of only gating it.
- **Gain scheduling or adaptive LQR** that estimates payload mass online. The robustness map shows forward COM shifts as the weak direction.
- **Ramps and bumps:** these are already in the MJCF (`SceneOptions(ramp=True, bumps=True)`) but not yet in the evaluation suite.
- **Sim-to-real:** port the 100 Hz loop to a microcontroller (the OSQP-direct MPC solve has a sub-millisecond median here, even on a heavily loaded machine).

## License

MIT

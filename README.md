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
- [Edge cases: ice, slopes and gear friction](#edge-cases-ice-slopes-and-gear-friction)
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
| `controllers/adaptive.py` | traction- and friction-aware LQR: slip observer, μ estimate, disturbance/slope observer, motor-friction feed-forward |
| `traction.py`, `edge_experiments.py`, `edge_render.py` | motor-friction identification bench, edge-case evaluation (`results/edge_cases.json`), before/after GIF |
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

## Edge cases: ice, slopes and gear friction

![Baseline LQR vs adaptive LQR. Top: drive onto an ice patch (μ = 0.1) and stop; the baseline's wheels spin and it falls, the adaptive one stops on the ice. Bottom: hold position on a 10° slope with gear friction; the baseline slides 40 cm downhill, the adaptive one holds at the red marker](media/edge_cases.gif)

*Left column: the plain LQR from above. Right column: the adaptive LQR. Top: drive at 0.4 m/s onto an ice patch (light blue, μ = 0.1), stop on it, small push at 5 s. Bottom: hold position on a 10° incline with gear-motor friction (level 1, see below), 0.25 N·s downhill push at 4 s. The red post marks the target position. "WHEEL SLIP" is ground truth (tyre surface speed vs axle speed). Both rows use seed 0, and both outcomes are typical rather than picked (see the tables). Regenerate with `balbot edge-gif`.*

### The problem

The LQR above assumes three things a real robot can't guarantee:

1. **The tyres don't slip.** Position and speed come from the encoders, `x = r (φ + θ)`. On ice a hard torque command spins the wheel, the encoders report motion the body doesn't have, and the LQR reacts to that phantom state.
2. **The floor is level.** On an incline of angle α, gravity pulls the robot downhill with `m g sin α`. Holding still needs a constant wheel torque and a lean into the hill. A pure state-feedback LQR only produces that torque from a steady position error, so it settles downhill. The error is linear in sin α.
3. **The motor is an ideal torque source.** Real gear motors have Coulomb and viscous friction plus a PWM deadzone. Around the upright equilibrium, where the commanded torques are small, this acts as a dead band, and the LQR limit-cycles.

### What I added

**Simulation** (`model.py`, `sim.py`):
- `SceneOptions(slope_deg=…)` tilts the whole floor plane; `+x` is uphill. The ground-truth `x` is measured along the slope.
- `ice_patches=((s0, s1, μ), …)` defines low-friction strips. The wheel geoms have contact priority, and every 2 ms physics step the simulator sets each wheel's friction to `μ(s)` at that wheel's position on the slope. The blue patch geoms are visual only.
- `motor_coulomb`, `motor_viscous` and `motor_deadzone` add gear friction (MuJoCo `frictionloss` + extra joint damping) and an H-bridge deadzone (`duty_eff = sgn(u)·max(|u| − d₀, 0)`).
- `imu_lpf=True` averages the accelerometer over the five physics sub-steps of each control period, modelling the IMU's anti-aliasing DLPF. It is needed on ice; see "What failed". It is off by default, so the original evaluation is reproduced exactly (the LQR's 0.8 N·s peak pitch is still 13.8°).

**Adaptive LQR** (`controllers/adaptive.py`). It wraps the same nominal LQR gain and adds:

| piece | what it does |
|---|---|
| `SlipObserver` | A Kalman filter on `[w, b]`, where `w` is the horizontal velocity of the IMU point and `b` an accelerometer offset. Prediction integrates the horizontal specific force `a_h = cos θ̂ f_x + sin θ̂ f_z`. The measurement is the encoder velocity moved to the IMU point, `r(φ̇ + θ̇) + h cos θ θ̇`. An encoder sample whose innovation exceeds `max(3.5 σ, 0.10 m/s)` is rejected. Three such samples in a row with more than 0.12 m/s mismatch confirm **slip**. While slipping, the LQR gets the IMU-propagated speed, and the accumulated encoder-vs-body offset is removed from `x`. The observer also reports the slip ratio `(v_wheel − v_body) / max(|v_wheel|, |v_body|, 0.1)`. |
| friction estimate μ̂ | At slip onset, the largest torque of the previous 50 ms gives an upper bound on μ, since it broke traction. During real sliding (> 0.2 m/s slip), the body's along-slope acceleration gives the kinetic μ. μ̂ creeps back up by 0.6 /s after 0.5 s without slip. |
| reference shaping | The commanded trajectory is tracked with an acceleration limit of `0.35 μ̂ g`, so the robot doesn't ask for more acceleration than the floor can provide. |
| `DisturbanceObserver` | A least-squares fit of a constant along-slope force `f` and a constant wheel-torque offset `τ_d` to the one-step residual of the linear model, `s_{k+1} − A_d s_k − B_d u_k`. Each residual is winsorized. The fit is frozen during slip, saturation and pushes (`|θ̇| > 0.6 rad/s`), then low-passed with τ = 2 s. The slope estimate is `α̂ = asin(−f̂ / m g)`. The **feed-forward** moves the equilibrium: `τ_eq = −f̂ r − τ̂_d` and `θ_eq = −f̂ r / (M g l)`, so the robot leans into the hill and holds `x_ref`. |
| friction compensation | In the motor driver, `duty += (ĉ·sgn + b̂ ω) / τ_stall`. `sgn` is the direction of motion, or the direction of the commanded torque when the wheel is (nearly) still, so stiction is broken. `ĉ` and `b̂` are **identified**, not copied from the plant. |

`traction.py` holds the identification bench. The chassis is clamped in the air and the wheel runs at constant duties from ±0.2 to ±0.6. A line fit of steady-state speed against duty gives `b` from the slope and the breakaway torque `τ_stall d₀ + c` from the intercept. At friction level 1, the true values are b = 0.0030 N·m·s/rad and 0.8 × 0.06 + 0.04 = 0.088 N·m; the bench identified 0.0030 and 0.088.

Hard traction control (torque clipped to the estimated friction cone `0.85 μ̂ N r`), an LQR gain schedule on μ̂ (Bryson weight from the friction-limited torque budget), and a motion-compensated pitch filter are also implemented. All three are **off by default** because they made things worse (ablation below).

### Results

Everything below comes from `balbot edge` (`python -m balbot.edge_experiments`, 9 min on the shared laptop; raw numbers in [`results/edge_cases.json`](results/edge_cases.json)). Every cell is **20 seeds**. Each seed changes the sensor-noise realisation, the initial tilt (±1.7°), and the push time, size and direction. All runs use the noisy IMU and encoders, the Kalman pitch filter and the accelerometer DLPF. "Success" means upright *and* ending within 0.5 m of the reference. Position errors are medians over the runs that stayed upright.

![edge-case summary](media/edge_cases.png)

**1. Ice patch.** Drive 0.4 m/s onto a patch that starts at x = 0.3 m, stop on it at ~0.8 m, take a 0.05–0.15 N·s push at 5–6 s, run 9 s.

| μ of the patch | 1.0 | 0.5 | 0.3 | 0.2 | 0.15 | 0.1 | 0.07 | 0.05 |
|---|---|---|---|---|---|---|---|---|
| LQR success | 100 % | 100 % | 100 % | 100 % | 95 % | **0 %** | 0 % | 0 % |
| Adaptive success | 100 % | 100 % | 100 % | 100 % | 100 % | **90 %** | **45 %** | 0 % |
| LQR final position error [cm] | 1.4 | 1.4 | 1.4 | 1.3 | 1.3 | – | – | – |
| Adaptive final position error [cm] | 2.0 | 1.9 | 1.9 | 2.0 | 2.1 | 3.7 | 12.7 | – |
| LQR / Adaptive pitch std, last 3 s [°] | 0.85 / 1.02 | 0.85 / 1.01 | 0.85 / 1.01 | 0.85 / 1.00 | 0.82 / 0.97 | – / 0.93 | – / 1.61 | – |

The adaptive controller moves the friction coefficient at which the robot can still stop on ice from ~0.15 down to ~0.1 (90 %) and 0.07 (45 %). At μ = 0.05 neither survives: the floor can't decelerate the robot at even 0.5 m/s². The price on good floors is a slightly larger position error (2.0 vs 1.4 cm) and pitch std (1.0° vs 0.85°). The disturbance observer's noisy offset estimate costs a little precision.

**2. Slope, full grip.** Hold position for 10 s, with a 0.1–0.3 N·s push at 5–6 s.

| incline | 0° | 3° | 6° | 9° | 12° | 15° |
|---|---|---|---|---|---|---|
| LQR final position error [cm] | 1.2 | 15.8 | 30.5 | 45.2 | 59.4 | 73.7 |
| Adaptive final position error [cm] | 2.4 | 2.1 | 1.7 | 1.7 | 1.4 | 0.6 |
| Adaptive slope estimate, mean abs. error [°] | 0.23 | 0.31 | 0.28 | 0.26 | 0.27 | 0.21 |
| survival (both) | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |

The LQR settles downhill by about 5 cm per degree of incline, the linear steady-state offset described above. With the slope feed-forward the error stays under 2.5 cm up to 15°, and the incline is estimated to about 0.3°.

**3. Slope and ice together.** Uniform floor friction, hold position for 10 s, no push. Each cell is survival LQR / Adaptive, then the median final position error [cm] LQR / Adaptive.

| | μ = 1.0 | μ = 0.3 | μ = 0.2 | μ = 0.15 |
|---|---|---|---|---|
| 0° | 100 / 100 %, 0.6 / 0.3 | 100 / 100 %, 0.6 / 0.3 | 100 / 100 %, 0.5 / 0.2 | 100 / 100 %, 0.5 / 0.4 |
| 5° | 100 / 100 %, 24.7 / 0.4 | 100 / 100 %, 24.7 / 0.6 | 95 / 100 %, 25.0 / 1.8 | 20 / 60 %, 27.1 / 38.6 |
| 10° | 100 / 100 %, 48.7 / 0.6 | 95 / 95 %, 49.0 / 2.0 | 0 / 0 % | 0 / 0 % |

Physics sets the boundary. Standing on an incline needs a tyre force of `m g sin α` against a friction limit of `μ m g cos α`, so μ must exceed tan α (0.087 at 5°, 0.176 at 10°). Leaning and balancing need a margin above that. At 10° with μ ≤ 0.2 both controllers fall. At 5°/μ = 0.15 the adaptive robot stays up more often (60 vs 20 %), but the survivors slide (38.6 cm median), so this is where it stops working.

**4. Gear-motor friction.** Station keeping for 12 s, metrics over the last 6 s. Friction level 1 = 0.04 N·m Coulomb (5 % of stall torque), 0.003 N·m·s/rad extra viscous friction and a 6 % PWM deadzone, per wheel. Cells are x peak-to-peak [cm] / pitch std [°]. Nothing fell.

| friction level | identified breakaway [N·m] / viscous [N·m·s/rad] | LQR | LQR + friction FF | Adaptive (all) |
|---|---|---|---|---|
| 0 | 0.000 / 0.0000 | 1.8 / 0.11 | 1.8 / 0.11 | 1.1 / 0.11 |
| 0.5 | 0.044 / 0.0015 | 8.9 / 0.70 | 2.0 / 0.12 | 1.1 / 0.11 |
| 1 | 0.088 / 0.0030 | **17.4 / 1.36** | 2.1 / 0.13 | **1.1 / 0.11** |
| 1.5 | 0.132 / 0.0045 | 26.4 / 2.08 | 2.4 / 0.15 | 1.2 / 0.12 |
| 2 | 0.176 / 0.0060 | 36.6 / 2.90 | 2.8 / 0.19 | 1.2 / 0.13 |

Without compensation the dead band turns into a limit cycle that grows linearly with friction: at level 1 the robot rocks back and forth over 17 cm. The identified feed-forward alone removes 88 % of it. The full adaptive controller also cancels the remaining offset through `τ̂_d` and gets to 1.1–1.2 cm, which is better than the friction-free plain LQR.

**5. Pushes.** A single push at 1–2 s, 5 s run, on full grip and on μ = 0.3. Cells are survival (success) and median final position error [cm].

| μ / impulse [N·s] | LQR | Adaptive | LQR pos. err | Adaptive pos. err |
|---|---|---|---|---|
| 1.0 / 0.2–1.2 | 100 % (100 %) at every impulse | 100 % (100 %) at every impulse | 4.5–16.1 | 0.5–14.3 |
| 0.3 / 0.2 | 100 % (100 %) | 100 % (100 %) | 4.5 | 0.4 |
| 0.3 / 0.4 | 65 % (**0 %**) | 100 % (**100 %**) | 148.1 | 0.9 |
| 0.3 / 0.6 | 80 % (25 %) | 100 % (100 %) | 108.7 | 3.7 |
| 0.3 / 0.8 and above | 0 % | 0 % | – | – |

On μ = 0.3 a 0.4 N·s push makes the LQR's wheels slip. It either falls (35 %) or "survives" by running away: it believes it is somewhere it is not and ends a median 1.5 m from the reference. The adaptive controller rejects the slipping encoder data and returns to within 1 cm. On full grip both survive every impulse up to 1.2 N·s, so in this range the adaptive pieces cost no push tolerance.

**6. Ablation** (ice scenario, success rate over 20 seeds; "+" adds an optional piece that is off by default):

| variant | μ = 0.15 | μ = 0.1 | μ = 0.07 |
|---|---|---|---|
| **adaptive (default)** | 100 % | 90 % | **45 %** |
| no slip observer | 55 % | 0 % | 0 % |
| no reference shaping | 100 % | 95 % | 20 % |
| no slope/disturbance FF | 100 % | 85 % | 30 % |
| + traction limit (friction cone) | 100 % | 70 % | 0 % |
| + gain schedule on μ̂ | 100 % | 90 % | 20 % |
| + traction limit + gain schedule | 100 % | 75 % | 5 % |
| + motion-compensated pitch | 100 % | 95 % | 0 % |

The slip observer does almost all of the work. Without it the adaptive robot is no better than the baseline. Reference shaping and the disturbance observer help at the margin (μ = 0.07). The three "+" rows are the textbook traction-control ideas, and all of them hurt.

### What failed and how I fixed it (edge cases)

1. **Spinning wheels made the robot hop, and the IMU aliased it.** On the first ice run, the accelerometer read `a_z = 60.6 m/s²` and then ≈ 0 for six samples: the robot was airborne. MuJoCo's convex soft-contact model produces a separation velocity proportional to μ × slip speed while a contact slides, so a spinning wheel bounces about 0.4 mm. I tried other contact settings, measuring the chassis vertical-velocity std during the slip (0.0005 m/s without slip):

   | setting | vertical-velocity std [m/s] |
   |---|---|
   | default | 0.026 |
   | `impratio=1` | 0.026 |
   | pyramidal cones | 0.027 |
   | `noslip_iterations=5` | 0.026 |
   | ellipsoid wheels | 0.024 |
   | `solref` 0.01 | 0.0086 |

   None of them removed the bounce. The real damage was aliasing: a 100 Hz sample of a 500 Hz spike train. Real IMUs low-pass before decimating, so I added the DLPF (sub-step averaging). The impulses then integrate correctly and the slip observer works.
2. **One false slip detection crashed the adaptive robot on a perfectly grippy floor.** At first a single gate violation (a pitch-estimate glitch) counted as slip. The onset bound then set μ̂ to the floor value, which clipped the torque to 0.05 N·m, and the next push toppled it: 2/6 survival at μ = 1 in the first probe. Fix: slip needs three consecutive violations and a mismatch above 0.12 m/s, and the onset bound uses the largest torque of the last 50 ms.
3. **A push hijacked the slope estimator.** Within 40 ms of a push on *flat* ice, the disturbance observer reported a 9.9° incline. It then commanded a 5° lean "into the hill", and the robot fell. The one-step residual fits are very noisy (measured std 22.6 N and 0.67 N·m per sample, on an 8° slope where the true force is 2.28 N), and a push or slip is a large non-Gaussian outlier. Fix: winsorize each sample, freeze during slip, saturation and fast pitch motion, and clamp the estimate to ±20°.
4. **Traction control and gain scheduling, the textbook remedies, reduced survival.** Clipping torque to the estimated friction cone took μ = 0.07 survival from 45 % to 0 % (ablation table). In an earlier 16-seed probe (built before the bug in item 6 was fixed, with the gated pitch compensation on), turning on traction limit + gain schedule dropped survival after a 0.6 N·s push on μ = 0.3 from 81 % to 25 %. The reason: a spinning wheel still applies the full motor torque to the *chassis* as reaction torque. That is the fastest pitch authority left on ice, and the friction-cone clip throws it away. What has to be prevented is not the slip itself but acting on the corrupted odometry. Both features are kept, off by default, and reported.
5. **Motion-compensated pitch worked open-loop and failed closed-loop.** The Kalman pitch reads a sustained deceleration as tilt (true −7.6°, estimated −4.4° while braking). Subtracting the IMU's own acceleration fixed that in an open-loop replay (−8.0°). In closed loop with the aggressive nominal gains, though, the compensated estimate drifted by up to 12° and full-grip success fell to 4/12. Restricting it to μ̂ < 0.6 made it harmless but still not useful (0 % at μ = 0.07 vs 45 % without). It stays off. This was the README's previous "next step"; it now has a measured answer.
6. **My own ablation bug.** When I gated the pitch compensation, a scripted edit put the whole slip-observer block inside `if pitch_comp:`. The "no pitch compensation" variant was then secretly "no slip observer". I caught it because its numbers matched the plain LQR to the millimetre (0.3 cm drift in both). All numbers above come from runs after the fix.
7. **The coast-down identification didn't work.** The plan was to separate Coulomb friction from the deadzone with a coast-down at zero duty, since the deadzone has no effect there. But the shorted motor's back-EMF stops the wheel with a 6.5 ms time constant, and MuJoCo's soft `frictionloss` acts viscously at low speed. The regression returned a *negative* Coulomb term. The bench now identifies the lumped breakaway torque, which is exactly what the feed-forward needs while the motor is driving.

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

pytest                              # 30 tests, ~20 s
balbot linearize                    # hand derivation vs mjd_transitionFD
balbot evaluate                     # full suite -> results/metrics.json + media/*.png (~10 min on a busy laptop)
balbot gif                          # media/demo.gif
balbot edge                         # ice / slope / gear-friction suite -> results/edge_cases.json (~9 min)
balbot edge-gif                     # media/edge_cases.gif
balbot demo --controller MPC        # live viewer, scripted commands
mjpython -m balbot.cli demo --interactive   # keyboard: arrows drive/turn, P = push, S = stop (macOS needs mjpython)
```

Headless Linux: `MUJOCO_GL=egl`. This is what CI uses (`.github/workflows/tests.yml`: ruff, mypy, pytest).

## Next steps

- **Hardware realism:** motor electrical time constant, encoder and IMU latency, and a one-sample compute delay. These would erode the LQR's phase margin and are the obvious next test.
- **Nonlinear MPC (or MPC with a terminal set)** to obtain recursive feasibility near top speed, where the linear model breaks down.
- **Gain scheduling or adaptive LQR** that estimates payload mass online. The robustness map shows forward COM shifts as the weak direction.
- **Ramps and bumps:** uniform inclines are now evaluated (see edge cases). The ramp-to-plateau transition and bumps (`SceneOptions(ramp=True, bumps=True)`) are not yet.
- **Ice below μ ≈ 0.07:** a better pitch estimate during sustained braking is the limiting factor. The motion-compensated filter I tried destabilized the loop (edge-case failure 5); a joint pitch-velocity filter designed together with the controller is the next attempt.
- **Sim-to-real:** port the 100 Hz loop to a microcontroller (the OSQP-direct MPC solve has a sub-millisecond median here, even on a heavily loaded machine).

## License

MIT

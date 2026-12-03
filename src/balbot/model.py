"""MJCF generation and physical-parameter extraction for the balancing robot.

The robot is a two-wheeled inverted pendulum: a chassis (frame, battery pack,
electronics deck and a top "head" mass) sitting on a shared wheel axle, with
one torque-controlled DC gear motor per wheel. Masses and dimensions are in
the range of hobby/research platforms such as the Pololu Balboa or a small
custom 3D-printed balancer, scaled up slightly.

The chassis is attached to the world with a *free* joint, so the simulation
is fully 3-D (pitch, yaw, roll, bounce, wheel slip) and rolling is produced by
real frictional contact, not by a kinematic constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

# ----------------------------------------------------------------------------
# Nominal design values
# ----------------------------------------------------------------------------
WHEEL_RADIUS = 0.05  # m
WHEEL_WIDTH = 0.025  # m
WHEEL_MASS = 0.15  # kg (each, tyre + hub)
TRACK_WIDTH = 0.20  # m, wheel-centre to wheel-centre
MOTOR_TORQUE_LIMIT = 0.8  # N m per wheel at the output shaft (stall torque)
MOTOR_NO_LOAD_SPEED = 35.0  # rad/s at the wheel (~330 rpm -> ~1.75 m/s top speed)
MOTOR_DAMPING = 0.002  # N m s / rad, gearbox viscous losses
MOTOR_ARMATURE = 0.0  # reflected rotor inertia (kept 0 for a clean model)
SIM_TIMESTEP = 0.002  # s (500 Hz physics)


@dataclass(frozen=True)
class SceneOptions:
    """Optional terrain and perturbations of the nominal robot."""

    ramp: bool = False  # a 6 degree ramp at x = 1.5 .. 2.5 m
    bumps: bool = False  # two small half-cylinder bumps on the floor
    payload_mass: float = 0.0  # kg, extra mass bolted on the head
    payload_height: float = 0.30  # m above the axle, where the payload sits
    com_offset_x: float = 0.0  # m, forward shift of the head mass (COM error)
    torque_limit: float = MOTOR_TORQUE_LIMIT  # N m per wheel (stall torque)
    no_load_speed: float = MOTOR_NO_LOAD_SPEED  # rad/s
    friction: float = 1.0  # tyre/floor sliding friction coefficient
    floor_size: float = 20.0  # m (half-length)
    extra_cameras: bool = True
    # --- edge cases (see traction.py) ---------------------------------------
    slope_deg: float = 0.0  # the whole floor is an incline; +x is uphill
    # low-friction patches along the slope coordinate: ((s_start, s_end, mu), ...)
    ice_patches: tuple[tuple[float, float, float], ...] = ()
    motor_coulomb: float = 0.0  # N m per wheel, gearbox dry friction (MuJoCo frictionloss)
    motor_viscous: float = 0.0  # N m s/rad per wheel, extra viscous friction on top of MOTOR_DAMPING
    motor_deadzone: float = 0.0  # PWM duty fraction below which the motor produces no torque
    fixed_base: bool = False  # chassis welded in the air (motor identification bench)
    markers: tuple[float, ...] = ()  # visual-only target posts at these slope coordinates [m]

    def friction_at(self, s: float) -> float:
        """Tyre/floor friction coefficient at slope coordinate ``s`` [m]."""
        for a, b, mu in self.ice_patches:
            if a <= s <= b:
                return mu
        return self.friction


def build_mjcf(opts: SceneOptions | None = None) -> str:
    """Return the MJCF XML string for the robot in a scene."""
    o = opts or SceneOptions()
    r = WHEEL_RADIUS
    half_track = TRACK_WIDTH / 2
    payload = ""
    if o.payload_mass > 0:
        payload = (
            f'<geom name="payload" type="box" size="0.03 0.05 0.02" '
            f'pos="{o.com_offset_x:.4f} 0 {o.payload_height:.4f}" '
            f'mass="{o.payload_mass:.4f}" rgba="0.85 0.3 0.2 1"/>'
        )
    terrain = ""
    if o.ramp:
        ang = np.deg2rad(6.0)
        length = 1.0
        # ramp up, plateau, ramp down
        h = np.sin(ang) * length / 2
        terrain += (
            f'<geom name="ramp_up" type="box" size="{length / 2:.3f} 0.6 0.01" '
            f'pos="{1.5 + length / 2 * np.cos(ang):.4f} 0 {h - 0.01 * np.cos(ang):.4f}" '
            f'euler="0 {-6.0:.3f} 0" rgba="0.55 0.55 0.6 1"/>'
        )
    if o.bumps:
        for i, xb in enumerate((1.0, 2.2)):
            terrain += (
                f'<geom name="bump{i}" type="capsule" size="0.012" '
                f'fromto="{xb} -0.6 0 {xb} 0.6 0" rgba="0.8 0.6 0.2 1"/>'
            )
    slope = o.slope_deg
    sa, ca = np.sin(np.deg2rad(slope)), np.cos(np.deg2rad(slope))
    for i, (a, b, _mu) in enumerate(o.ice_patches):
        # purely visual (contype=0): the friction itself is applied to the wheel geoms at runtime
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        terrain += (
            f'<geom name="ice{i}" type="box" size="{half:.4f} 0.6 0.0005" contype="0" conaffinity="0" '
            f'pos="{mid * ca - 0.0006 * sa:.4f} 0 {mid * sa + 0.0006 * ca:.4f}" euler="0 {-slope:.4f} 0" '
            f'rgba="0.62 0.85 1.0 1" material="ice"/>'
        )
    for i, sm in enumerate(o.markers):
        terrain += (
            f'<geom name="marker{i}" type="cylinder" size="0.006 0.15" contype="0" conaffinity="0" '
            f'pos="{sm * ca - 0.15 * sa:.4f} -0.18 {sm * sa + 0.15 * ca:.4f}" euler="0 {-slope:.4f} 0" '
            f'rgba="0.9 0.15 0.15 1"/>'
        )
    cams = ""
    if o.extra_cameras:
        cams = (
            '<camera name="side" mode="trackcom" pos="0 -1.6 0.35" xyaxes="1 0 0 0 0.2 1"/>'
            '<camera name="iso" mode="trackcom" pos="0.75 -1.0 0.5" xyaxes="0.8 0.6 0 -0.24 0.32 0.92"/>'
        )
    tl = o.torque_limit
    if o.fixed_base:
        base_pos, root_joint = "0 0 0.5", ""
    else:
        base_pos, root_joint = f"{-r * sa:.5f} 0 {r * ca:.5f}", '<freejoint name="root"/>'
    return f"""
<mujoco model="balbot">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{SIM_TIMESTEP}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="960" offheight="720"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.85 0.87 0.9" rgb2="0.62 0.65 0.7"
             width="512" height="512" mark="edge" markrgb="0.6 0.6 0.65"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0.05"/>
    <material name="ice" reflectance="0.35" specular="0.9" shininess="0.9"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.95 0.97 1" rgb2="0.7 0.78 0.88"
             width="256" height="256"/>
  </asset>
  <default>
    <geom friction="{o.friction} 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <default class="wheel">
      <joint damping="{MOTOR_DAMPING + o.motor_viscous}" armature="{MOTOR_ARMATURE}"
             frictionloss="{o.motor_coulomb}"/>
      <geom type="cylinder" size="{r} {WHEEL_WIDTH / 2}" euler="90 0 0" mass="{WHEEL_MASS}" priority="1"
            rgba="0.12 0.12 0.14 1"/>
    </default>
  </default>
  <worldbody>
    <light pos="0 -1 3" dir="0 0.3 -1" directional="true" castshadow="true"/>
    <geom name="floor" type="plane" size="{o.floor_size} {o.floor_size} 0.1" material="grid"
          euler="0 {-slope:.4f} 0"/>
    {terrain}
    <body name="chassis" pos="{base_pos}">
      {root_joint}
      {cams}
      <!-- frame: two side plates + decks; masses chosen to give a realistic COM -->
      <geom name="plate_l" type="box" size="0.03 0.004 0.14" pos="0 0.07 0.13" mass="0.12"
            rgba="0.2 0.45 0.8 1"/>
      <geom name="plate_r" type="box" size="0.03 0.004 0.14" pos="0 -0.07 0.13" mass="0.12"
            rgba="0.2 0.45 0.8 1"/>
      <geom name="battery" type="box" size="0.025 0.06 0.03" pos="0 0 0.06" mass="0.45"
            rgba="0.25 0.25 0.28 1"/>
      <geom name="motors" type="cylinder" size="0.014 0.06" euler="90 0 0" pos="0 0 0" mass="0.25"
            rgba="0.6 0.6 0.62 1" contype="0" conaffinity="0"/>
      <geom name="pcb" type="box" size="0.028 0.066 0.003" pos="0 0 0.16" mass="0.08"
            rgba="0.1 0.5 0.25 1"/>
      <geom name="head" type="box" size="0.03 0.066 0.02" pos="{o.com_offset_x:.4f} 0 0.25" mass="0.35"
            rgba="0.95 0.65 0.15 1"/>
      {payload}
      <site name="imu" pos="0 0 0.16" size="0.006" rgba="1 0 0 1"/>
      <body name="wheel_l" pos="0 {half_track} 0">
        <joint name="wheel_l" type="hinge" axis="0 1 0" class="wheel"/>
        <geom name="wheel_l" class="wheel"/>
        <geom type="box" size="{r * 0.8} 0.002 0.006" pos="0 0.013 0" mass="0.0001" rgba="0.9 0.9 0.9 1"
              contype="0" conaffinity="0"/>
      </body>
      <body name="wheel_r" pos="0 {-half_track} 0">
        <joint name="wheel_r" type="hinge" axis="0 1 0" class="wheel"/>
        <geom name="wheel_r" class="wheel"/>
        <geom type="box" size="{r * 0.8} 0.002 0.006" pos="0 -0.013 0" mass="0.0001" rgba="0.9 0.9 0.9 1"
              contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="chassis" body2="wheel_l"/>
    <exclude body1="chassis" body2="wheel_r"/>
  </contact>
  <!-- DC gear motor: ctrl is the normalized PWM duty / voltage in [-1, 1].
       torque = tau_stall * ctrl - (tau_stall / w0) * w   (back-EMF), and the
       driver's current limit caps |torque| at tau_stall (forcerange). -->
  <actuator>
    <general name="motor_l" joint="wheel_l" ctrlrange="-1 1" forcerange="{-tl} {tl}"
             gainprm="{tl}" biastype="affine" biasprm="0 0 {-tl / o.no_load_speed:.6f}"/>
    <general name="motor_r" joint="wheel_r" ctrlrange="-1 1" forcerange="{-tl} {tl}"
             gainprm="{tl}" biastype="affine" biasprm="0 0 {-tl / o.no_load_speed:.6f}"/>
  </actuator>
  <sensor>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accel" site="imu"/>
    <jointpos name="enc_l" joint="wheel_l"/>
    <jointpos name="enc_r" joint="wheel_r"/>
    <jointvel name="encvel_l" joint="wheel_l"/>
    <jointvel name="encvel_r" joint="wheel_r"/>
  </sensor>
</mujoco>
"""


def load_model(opts: SceneOptions | None = None) -> mujoco.MjModel:
    """Compile the scene into an :class:`mujoco.MjModel`."""
    return mujoco.MjModel.from_xml_string(build_mjcf(opts))


@dataclass(frozen=True)
class RobotParams:
    """Lumped parameters of the planar wheeled inverted pendulum.

    All values are read from the compiled MuJoCo model so the analytic model
    and the simulator can never silently disagree about geometry/mass.
    """

    M: float  # body (chassis) mass [kg], wheels excluded
    l: float  # distance axle -> body COM [m]
    I_b: float  # body pitch inertia about its own COM [kg m^2]
    m_w: float  # total wheel mass (both wheels) [kg]
    I_w: float  # total wheel spin inertia (both wheels) [kg m^2]
    r: float  # wheel radius [m]
    d: float  # total viscous damping at the wheel joints [N m s/rad]
    tau_max: float  # total available wheel torque (both motors) [N m]
    k_emf: float  # total back-EMF damping of both motors, tau_stall / w0 * 2 [N m s/rad]
    g: float = 9.81
    extra: dict[str, float] = field(default_factory=dict)


def params_from_model(model: mujoco.MjModel) -> RobotParams:
    """Extract :class:`RobotParams` from a compiled model."""
    bid = model.body("chassis").id
    wl, wr = model.body("wheel_l").id, model.body("wheel_r").id
    M = float(model.body_mass[bid])
    com = model.body_ipos[bid]
    # pitch inertia about the body COM: body_inertia is in the principal frame
    # given by body_iquat; rotate to body frame and take the yy entry.
    rbuf = np.zeros(9)
    mujoco.mju_quat2Mat(rbuf, model.body_iquat[bid])
    R = rbuf.reshape(3, 3)
    I_body = R @ np.diag(model.body_inertia[bid]) @ R.T
    m_w = float(model.body_mass[wl] + model.body_mass[wr])
    # wheel spin axis is y; principal inertia rotated -> take yy of body frame
    I_w = 0.0
    for w in (wl, wr):
        wbuf = np.zeros(9)
        mujoco.mju_quat2Mat(wbuf, model.body_iquat[w])
        Rw = wbuf.reshape(3, 3)
        I_w += float((Rw @ np.diag(model.body_inertia[w]) @ Rw.T)[1, 1])
    d = float(model.dof_damping[model.joint("wheel_l").dofadr[0]] + model.dof_damping[model.joint("wheel_r").dofadr[0]])
    tau_max = float(model.actuator_forcerange[0, 1] + model.actuator_forcerange[1, 1])
    w0 = float(model.actuator_gainprm[0, 0] / -model.actuator_biasprm[0, 2])
    g = float(-model.opt.gravity[2])
    return RobotParams(
        M=M,
        l=float(com[2]),
        I_b=float(I_body[1, 1]),
        m_w=m_w,
        I_w=I_w,
        r=float(model.geom_size[model.geom("wheel_l").id][0]),
        d=d,
        tau_max=tau_max,
        k_emf=2 * float(model.actuator_gainprm[0, 0]) / w0,
        g=g,
        extra={"com_x": float(com[0]), "no_load_speed": w0},
    )

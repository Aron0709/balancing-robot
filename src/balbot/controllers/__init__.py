"""Balancing controllers: cascaded PID, discrete LQR, constrained linear MPC and a traction-aware adaptive LQR."""

from balbot.controllers.adaptive import AdaptiveFeatures, AdaptiveLQR, MotorFrictionParams
from balbot.controllers.base import Controller, Reference
from balbot.controllers.lqr import LQRController, dlqr
from balbot.controllers.mpc import MPCController
from balbot.controllers.pid import PIDController, PIDGains

__all__ = [
    "AdaptiveFeatures",
    "AdaptiveLQR",
    "Controller",
    "LQRController",
    "MPCController",
    "MotorFrictionParams",
    "PIDController",
    "PIDGains",
    "Reference",
    "dlqr",
]

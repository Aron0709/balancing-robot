"""Common controller interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Reference:
    """Set-point for the planar controller.

    ``x`` is the desired axle position (integrated from the velocity command by
    the simulator), ``v`` the desired forward speed.
    """

    x: float = 0.0
    v: float = 0.0


class Controller(Protocol):
    """A balancing controller producing the *total* wheel torque [N m]."""

    name: str
    dt: float

    def reset(self) -> None:
        """Clear internal state (integrators, warm starts)."""

    def __call__(self, s: np.ndarray, ref: Reference) -> float:
        """Return the commanded total wheel torque for estimated state ``s``."""
        ...

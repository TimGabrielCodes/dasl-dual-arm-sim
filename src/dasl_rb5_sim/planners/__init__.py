"""Cartesian target planners for simulated RB5 arms."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class PlannerInput:
    """Independent observation supplied to a Cartesian planner.

    Cartesian coordinates use the individual RB5 base frame.
    Positions are expressed in meters.
    Joint angles are expressed in radians.
    """

    side: str
    dt_s: float
    current_m: np.ndarray
    goal_m: np.ndarray
    joints_rad: np.ndarray


class Planner(Protocol):
    """Public interface for researcher-defined planners."""

    def plan(self, state: PlannerInput) -> np.ndarray:
        """Return a finite XYZ target in meters, shape (3,)."""
        ...

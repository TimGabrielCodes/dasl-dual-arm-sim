"""Python policies for both simulated RB-Y1 leaders."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Action:
    """Absolute joint targets in radians, left row first."""

    targets_rad: np.ndarray
    clutches: tuple[bool, bool] = (True, True)


class Policy(Protocol):
    """Interface for researcher-provided control policies."""

    def __call__(self, observation: dict) -> Action:
        """Propose one command from a detached simulation snapshot."""
        ...


def policy_step(sim, policy: Policy, *, recover=False):
    """Advance one interval using a researcher-provided policy.

    Only request recovery for a corrected command.
    """

    # Obtain an independent observation of the simulation.
    action = policy(sim.observe())

    # Validate the policy's return type.
    if not isinstance(action, Action):
        raise TypeError("Policy must return Action")

    # Reuse the simulator's existing validation and recovery.
    advance = sim.recover if recover else sim.step

    return advance(
        action.targets_rad,
        clutches=action.clutches,
    )

"""RB5 base-frame kinematics.

Joint inputs and increments use degrees.
Cartesian positions use millimeters.
"""

from copy import deepcopy
from typing import Protocol

import numpy as np

from ._teleop.kinematics import RB5Model


class RB5Kinematics(Protocol):
    """Interface for custom RB5 kinematics implementations."""

    def tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Return XYZ in mm and a 3x3 rotation."""
        ...

    def jacobian(self, q) -> np.ndarray:
        """Return the 6x6 Jacobian per joint radian."""
        ...

    def predict(
        self,
        q,
        dp_mm,
        jac=None,
        dyaw_deg=0.0,
    ) -> np.ndarray:
        """Return six joint increments in degrees."""
        ...

    def shoulder_margin(self, q) -> float:
        """Return signed shoulder margin in mm."""
        ...


class DefaultKinematics(RB5Model):
    """Expose the original RB5 model through the factory API."""

    def __init__(self, side):
        super().__init__(np.zeros(3))
        self.side = side


def checked(value, shape, name):
    """Validate numerical results from custom models."""

    a = np.array(value, dtype=float, copy=True)

    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(
            f"{name} must be finite with shape {shape}"
        )

    return a


class CheckedKinematics:
    """Validate custom kinematics before using their results."""

    def __init__(self, model: RB5Kinematics):

        for name in (
            "tcp",
            "jacobian",
            "predict",
            "shoulder_margin",
        ):
            if not callable(getattr(model, name, None)):
                raise TypeError(
                    f"Missing kinematics method {name}"
                )

        self.model = deepcopy(model)

    def tcp(self, q):
        p, r = self.model.tcp(q.copy())

        r = checked(r, (3, 3), "rotation")

        if np.linalg.det(r) <= 0 or not np.allclose(
            r.T @ r,
            np.eye(3),
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError("Invalid TCP rotation")

        return checked(p, (3,), "TCP"), r

    def jacobian(self, q):
        return checked(
            self.model.jacobian(q.copy()),
            (6, 6),
            "Jacobian",
        )

    def predict(self, q, dp_mm, jac=None, dyaw_deg=0.0):

        matrix = None if jac is None else jac.copy()

        dq = self.model.predict(
            q.copy(),
            np.copy(dp_mm),
            matrix,
            dyaw_deg,
        )

        return checked(dq, (6,), "joint increments")

    def shoulder_margin(self, q):
        return checked(
            self.model.shoulder_margin(q.copy()),
            (),
            "margin",
        ).item()

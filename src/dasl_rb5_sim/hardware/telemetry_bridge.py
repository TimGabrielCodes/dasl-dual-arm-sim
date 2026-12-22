"""Apply validated RB5 telemetry to simulated follower joints only.

Offline visualization adapter. No RBPodo or hardware imports.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .telemetry import RB5Telemetry
from .telemetry_validator import RB5TelemetryValidator


class RB5TelemetryBridge:
    """Map independent left/right telemetry onto MuJoCo followers."""

    def __init__(self, sim) -> None:
        self.sim = sim
        self.joint_ids = {}
        self.qpos_addresses = {}
        self.validators = {}

        for arm in sim.arms:
            side = arm.side
            if side not in {"left", "right"}:
                raise ValueError(f"Unexpected arm side: {side}")

            ids = np.asarray(arm.follower, dtype=int)
            if ids.shape != (6,):
                raise ValueError(
                    f"{side}: expected six follower joints, got {ids.shape}"
                )

            if np.any(ids < 0) or np.any(ids >= sim.model.njnt):
                raise ValueError(f"{side}: invalid joint IDs")

            if any(sim.model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE for j in ids):
                raise ValueError(f"{side}: expected six hinge joints")

            if not np.all(sim.model.jnt_limited[ids]):
                raise ValueError(f"{side}: follower joints need finite limits")

            limits = tuple(tuple(float(v) for v in sim.model.jnt_range[j]) for j in ids)

            self.joint_ids[side] = ids
            self.qpos_addresses[side] = sim.model.jnt_qposadr[ids]
            self.validators[side] = RB5TelemetryValidator(
                joint_limits_rad=limits,
                max_age_s=0.25,
            )

        if set(self.joint_ids) != {"left", "right"}:
            raise ValueError("Both follower arms are required")

        all_addresses = np.concatenate(list(self.qpos_addresses.values()))
        if len(np.unique(all_addresses)) != 12:
            raise ValueError("Follower joint mappings overlap")

    def apply(self, sample: RB5Telemetry, *, now: float):
        """Apply one valid sample, otherwise preserve the pose."""
        if sample.arm not in self.validators:
            raise ValueError(f"Unknown arm: {sample.arm}")

        result = self.validators[sample.arm].validate(sample, now=now)
        if not result.valid:
            return result

        addresses = self.qpos_addresses[sample.arm]
        positions = np.asarray(sample.joint_positions_rad, dtype=float)

        self.sim.data.qpos[addresses] = positions
        mj.mj_forward(self.sim.model, self.sim.data)
        return result

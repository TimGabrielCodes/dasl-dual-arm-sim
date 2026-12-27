"""The only path from an approved command to a servo backend.

Default: disabled (dry run). A disabled sender records the intended command
and never calls the backend. Enabling requires an explicit constructor flag.

The backend is any object with send_servo(xyz_mm, rpy_deg). In the physical
script it is Taeuk's teleop.rb5.RB5; in simulation it is a simulated actuator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dasl_rb5_sim.safety.command_gate import Approval, _ISSUER


class InvalidApproval(RuntimeError):
    """The command did not carry a gate approval issued by CommandGate."""


@dataclass
class SenderRecord:
    side: str
    target_mm: tuple
    transmitted: bool


@dataclass
class ServoSender:
    backend: object
    enabled: bool = False
    records: list = field(default_factory=list)

    @property
    def transmitted_count(self) -> int:
        return sum(1 for r in self.records if r.transmitted)

    def send(self, approval: Approval, rpy_deg) -> bool:
        if not isinstance(approval, Approval) or approval._issuer is not _ISSUER:
            raise InvalidApproval("command was not approved by CommandGate")

        target = np.asarray(approval.target_mm, dtype=float)
        rpy = np.asarray(rpy_deg, dtype=float)
        if rpy.shape != (3,) or not np.isfinite(rpy).all():
            raise InvalidApproval("orientation invalid")

        if not self.enabled:
            self.records.append(SenderRecord(approval.side, approval.target_mm, False))
            return False

        self.backend.send_servo(target.copy(), rpy.copy())
        self.records.append(SenderRecord(approval.side, approval.target_mm, True))
        return True

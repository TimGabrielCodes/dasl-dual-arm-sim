"""Offline decision layer for simultaneous two-follower operation.

Nothing here sends a command, opens a connection or changes a limit. The physical
application is single-stream today (one active arm per run); this module is the
decision core a dual-arm loop would use, reviewed separately before any wiring.

Rules:
  * Each engaged arm's proposal is checked on its own (envelope, measured and predicted
    stop margins, single-arm clearance) with the same checks as single-arm operation.
  * The engaged arms' proposals are then checked together (joint clearance with both
    arms moving at once, GeometryGate.validate_pair). An arm that is not engaged is held still.
  * Any reason from any arm, or from the joint check, holds BOTH engaged arms. Neither
    proposal is sent (coordinated hold). A fault on either arm stops both (coordinated stop).
"""

from __future__ import annotations

from dataclasses import dataclass

DUAL_ARMS = ("left", "right")


@dataclass(frozen=True)
class DualDecision:
    send: bool            # True only when both engaged proposals may go out together
    reasons: tuple        # every reason, prefixed by the arm it came from
    hold: tuple           # arms held this cycle (empty when send is True)


def decide_dual(per_arm_reasons, joint_reason=None):
    """Combine per-arm reasons and the joint-clearance reason into one decision.

    per_arm_reasons: {side: [reason, ...]} for each engaged arm (empty list = passed).
    joint_reason: reason string from the joint check, or None when it passed.
    """
    reasons = []
    for side in sorted(per_arm_reasons):
        for r in per_arm_reasons[side]:
            reasons.append(f"{side}: {r}")
    if joint_reason:
        reasons.append(f"joint: {joint_reason}")
    if reasons:
        return DualDecision(False, tuple(reasons), tuple(sorted(per_arm_reasons)))
    return DualDecision(True, (), ())


def validate_dual(envelope, q_deg, dq_by_side):
    """Check the engaged arms' proposals together.

    envelope: a DualEnvelope (its .gate is the GeometryGate used for the joint check).
    q_deg: measured joints {side: deg6} for both arms.
    dq_by_side: {side: dq6 in degrees} for the ENGAGED arms only. Other arms are held still.
    """
    per_arm = {}
    for side, dq in dq_by_side.items():
        info = envelope.candidate(q_deg, side, dq)
        found = []
        for key in ("measured_stop", "predicted_stop", "envelope", "clearance"):
            if info.get(key):
                found.append(info[key])
        per_arm[side] = list(dict.fromkeys(found))

    joint = None
    try:
        envelope.gate.validate_pair(dq_by_side)
    except RuntimeError as exc:
        joint = str(exc)
    return decide_dual(per_arm, joint)

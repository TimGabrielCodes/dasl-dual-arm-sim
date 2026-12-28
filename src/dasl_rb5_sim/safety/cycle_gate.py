"""Gate inputs for one control cycle, built the same way by every loop.

The physical loop (examples/dual_cb06_cartesian_async.py) and the live shadow
(examples/physical_rectangular_shadow.py) both build their CommandGate inputs
here, from the same envelope verdict. Neither loop assembles GateInputs by hand,
so a field can no longer be set in one loop and forgotten in the other.

Nothing here sends a command or reads hardware.
"""

from dasl_rb5_sim.safety.command_gate import GateInputs


def envelope_fields(info):
    """Map a DualEnvelope.candidate() verdict onto the gate's envelope fields."""
    return dict(
        measured_stop=info["measured_stop"],
        predicted_stop=info["predicted_stop"],
        envelope_reason=info["envelope"],
        clearance_reason=info["clearance"],
    )


def build_gate_inputs(
    *,
    side,
    target_mm,
    dq_deg,
    max_dq_deg,
    telemetry_age_s,
    max_age_s,
    tracking_error_deg,
    tracking_tol_deg,
    controller_faults,
    interlock_allowed,
    interlock_reason,
    envelope_info,
    leader_reason=None,
    late_gap_s=None,
    max_gap_s=0.03,
):
    """The single construction point for CommandGate inputs."""
    return GateInputs(
        side=side,
        target_mm=target_mm,
        dq_deg=dq_deg,
        max_dq_deg=max_dq_deg,
        telemetry_age_s=telemetry_age_s,
        max_age_s=max_age_s,
        tracking_error_deg=tracking_error_deg,
        tracking_tol_deg=tracking_tol_deg,
        controller_faults=tuple(controller_faults),
        interlock_allowed=interlock_allowed,
        interlock_reason=interlock_reason,
        leader_reason=leader_reason,
        late_gap_s=late_gap_s,
        max_gap_s=max_gap_s,
        **envelope_fields(envelope_info),
    )

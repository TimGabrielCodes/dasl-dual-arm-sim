"""Shared CB06 addresses, orientation and paired telemetry reader."""
import time
import numpy as np
from dasl_rb5_sim.hardware.cb06_health import controller_state_reasons

IPS = {
    "left": "10.0.2.6",
    "right": "10.0.2.7",
}


L = np.array([
    [0., 1., 0.],
    [-1., 0., 0.],
    [0., 0., 1.],
])


def read_pair(channels, active=None):
    """Read and validate both physical controllers."""

    q, states = {}, {}
    started = time.monotonic()

    for side, channel in channels.items():
        packet = channel.request_data(0.05)

        if packet is None:
            raise RuntimeError(f"{side}: telemetry timeout")

        d = packet.sdata
        state = int(d.robot_state)

        state_reasons = controller_state_reasons(d)

        speed = float(d.default_speed)

        if (
            state_reasons
            or not 0 < speed <= 0.100001
            or state not in ((1, 3) if side == active else (1,))
        ):
            raise RuntimeError(
                f"{side}: controller not ready; "
                f"state={state}, reasons={state_reasons}, speed={speed}"
            )

        measured = np.asarray(
            d.jnt_ang, dtype=float
        ).reshape(-1).copy()

        reference = np.asarray(
            d.jnt_ref, dtype=float
        ).reshape(-1).copy()

        if (
            measured.shape != (6,)
            or reference.shape != (6,)
            or not np.isfinite(measured).all()
            or not np.isfinite(reference).all()
            or max(abs(measured - reference))
            > (0.5 if side == active else 0.1)
        ):
            raise RuntimeError(f"{side}: invalid tracking feedback")

        q[side], states[side] = measured, state

    if time.monotonic() - started > 0.15:
        raise RuntimeError("Slow paired telemetry read")

    return q, states

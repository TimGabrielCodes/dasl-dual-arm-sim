"""Single source of the verified per-arm TCP configuration.

Values were confirmed directly on the controllers with the port-5000 getters
get_tcp_info and get_tfc_info (read-only), and re-confirmed after the restart.
Flange-frame offset in mm, zero orientation offset for both arms:

    LEFT  10.0.2.6: (0, -187, -40) mm
    RIGHT 10.0.2.7: (0, 0, 0) mm

The provisional offset in configs/real.yaml is NOT used for either arm.

Startup bias: the physical application's FK check compares the controller's
TCP with the model at the same pose and keeps the difference as a bias. The
left arm measures a stable 1.8 mm difference (see docs/tcp_agreement.md). The
bias is recomputed at each startup and must stay within the same limits the
physical application uses (5 mm position, 0.025 orientation).
"""

from __future__ import annotations

import numpy as np

ARM_IPS = {"left": "10.0.2.6", "right": "10.0.2.7"}

VERIFIED_OFFSET_MM = {
    "left": np.array([0.0, -187.0, -40.0]),
    "right": np.zeros(3),
}
VERIFIED_ROTATION_OFFSET = {"left": 0.0, "right": 0.0}

# Same limits as the physical application (configs/real.yaml safety section).
MAX_FK_ERROR_MM = 5.0
MAX_ORIENTATION_ERROR = 0.025
OFFSET_RECONFIRM_TOL_MM = 0.5


class TcpConfigError(RuntimeError):
    """A controller's TCP configuration or FK agreement is outside the verified values."""


def verified_offset(side: str) -> np.ndarray:
    if side not in VERIFIED_OFFSET_MM:
        raise ValueError(f"unknown arm {side!r}")
    return VERIFIED_OFFSET_MM[side].copy()


def check_reconfirmed_offset(side: str, measured_offset_mm, measured_rotation_offset) -> None:
    """Raise if a reconfirmed controller offset differs from the verified value."""
    measured = np.asarray(measured_offset_mm, dtype=float).reshape(-1)
    if measured.shape != (3,) or not np.isfinite(measured).all():
        raise TcpConfigError(f"{side}: reconfirmed offset is not a finite 3-vector")
    if not np.isfinite(measured_rotation_offset) or abs(measured_rotation_offset) > 0.01:
        raise TcpConfigError(f"{side}: unsupported TCP orientation offset {measured_rotation_offset}")
    diff = np.linalg.norm(measured - VERIFIED_OFFSET_MM[side])
    if diff > OFFSET_RECONFIRM_TOL_MM:
        raise TcpConfigError(
            f"{side}: controller offset {np.round(measured, 3)} differs from verified "
            f"{VERIFIED_OFFSET_MM[side]} by {diff:.3f} mm"
        )


def startup_bias(side: str, model_tcp_mm, model_rotation, controller_tcp_mm, controller_rpy_deg):
    """Bias = controller TCP minus model TCP at the same pose, with the physical limits.

    model_rotation is the model's rotation matrix; controller_rpy_deg is the
    controller's orientation as zyx angles. Returns the 3-vector bias in mm.
    Raises TcpConfigError when the pose disagrees beyond the physical limits.
    """
    from dasl_rb5_sim._teleop.kinematics import rot_zyx

    bias = np.asarray(controller_tcp_mm, float) - np.asarray(model_tcp_mm, float)
    if not np.isfinite(bias).all():
        raise TcpConfigError(f"{side}: non-finite FK bias")
    if np.linalg.norm(bias) > MAX_FK_ERROR_MM:
        raise TcpConfigError(f"{side}: DH/TCP mismatch {np.round(bias, 3)} mm")
    rot_error = np.linalg.norm(rot_zyx(*np.asarray(controller_rpy_deg, float)) - np.asarray(model_rotation))
    if rot_error > MAX_ORIENTATION_ERROR:
        raise TcpConfigError(f"{side}: controller FK orientation mismatch ({rot_error:.4f})")
    return bias


def read_startup_bias(side: str, ip: str, *, timeout_s: float = 0.2, attempts: int = 3, channel=None):
    """One read-only telemetry frame (port 5001) to compute this arm's FK bias.

    Returns (bias_mm, joints_deg) for the frame that was used. Raises TcpConfigError
    when no valid frame arrives or the pose disagrees beyond the physical limits.
    An injected channel (tests) is used and left open; otherwise one is opened and closed.
    """
    from dasl_rb5_sim._teleop.kinematics import RB5Model
    from dasl_rb5_sim.hardware.reqdata_reader import CompleteChannel

    owns = channel is None
    if owns:
        channel = CompleteChannel(ip, 5001)
    try:
        for _ in range(attempts):
            packet = channel.request_data(timeout_s)
            if packet is None:
                continue
            sdata = packet.sdata
            q = np.asarray(sdata.jnt_ang, dtype=float).reshape(-1)
            tcp = np.asarray(sdata.tcp_pos, dtype=float).reshape(-1)
            if q.shape != (6,) or tcp.shape != (6,) or not (np.isfinite(q).all() and np.isfinite(tcp).all()):
                continue
            p, R = RB5Model(verified_offset(side)).tcp(q)
            return startup_bias(side, p, R, tcp[:3], tcp[3:6]), q
        raise TcpConfigError(f"{side}: no valid telemetry frame for the FK bias")
    finally:
        if owns:
            channel.close()

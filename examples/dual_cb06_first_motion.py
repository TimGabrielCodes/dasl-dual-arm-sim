"""Supervised sequential physical RB5 commissioning test."""

import time

import mujoco as mj
import numpy as np
import rbpodo as rb

from dasl_rb5_sim.simulation import Simulation
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
from dasl_rb5_sim.hardware.joint_coordinates import (
    cb06_to_simulation_radians,
)
from dasl_rb5_sim.safety.teleop_validation import (
    validate_teleop_step,
)
from dasl_rb5_sim._teleop.kinematics import RB5Model
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.paths import REPO
from dasl_rb5_sim.hardware.cb06_health import controller_state_reasons

IPS = {
    "left": "10.0.2.6",
    "right": "10.0.2.7",
}

EXPECTED = {
    "left": np.array([197.74998474121094, -48.557830810546875, -87.73768615722656, -20.1030216217041, 18.466604232788086, 238.40419006347656]),
    "right": np.array([157.4497528076172, 66.76554870605469, 90.16838073730469, 340.5400695800781, 161.8882293701172, -165.3009490966797]),
}

# Small bounded shoulder movement; no wrist motion.
STEP = np.array([0., 0.25, 0., 0., 0., 0.])


def main():
    raise SystemExit(
        "DISABLED: this legacy script can move the physical RB5 without the "
        "shared safety gate. Use examples/dual_cb06_cartesian_async.py, which "
        "keeps transmission off by default. Source kept for reference only."
    )
    sim = Simulation(
        workstation=DASLWorkstation(),
        workstation_clearance=0.020,
    )

    bridge = RB5TelemetryBridge(sim)
    trial = mj.MjData(sim.model)

    settings, _ = load_settings(
        REPO / "configs/real.yaml", real=True
    )

    watch = Watch(settings.safety)
    model = RB5Model(np.zeros(3))

    data = {
        side: rb.CobotData(ip)
        for side, ip in IPS.items()
    }

    expected = {
        side: q.copy()
        for side, q in EXPECTED.items()
    }

    def read_pair(active=None):
        positions = {}
        states = {}

        for side, channel in data.items():
            packet = channel.request_data(0.05)

            if packet is None:
                raise RuntimeError(f"{side}: telemetry timeout")

            d = packet.sdata
            state = int(d.robot_state)

            state_reasons = controller_state_reasons(d)

            if (
                state_reasons
                or not 0 < float(d.default_speed) <= 0.100001
                or state not in (
                    (1, 3) if side == active else (1,)
                )
            ):
                raise RuntimeError(
                    f"{side}: controller not ready; "
                    f"state={state}, reasons={state_reasons}"
                )

            q = np.asarray(d.jnt_ang, dtype=float).copy()
            ref = np.asarray(d.jnt_ref, dtype=float).copy()

            if (
                q.shape != (6,)
                or ref.shape != (6,)
                or not np.isfinite([q, ref]).all()
            ):
                raise RuntimeError("Invalid joint data")

            tolerance = 0.5 if side == active else 0.1

            if np.max(np.abs(q - ref)) > tolerance:
                raise RuntimeError(
                    f"{side}: tracking mismatch"
                )

            positions[side] = q
            states[side] = state

        return positions, states

    def validate_geometry(positions, side, dq):
        for arm, raw in positions.items():

            # Wrap only for MuJoCo, not hardware commands.
            sim.data.qpos[bridge.qpos_addresses[arm]] = (
                cb06_to_simulation_radians(raw)
            )

            target = raw + dq if arm == side else raw

            for q in (raw, target):
                reason = watch.stop_reason(
                    watch.margins(q, model)
                )

                if reason:
                    raise RuntimeError(f"{arm}: {reason}")

        mj.mj_forward(sim.model, sim.data)

        accepted, reason = validate_teleop_step(
            sim,
            trial,
            bridge.qpos_addresses,
            side,
            np.radians(dq),
            bridge.joint_ids,
            max_step_deg=0.05,
        )

        if reason or accepted is None:
            raise RuntimeError(reason or "Geometry rejected")

    robots = {}
    collectors = {}

    for side in IPS:
        current, _ = read_pair()

        for arm in IPS:
            if np.max(
                np.abs(current[arm] - expected[arm])
            ) > 0.10:
                raise RuntimeError(
                    f"{arm}: starting pose has changed"
                )

        validate_geometry(current, side, STEP)

        print("\nCurrent physical positions:")
        for arm, q in current.items():
            print(arm.upper(), q.round(3))

        print(
            f"{side.upper()} target:",
            (current[side] + STEP).round(3),
        )

        confirmation = input(
            f"Check pendant poses and cell safety. "
            f"Type MOVE {side.upper()}: "
        )

        if confirmation != f"MOVE {side.upper()}":
            return

        if not robots:
            robots = {
                arm: rb.Cobot(ip)
                for arm, ip in IPS.items()
            }

            collectors = {
                arm: rb.ResponseCollector()
                for arm in IPS
            }

        for arm in IPS:
            result, state = robots[arm].get_robot_state(
                collectors[arm], timeout=0.5
            )
            collectors[arm].error().throw_if_not_empty()

            if (
                not result.is_success()
                or state != rb.RobotState.Idle
            ):
                raise RuntimeError(f"{arm}: not idle")

        q0, _ = read_pair()

        for arm in IPS:
            if np.max(
                np.abs(q0[arm] - current[arm])
            ) > 0.05:
                raise RuntimeError("Pose changed during confirmation")

        target = q0[side] + STEP
        validate_geometry(q0, side, STEP)

        try:
            # REAL physical command, using raw CB06 angles.
            result = robots[side].move_j(
                collectors[side],
                target,
                2.0,
                5.0,
                timeout=0.5,
                return_on_err=True,
            )

            collectors[side].error().throw_if_not_empty()

            if not result.is_success():
                raise RuntimeError("Move not acknowledged")

            deadline = time.monotonic() + 8.0

            while time.monotonic() < deadline:
                actual, states = read_pair(active=side)

                for arm in IPS:
                    begin = q0[arm]
                    end = target if arm == side else begin

                    if (
                        np.any(actual[arm] < np.minimum(begin, end) - 0.1)
                        or np.any(actual[arm] > np.maximum(begin, end) + 0.1)
                    ):
                        raise RuntimeError(
                            f"{arm}: unexpected movement"
                        )

                validate_geometry(
                    actual, side, np.zeros(6)
                )

                if (
                    states[side] == 1
                    and np.max(
                        np.abs(actual[side] - target)
                    ) <= 0.05
                ):
                    expected = {
                        arm: q.copy()
                        for arm, q in actual.items()
                    }

                    print(
                        f"{side.upper()} PHYSICAL MOVE VERIFIED:",
                        (actual[side] - q0[side]).round(3),
                        flush=True,
                    )
                    break

                time.sleep(0.02)

            else:
                raise TimeoutError("Target not reached")

        except BaseException:
            for arm in IPS:
                try:
                    robots[arm].task_stop(
                        collectors[arm],
                        timeout=0.5,
                        return_on_error=True,
                    )
                except Exception as exc:
                    print(arm, "Software stop failed:", exc)

            print("Inspect both controllers before continuing.")
            raise

    print("\nBOTH PHYSICAL RB5 MOVEMENTS VERIFIED")


if __name__ == "__main__":
    main()

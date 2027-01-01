from types import SimpleNamespace
import numpy as np
from .common import SIDES

MAX_STEP_DEG = 0.05
MAX_SAMPLES_PER_ARM = 20000

def vector(value, label):
    """Validate a six-joint CB06 angle vector in degrees."""
    q = np.asarray(value, dtype=float)

    if q.shape != (6,):
        raise ValueError(
            f"{label}: expected six joint angles, got {q.shape}"
        )

    if not np.isfinite(q).all():
        raise ValueError(
            f"{label}: non-finite joint angle"
        )

    return q


def configure_bare_frame(clearance):
    """Verify the existing bare-frame collision configuration.

    The launcher already supports tabletop_approach=False.
    Therefore tabletop_exclusion must NOT be present.

    We do not delete collision pairs, alter thresholds, or
    modify the production model.
    """
    model = clearance.scene.model
    monitor = clearance.scene.workstation_monitor

    if monitor is None:
        raise RuntimeError(
            "Missing workstation collision monitor"
        )

    names = {
        model.geom(i).name
        for i in range(model.ngeom)
    }

    if "tabletop_exclusion" in names:
        raise RuntimeError(
            "Bare-frame model unexpectedly contains "
            "tabletop_exclusion"
        )

    if not monitor.pairs:
        raise RuntimeError(
            "No workstation collision pairs configured"
        )

    frame_names = {
        model.geom(int(b)).name
        for _, b, _, _ in monitor.pairs
    }

    required = {
        "shoulder_crossbeam",
        "shoulder_crossbeam_upper",
        "left_mounting_plate",
        "right_mounting_plate",
    }

    missing = required - frame_names

    if missing:
        raise RuntimeError(
            "Missing required frame geometries: "
            f"{sorted(missing)}"
        )

    if clearance.gate is None:
        raise RuntimeError(
            "Missing MuJoCo geometry gate"
        )

    counts = {}

    for _, _, _, _, label in clearance.gate.pairs:
        counts[label] = counts.get(label, 0) + 1

    required_categories = (
        "Inter-arm clearance",
        "Workstation clearance",
        "RB5 self-contact",
    )

    for label in required_categories:
        if counts.get(label, 0) == 0:
            raise RuntimeError(
                f"Missing collision category: {label}"
            )

    print("\n===== ACTIVE BARE-FRAME COLLISION MODEL =====")
    print("Tabletop exclusion: ABSENT")
    print("Supporting frame: PRESENT")
    print(f"Frame geometries: {len(frame_names)}")

    print("\nCollision checks:")

    for label, count in sorted(counts.items()):
        print(f"  {label}: {count}")

    print("\nSupporting-frame geometries:")

    for name in sorted(frame_names):
        print(f"  {name}")

    return clearance


def observations(positions):
    """Build the observation objects expected by the launcher."""
    return {
        side: SimpleNamespace(
            q=positions[side].copy()
        )
        for side in SIDES
    }


def check_joint_limits(clearance, positions):
    """Check both arms against the existing MuJoCo joint limits."""
    model = clearance.scene.model
    bridge = clearance.bridge

    for side in SIDES:
        q_deg = vector(
            positions[side],
            f"{side} joints",
        )

        q_rad = clearance.convert(q_deg)

        joint_ids = bridge.joint_ids[side]
        limits = model.jnt_range[joint_ids]

        if np.any(q_rad < limits[:, 0]):
            raise RuntimeError(
                f"{side}: below MuJoCo joint limits"
            )

        if np.any(q_rad > limits[:, 1]):
            raise RuntimeError(
                f"{side}: above MuJoCo joint limits"
            )


def validate_serial_path(clearance, initial, targets):
    """Validate left movement first, followed by right movement.

    The other arm remains stationary during each phase.

    Every step is checked using the launcher's existing
    collision validation, with at most 0.05 degrees of
    joint travel per sample.
    """
    positions = {
        side: initial[side].copy()
        for side in SIDES
    }

    check_joint_limits(clearance, positions)
    check_joint_limits(clearance, targets)

    print("\nChecking initial stationary configuration...")

    clearance.validate(
        observations(positions),
        {},
    )

    print("PASS: initial stationary configuration")

    for side in SIDES:
        start = positions[side].copy()
        target = targets[side].copy()

        delta = target - start

        largest_delta = float(
            np.max(np.abs(delta))
        )

        steps = max(
            1,
            int(
                np.ceil(
                    largest_delta / MAX_STEP_DEG
                )
            ),
        )

        if steps > MAX_SAMPLES_PER_ARM:
            raise RuntimeError(
                f"{side}: {steps} samples exceed "
                f"maximum {MAX_SAMPLES_PER_ARM}"
            )

        print(
            f"\n===== {side.upper()} READY-POSE PATH =====",
            flush=True,
        )

        print("Start (deg):", start)
        print("Target (deg):", target)
        print(
            f"Maximum joint travel: "
            f"{largest_delta:.3f} deg"
        )
        print(f"Samples: {steps}", flush=True)

        previous = start.copy()

        for index in range(1, steps + 1):
            fraction = index / steps

            candidate = (
                start + fraction * delta
            )

            increment = (
                candidate - previous
            )

            # Validate movement from the current measured-state
            # representation to the next interpolated pose.
            #
            # The other follower remains stationary.
            clearance.validate(
                observations(positions),
                {side: increment},
            )

            positions[side] = candidate.copy()

            # Check the resulting stationary configuration.
            clearance.validate(
                observations(positions),
                {},
            )

            previous = candidate

            if (
                index % 500 == 0
                or index == steps
            ):
                print(
                    f"  Validated {index}/{steps}",
                    flush=True,
                )

        print(
            f"PASS: {side} sampled path",
            flush=True,
        )

    return positions

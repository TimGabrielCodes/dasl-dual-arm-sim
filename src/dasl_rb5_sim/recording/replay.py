"""Fixed-step replay of RB-Y1 diagnostic recordings."""

import csv
import time

from pathlib import Path

import numpy as np


def load(path, sim):
    """Load and validate an entire leader recording."""

    # Obtain joint ordering from the active simulation.
    ids = [
        int(i)
        for arm in sim.arms
        for i in arm.leader
    ]

    names = [
        sim.model.joint(i).name
        for i in ids
    ]

    bounds = sim.model.jnt_range[ids]

    keys = [
        "time_s",
        "read_ms",
        "left_button",
        "right_button",
        *names,
        "issue",
    ]

    frames = []

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as f:

        rows = csv.DictReader(f)

        if sorted(rows.fieldnames or []) != sorted(keys):
            raise ValueError(
                "Expected a leader diagnostic CSV "
                "with 14 named joints"
            )

        for line, row in enumerate(rows, 2):

            try:
                # Reject incomplete or flagged measurements.
                if (
                    None in row
                    or None in row.values()
                    or row["issue"].strip()
                ):
                    raise ValueError(
                        row["issue"] or "Incomplete frame"
                    )

                t = float(row["time_s"])

                if (
                    not np.isfinite(t)
                    or t < 0
                    or not 0 <= float(row["read_ms"]) <= 100
                ):
                    raise ValueError(
                        "Invalid timestamp or read latency"
                    )

                # Reject missing or non-monotonic samples.
                if frames and not (
                    0 < t - frames[-1][0] <= 0.1
                ):
                    raise ValueError(
                        "Non-increasing time or gap over 100 ms"
                    )

                # Restore both independent clutch states.
                buttons = tuple(
                    {"True": True, "False": False}[row[k]]
                    for k in keys[2:4]
                )

                # Convert recorded degrees to radians.
                q = np.deg2rad([
                    float(row[k])
                    for k in names
                ])

                valid = (
                    np.isfinite(q)
                    & (q >= bounds[:, 0])
                    & (q <= bounds[:, 1])
                )

                if not valid.all():
                    raise ValueError(
                        f"Invalid angle at "
                        f"{names[np.argmin(valid)]}"
                    )

                frames.append(
                    (t, q.reshape(2, 7), buttons)
                )

            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"CSV line {line}: {exc}"
                ) from exc

    # Require a released starting configuration.
    if not frames or any(frames[0][2]):
        raise ValueError(
            "Start with both buttons released"
        )

    return frames


def resample(frames, dt):
    """Resample recorded measurements onto the simulation clock.

    Joint angles use linear interpolation.
    Clutch buttons retain their most recent recorded state.
    """

    stamps, angles, buttons = zip(*frames)

    # Normalize the recording to start at zero.
    t = np.asarray(stamps, dtype=float) - stamps[0]

    if (
        dt <= 0
        or not np.isfinite(dt)
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid replay timing")

    # Include the final measurement.
    grid = np.arange(
        int(np.ceil(t[-1] / dt - 1e-10)) + 1
    ) * dt

    # Interpolate all fourteen leader joints independently.
    q = np.asarray(angles).reshape(len(t), 14)

    targets = np.stack(
        [
            np.interp(grid, t, col)
            for col in q.T
        ],
        axis=1,
    )

    targets = targets.reshape(-1, 2, 7)

    # Preserve the exact final requested configuration.
    targets[-1] = angles[-1]

    # Hold each physical clutch state until its next change.
    idx = np.searchsorted(
        t,
        grid + dt * 1e-10,
        side="right",
    ) - 1

    raw = np.asarray(buttons, dtype=bool)

    def transitions(b):
        return np.count_nonzero(
            b[1:] != b[:-1],
            axis=0,
        )

    # Never silently discard a physical clutch transition.
    if np.any(
        transitions(raw[idx]) != transitions(raw)
    ):
        raise ValueError(
            "Clutch event lost at this timestep. Use fixed mode."
        )

    return [
        (time_s, q, buttons[j])
        for time_s, q, j in zip(grid, targets, idx)
    ]


def replay_leaders(
    sim,
    path,
    *,
    realtime=False,
    timing="fixed",
):
    """Replay recorded RB-Y1 measurements.

    fixed:
        Advance once per recorded measurement.

    timestamp:
        Resample measurements onto the simulation clock.

    realtime:
        Pace execution according to the selected timeline.
    """

    path = Path(path)

    source = load(path, sim)

    if timing not in ("fixed", "timestamp"):
        raise ValueError("Unknown timing mode")

    frames = (
        source
        if timing == "fixed"
        else resample(source, sim.dt)
    )

    def advance(q, buttons, label):
        """Execute one validated control interval."""

        if not sim.is_running():
            raise RuntimeError(
                "Viewer closed before completion"
            )

        result = sim.step(
            q,
            clutches=buttons,
        )

        if not result["accepted"]:
            raise RuntimeError(
                f"{label} rejected: "
                f"{result['reason']}"
            )

        return result["observation"]

    # Align virtual leaders with the initial recording.
    # Both followers remain disengaged during alignment.
    first = frames[0][1]

    for _ in range(int(20 / sim.dt)):

        obs = advance(
            first,
            (False, False),
            "Alignment",
        )

        if np.max(
            np.abs(
                obs["leader_positions"] - first
            )
        ) < 1e-8:
            break

    else:
        raise RuntimeError(
            "Initial pose alignment failed"
        )

    poses = []
    tips = []

    start = time.monotonic()

    # Replay the original leader measurements.
    for i, (t, q, buttons) in enumerate(frames):

        # Match recorded wall-clock timing when visualizing.
        if realtime:
            time.sleep(
                max(
                    0,
                    start
                    + (t - frames[0][0])
                    - time.monotonic(),
                )
            )

        obs = advance(
            q,
            buttons,
            f"CSV line {i + 2}" if timing == "fixed" else f"Tick {i} at {t:.4f} s",
        )

        # Preserve accepted robot configurations.
        poses.append(sim.data.qpos.copy())

        tips.append(
            obs["follower_endpoints"]
        )

    stamps, targets, buttons = zip(*frames)

    return {
        "source": str(path.resolve()),
        "timing": timing,
        "source_time_s": np.array(
            [row[0] for row in source]
        ),
        "source_buttons": np.array(
            [row[2] for row in source]
        ),
        "source_targets_rad": np.stack(
            [row[1] for row in source]
        ),
        "leader_targets_rad": np.asarray(targets),
        "buttons": np.asarray(buttons),
        "follower_endpoints_m": np.asarray(tips),
        "qpos": np.asarray(poses),
        "dt": sim.dt,
        "time_s": np.arange(len(poses)) * sim.dt,
    }

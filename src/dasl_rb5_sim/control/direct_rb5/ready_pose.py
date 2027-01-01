"""Sequential startup using the running paired telemetry readers."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import SIDES
from .configuration import real_config
from .telemetry import check_observation
from .ready_path import (
    configure_bare_frame,
    validate_serial_path,
    observations,
)
from dasl_rb5_sim.hardware.tcp_config import ARM_IPS


def error(a, b):
    return float(np.max(np.abs(a - b)))


def require(q, expected, tol):
    for s in SIDES:
        if not error(q[s], expected[s]) <= tol:
            raise RuntimeError(
                f"{s}: unexpected joint position"
            )


def snapshot(pair, moving=None):
    obs = pair.latest()

    for s, o in obs.items():
        check_observation(
            s,
            o,
            time.monotonic(),
            active=s == moving,
        )

        if o.robot_state != 1 and s != moving:
            raise RuntimeError(
                f"{s}: expected idle"
            )

    return {
        s: obs[s].q.copy()
        for s in SIDES
    }


def stop(side, pair):
    """Request a controller stop and check fresh idle feedback."""

    import rbpodo as rb

    robot = rb.Cobot(ARM_IPS[side])

    ack = robot.task_stop(
        rb.ResponseCollector(),
        2.0,
    )

    if ack.type() != rb.ReturnType.Success:
        raise RuntimeError(
            "STOP NOT ACKNOWLEDGED"
        )

    after = time.monotonic()

    while time.monotonic() - after < 3:
        obs = pair.latest(for_shutdown=True)

        if all(
            o.received > after
            and o.robot_state == 1
            for o in obs.values()
        ):
            return

        time.sleep(.02)

    raise RuntimeError("STOP NOT VERIFIED")


def move(
    side,
    start,
    goal,
    pair,
    guard,
    settings,
    released,
):
    """Position one follower while monitoring both followers."""

    from .ready_driver import ReadyDriver

    st = real_config()["startup"]
    tol = st["tolerance_deg"]

    other = "right" if side == "left" else "left"

    driver = ReadyDriver(
        ARM_IPS[side],
        settings.servo,
    )

    def send():
        released()

        require(
            snapshot(pair),
            start,
            .05,
        )

        return driver.move_j(
            goal[side],
            st["speed_deg_s"],
            st["accel_deg_s2"],
            st["timeout_s"],
        )

    with ThreadPoolExecutor(max_workers=1) as pool:
        begin = progress = time.monotonic()
        best = error(start[side], goal[side])

        print(
            "Positioning",
            side,
            goal[side],
            flush=True,
        )

        try:
            future = pool.submit(send)

            while not future.done():
                released()

                q = snapshot(pair, side)

                guard.validate(
                    observations(q),
                    {},
                )

                if error(q[other], start[other]) > .05:
                    raise RuntimeError(
                        "Stationary arm moved"
                    )

                now = time.monotonic()

                remaining = error(
                    q[side],
                    goal[side],
                )

                if remaining < best - .02:
                    best, progress = remaining, now

                if (
                    now - begin > st["timeout_s"]
                    or (
                        remaining > tol
                        and now - progress > 8
                    )
                ):
                    raise RuntimeError(
                        "Positioning timeout or no progress"
                    )

                time.sleep(.02)

            if (
                time.monotonic() - begin > st["timeout_s"]
                or not future.result()[0]
            ):
                raise RuntimeError(
                    "Controller did not confirm completion"
                )

            deadline = (
                time.monotonic()
                + st["settle_s"]
            )

            while True:
                released()

                q = snapshot(pair)

                require(q, goal, tol)

                if error(q[other], start[other]) > .05:
                    raise RuntimeError(
                        "Stationary arm moved"
                    )

                guard.validate(
                    observations(q),
                    {},
                )

                if time.monotonic() >= deadline:
                    break

                time.sleep(.05)

        except BaseException:
            print(
                "Positioning fault. Requesting stop",
                side,
                flush=True,
            )

            stop(side, pair)
            raise


def prepare(
    pair,
    guard,
    settings,
    physical,
    released,
):
    """Validate and optionally execute left-then-right positioning."""

    st = real_config()["startup"]

    targets = {
        s: np.array(q, float)
        for s, q in st["poses"][st["pose"]].items()
    }

    configure_bare_frame(guard)

    start = snapshot(pair)
    tol = st["tolerance_deg"]

    for s in SIDES:
        print(
            s,
            "error deg",
            error(start[s], targets[s]),
            "target",
            targets[s],
        )

    plan = {
        s: (
            targets[s]
            if error(start[s], targets[s]) > tol
            else start[s]
        )
        for s in SIDES
    }

    validate_serial_path(
        guard,
        start,
        plan,
    )

    require(
        snapshot(pair),
        start,
        .05,
    )

    if not physical:
        print("Read-only validation complete")
        return

    if any(
        error(start[s], targets[s]) > tol
        for s in SIDES
    ):
        released()

        print(
            "Bare frame only. Clear both workspaces. "
            "Operator at E-stop."
        )

        print(
            "Ready speed",
            st["speed_deg_s"],
            "deg/s. LEFT then RIGHT.",
        )

        if input("Type MOVE to position: ") != "MOVE":
            return

    for s in SIDES:
        actual = snapshot(pair)

        require(
            actual,
            start,
            .05,
        )

        if error(actual[s], targets[s]) > tol:
            goal = {
                **actual,
                s: targets[s],
            }

            validate_serial_path(
                guard,
                actual,
                goal,
            )

            move(
                s,
                actual,
                goal,
                pair,
                guard,
                settings,
                released,
            )

            start = snapshot(pair)

            require(start, goal, tol)

        else:
            print(s, "already ready")

    require(
        snapshot(pair),
        targets,
        tol,
    )

    return targets

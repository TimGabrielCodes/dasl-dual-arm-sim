#!/usr/bin/env python3
"""Taeuk gripper controller adapted for DASL shared U2D2."""

import time

from dasl_rb5_sim._teleop import gripper as g
from dasl_rb5_sim._teleop import leader as l


# Existing Dynamixel Wizard configuration
OPEN = 2244
CLOSED = 4055

# Initial unloaded test parameters
CURRENT = 75
SPEED = 30
ACCEL = 20


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def clip(q):
    return min(CLOSED, max(OPEN, q))


class Motor(g.Motor):
    """Taeuk motor driver with DASL endpoint protection."""

    def write(self, item, value):
        check(
            self.id == 20,
            "Unexpected motor ID",
        )

        if item == g.GOAL_POSITION:
            check(
                abs(clip(value) - value) <= 2,
                "Goal outside travel",
            )

            value = clip(value)

        err = super().write(item, value)

        check(err is None, str(err))

    def trigger(self):
        """Read left trigger using the same serial connection."""

        raw, rc, err = self.ph.read4ByteTxRx(
            self.port,
            l.TOOL_ID_LEFT,
            132,
        )

        check(
            rc == self.ok and err == 0,
            f"Trigger read failed: {rc}, {err}",
        )

        t = raw >> 16

        check(
            0 <= t <= 1000,
            f"Invalid trigger {t}",
        )

        return t

    def position(self, active):
        s = self.state()

        check(
            s is not None
            and self.read(g.HARDWARE_ERROR) == 0,
            "Motor feedback fault",
        )

        check(
            self.read(g.TORQUE_ENABLE) == int(active),
            "Unexpected torque",
        )

        check(
            self.read(g.OPERATING_MODE)
            == (5 if active else 3),
            "Unexpected mode",
        )

        check(
            10 <= s[3] <= 14.8 and s[4] < 70,
            f"Voltage or temperature: {s}",
        )

        # Permit small encoder variations.
        # Commanded limits remain unchanged.
        check(
            abs(clip(s[2]) - s[2]) <= 2,
            f"Position out of range: {s[2]}",
        )

        return s[2]


class SharedTrigger(g.GripCommand):
    """Use Taeuk's trigger mapping inside his worker thread."""

    def __init__(self, motor, held):
        super().__init__(
            CLOSED,
            OPEN,
            clip(held),
            catch_frac=.01,
        )

        self.motor = motor
        self.last = self.goal
        self.anchor = held

        self.moved = time.monotonic()
        self.cycle = self.moved

    def update(self, unused):
        # One thread owns all U2D2 communication.
        pos = self.motor.position(True)
        t = self.motor.trigger()

        now = time.monotonic()

        check(
            now - self.cycle < .15,
            "Shared bus delay",
        )

        self.cycle = now

        # Stop if commanded movement produces no feedback.
        if (
            abs(pos - self.anchor) >= 4
            or abs(self.last - pos) <= 8
        ):
            self.anchor = pos
            self.moved = now

        check(
            now - self.moved < .5,
            "No encoder progress",
        )

        check(
            abs(self.last - pos) <= 32,
            "Excessive tracking error",
        )

        # Original Taeuk proportional mapping and catch.
        target, event = super().update(t / 1000)

        # Bounded movement for the initial physical test.
        step = max(
            self.last - 12,
            min(self.last + 12, target),
        )

        step = clip(
            max(pos - 24, min(pos + 24, step))
        )

        if abs(step - self.last) >= 2:
            self.last = step

        return self.last, event


def run(m):
    print("===== DASL TAEUK GRIPPER CONTROL =====")
    print("Gripper: ID 20")
    print("Trigger: LEFT / ID 129")
    print("Baud: 2000000")
    print("Open:", OPEN)
    print("Closed:", CLOSED)
    print("Worker: Taeuk GripperWorker")
    print("RB5 commands: DISABLED")

    check(
        m.read(g.MODEL_NUMBER) == 321
        and m.read((8, 1)) == 4,
        "Expected MX-106 at 2 Mbps",
    )

    check(
        (
            m.read((52, 4)),
            m.read((48, 4)),
        ) == (OPEN, CLOSED),
        "Wizard limits changed",
    )

    check(
        (m.read(g.VELOCITY_LIMIT) or 0) >= SPEED,
        "Velocity limit too low",
    )

    print(
        "\nID 20 position:",
        m.position(False),
        "Left trigger:",
        m.trigger(),
    )

    if input(
        "Empty gripper, hands clear. Type GRIP: "
    ) != "GRIP":
        return

    check(
        m.trigger() <= 50,
        "Release left trigger before starting",
    )

    pos = m.position(False)
    worker = None

    try:
        # Original Taeuk motor initialization.
        held, err = g.start_motor(
            m,
            pos,
            CURRENT,
            SPEED,
            ACCEL,
        )

        check(
            err is None and held is not None,
            str(err),
        )

        check(
            m.read(g.GOAL_CURRENT) == CURRENT,
            "Current cap not verified",
        )

        m.position(True)

        cmd = SharedTrigger(m, held)

        # Original Taeuk control worker.
        worker = g.GripperWorker(
            m,
            cmd,
            period_s=.02,
            deadband=2,
            fail_stop=1,
            low_voltage_stops=True,
            squeeze_ticks=0,
            goal_current=CURRENT,
        )

        print("\n===== GRIPPER ACTIVE =====")

        print(
            f"Slowly pull LEFT to "
            f"{1000*cmd.frac_of(cmd.goal):.0f} "
            "to catch. Ctrl+C stops."
        )

        worker.start()

        while worker.is_alive():
            for event in worker.events():
                print(event)

            row = worker.latest()

            if row:
                print(
                    f"goal={row['goal']} "
                    f"position={row['position']} "
                    f"current={row['current_mA']} mA"
                )

            time.sleep(.25)

        raise RuntimeError(
            worker.stop_reason or "Worker stopped"
        )

    finally:
        print("\n===== SHUTDOWN =====")

        if worker is not None:
            worker.stop_event.set()

            if worker.ident is not None:
                worker.join(1)

            check(
                not worker.is_alive(),
                "Worker stuck. Isolate gripper power.",
            )

        result = m.end_state()

        print("Shutdown (torque, mode):", result)

        check(
            result == (0, 3),
            "Shutdown not verified. Isolate gripper power.",
        )


if __name__ == "__main__":
    m = Motor(
        "/dev/rby1_leader_arm",
        dxl_id=20,
        baud=2_000_000,
    )

    try:
        check(
            m.port.setBaudRate(2_000_000),
            "Cannot open U2D2",
        )

        m.port.ser.exclusive = True

        run(m)

    except KeyboardInterrupt:
        print("Stopped")

    finally:
        if m.port.is_open:
            m.close()

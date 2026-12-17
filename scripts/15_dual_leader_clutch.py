"""DASL Script 15: Independent dual-leader clutch test.

Reuses Taeuk's Mapper.
Offline mapping only. No hardware commands.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
TAEUK = ROOT.parent / "rb5-lunchbox-packing"
sys.path.insert(0, str(TAEUK))

from teleop.mapping import Mapper
from teleop.kinematics import RB5Model


def namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(
            **{key: namespace(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return [namespace(item) for item in value]
    return value


class VirtualLeader:
    """Independent clutch and position state for one leader."""

    def __init__(self, name, settings, target):
        self.name = name
        self.mapper = Mapper(settings, target.copy())
        self.position = np.zeros(3)
        self.j6 = 0.0
        self.engaged = False
        self.target = target.copy()
        self.yaw = 0.0

    def clutch(self, pressed):
        if pressed and not self.engaged:
            # Re-anchor at the currently accepted target.
            self.mapper.target = self.target.copy()
            self.mapper.yaw = self.yaw
            self.mapper.engage(self.position, self.j6)

        self.engaged = pressed

    def move(self, displacement):
        self.position += np.asarray(displacement, dtype=float)

        if self.engaged:
            desired, yaw = self.mapper.desired(
                self.position, self.j6
            )
            self.target = np.asarray(desired, dtype=float).copy()
            self.yaw = float(yaw)

    def report(self):
        print(
            f"{self.name:5s} | "
            f"clutch={'ON ' if self.engaged else 'OFF'} | "
            f"target={np.round(self.target, 3)}"
        )


def main():
    config_path = TAEUK / "configs" / "sim.yaml"

    with config_path.open() as file:
        settings = namespace(yaml.safe_load(file))

    robot = RB5Model(np.zeros(3))
    ready = np.asarray(
        settings.ready_pose.joints_deg, dtype=float
    )

    tcp0, _ = robot.tcp(ready)
    tcp0 = np.asarray(tcp0, dtype=float)

    left = VirtualLeader("LEFT", settings, tcp0)
    right = VirtualLeader("RIGHT", settings, tcp0)

    print("\n===== DASL SCRIPT 15 =====")
    print("Independent dual-leader clutch test")
    print("Hardware commands: NONE\n")

    print("1. Initial targets")
    left.report()
    right.report()

    print("\n2. Engage both leaders")
    left.clutch(True)
    right.clutch(True)

    print("\n3. Move left leader upward 20 mm")
    left.move([0, 0, 20])
    left.report()
    right.report()

    np.testing.assert_allclose(
        right.target, tcp0, atol=1e-6
    )

    print("\n4. Release left clutch")
    left.clutch(False)
    held = left.target.copy()

    left.move([0, 0, 30])

    np.testing.assert_allclose(
        left.target, held, atol=1e-6
    )
    left.report()

    print("\n5. Move right leader upward 15 mm")
    right.move([0, 0, 15])
    right.report()

    np.testing.assert_allclose(
        left.target, held, atol=1e-6
    )

    print("\n6. Re-engage left clutch")
    left.clutch(True)

    # No jump should occur on re-engagement.
    left.move([0, 0, 0])

    np.testing.assert_allclose(
        left.target, held, atol=1e-6
    )

    print("\n7. Move left leader upward another 10 mm")
    left.move([0, 0, 10])
    left.report()
    right.report()

    print("\n===== RESULTS =====")
    print(
        "Left target displacement (mm):",
        np.round(left.target - tcp0, 3)
    )
    print(
        "Right target displacement (mm):",
        np.round(right.target - tcp0, 3)
    )
    print("Independent clutch tests: PASSED")
    print("Hardware commands: NONE")
    print("===================\n")


if __name__ == "__main__":
    main()

"""Test two independent Taeuk Mapper instances.

Offline test only:
- No RB-Y1A hardware access
- No commands to physical RB5 robots
- No inverse kinematics or collision checking
"""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TAEUK_REPO = ROOT.parent / "rb5-lunchbox-packing"

if not (TAEUK_REPO / "teleop" / "mapping.py").is_file():
    raise FileNotFoundError(
        f"Taeuk's mapping.py not found in {TAEUK_REPO}"
    )

# Import Taeuk's actual implementation.
sys.path.insert(0, str(TAEUK_REPO))
from teleop.mapping import Mapper  # noqa: E402


def test_settings():
    """Minimal settings for an isolated mapping test.

    These values are test fixtures, not approved hardware limits.
    """
    return NS(
        mapping=NS(
            scale=1.0,
            frame_yaw_deg=0.0,
            left_button="off",
            vertical_z_scale=1.0,
            rotate_deg_per_mm=0.0,
            rotate_max_lag_deg=0.0,
            accel_mm_s2=100.0,
            lock_azimuth=False,
        ),
        servo=NS(period_s=0.02),
        yaw=NS(enabled=False),
        range=NS(
            r_min_mm=100.0,
            r_max_mm=700.0,
            z_min_mm=0.0,
            z_max_mm=700.0,
            azimuth_min_deg=-180.0,
            azimuth_max_deg=180.0,
            r_max_by_z=None,
            r_min_by_z=None,
        ),
    )


def main():
    """Verify independent clutch-relative Cartesian targets."""

    settings = test_settings()

    # Separate follower targets in their respective base frames.
    follower_start = np.array([300.0, 0.0, 300.0])

    left = Mapper(settings, follower_start.copy())
    right = Mapper(settings, follower_start.copy())

    # Virtual leader positions, in millimeters.
    leader_start = np.array([0.0, 0.0, 0.0])

    # Establish independent clutch reference positions.
    left.engage(leader_start, 0.0)
    right.engage(leader_start, 0.0)

    # Move only the left virtual leader upward by 50 mm.
    left_input = np.array([0.0, 0.0, 50.0])
    right_input = leader_start.copy()

    left_target, _ = left.desired(left_input, 0.0)
    right_target, _ = right.desired(right_input, 0.0)

    np.testing.assert_allclose(
        left_target,
        [300.0, 0.0, 350.0],
        atol=1e-9,
    )

    np.testing.assert_allclose(
        right_target,
        follower_start,
        atol=1e-9,
    )

    # Now move only the right virtual leader in X.
    right_input = np.array([40.0, 0.0, 0.0])

    right_target, _ = right.desired(right_input, 0.0)

    np.testing.assert_allclose(
        right_target,
        [340.0, 0.0, 300.0],
        atol=1e-9,
    )

    np.testing.assert_allclose(
        left_target,
        [300.0, 0.0, 350.0],
        atol=1e-9,
    )

    print("\n===== DASL DUAL LEADER MAPPING =====")
    print("Implementation: Taeuk's teleop.mapping.Mapper")
    print("Mapper instances: 2")
    print("Left target (mm):", left_target)
    print("Right target (mm):", right_target)
    print("Independent mapping: PASSED")
    print("Hardware commands: NONE")
    print("====================================\n")


if __name__ == "__main__":
    main()

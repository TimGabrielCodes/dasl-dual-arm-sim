"""DASL Script 21 — Virtual RB-Y1 dual leader.

Purpose:
    Simulate two independent RB-Y1 leader arms using
    Taeuk's existing teleoperation implementation.

Features:
    - 14 virtual leader joints
    - Independent wrist forward kinematics
    - Independent clutch buttons
    - Independent gripper trigger inputs
    - Clutch release and re-engagement
    - Simulated communication failure

Simulation only.
No hardware connections or robot commands.
"""

import sys
from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


# ============================================================
# 1. Locate Taeuk's existing repository
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REPO = ROOT.parent / "rb5-lunchbox-packing"

URDF = REPO / "assets/leader_arm/model.urdf"

if not URDF.is_file():
    raise FileNotFoundError(
        f"Leader arm URDF not found: {URDF}"
    )

sys.path.insert(0, str(REPO))


# Reuse Taeuk's original implementations.
from teleop.leader import Clutch, JOINT_NAMES, LeaderModel
from teleop.kinematics import RB5Model
from teleop.mapping import Mapper
from teleop.settings import load_settings


# ============================================================
# 2. Load independent leader-arm kinematic models
# ============================================================

def wrist_model(side):
    """Load the appropriate RB-Y1 wrist kinematic chain.

    Taeuk's LeaderModel currently selects the right arm.

    For the left arm, we create a temporary in-memory XML
    representation containing the actual left-arm joint
    origins and rotation axes.

    The original URDF remains unchanged.
    """

    if side == "right":
        return LeaderModel(URDF)

    if side != "left":
        raise ValueError(f"Unknown arm: {side}")

    # Read all joints from the original leader URDF.
    joints = {
        joint.get("name"): joint
        for joint in ET.parse(URDF).findall("joint")
    }

    # Create a temporary XML tree for the left arm.
    tree = ET.Element("robot")

    # Right arm uses joints J0 through J6.
    # Left arm uses joints J7 through J13.
    for number, key in enumerate(JOINT_NAMES, start=7):

        suffix = key.split("_", 1)[1].removesuffix("_R")

        left_name = f"J{number}_{suffix}_L"

        joint = joints[left_name]

        # Preserve the actual left-arm geometry while using
        # the lookup names expected by Taeuk's FK class.
        joint.set("name", key)

        tree.append(joint)

    return LeaderModel(
        BytesIO(ET.tostring(tree))
    )


# ============================================================
# 3. Simulate RB-Y1 handle electronics
# ============================================================

def handle(pressed, trigger):
    """Encode a virtual handle reading.

    Taeuk's implementation uses the following bit layout.

    Bits 8-15:
        Clutch button state.

    Bits 16-31:
        Gripper trigger reading.

    Typical trigger values:
        0    = fully closed request
        500  = half-open request
        1000 = fully open request
    """

    if not isinstance(trigger, int) or not 0 <= trigger <= 65535:
        raise ValueError(
            "Expected an unsigned 16-bit trigger reading."
        )

    return (
        (trigger << 16)
        | (int(bool(pressed)) << 8)
    )


# ============================================================
# 4. Independent virtual leader hand
# ============================================================

class VirtualHand:
    """Convert virtual leader readings into RB5 targets."""

    def __init__(self, side, settings, start_mm):

        self.side = side

        # Independent forward kinematics model.
        self.model = wrist_model(side)

        # Independent clutch state machine.
        self.clutch = Clutch()

        # Trigger maximum from Taeuk's configuration.
        self.full = settings.gripper.trigger_full

        # Independent Cartesian coordinate mapper.
        self.mapper = Mapper(settings, start_mm)

        # Each hand now has its own clutch button.
        # Disable the previous secondary-button mode.
        self.mapper.left_mode = "off"

        # Initial follower target in millimeters.
        self.target = start_mm.copy()

        self.yaw = 0.0

        # Requested gripper opening fraction.
        self.open_fraction = None

    def update(self, q_rad, raw):
        """Process one simulated leader-arm reading.

        Parameters
        ----------
        q_rad:
            Seven leader joint angles in radians.

        raw:
            Encoded button and trigger reading.
            None represents a failed handle read.

        Returns
        -------
        Desired RB5 Cartesian position in millimeters.
        """

        q = np.asarray(q_rad, dtype=float)

        # Validate the simulated encoder readings.
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError(
                "Expected seven finite joint angles."
            )

        # Compute the leader wrist position using
        # Taeuk's original forward kinematics.
        wrist = self.model.wrist_center_mm(q)

        angle = np.degrees(q[6])

        # Update the original clutch state machine.
        button, event = self.clutch.update(raw)

        # Decode the independent gripper trigger.
        if raw is not None:
            self.open_fraction = float(
                np.clip(
                    (raw >> 16) / self.full,
                    0.0,
                    1.0,
                )
            )

        # Establish a new reference when the clutch engages.
        # This prevents target jumps after repositioning
        # the released leader arm.
        if event == "engaged":

            self.mapper.target = self.target.copy()

            self.mapper.yaw = self.yaw

            self.mapper.engage(wrist, angle)

        # Only update the Cartesian target when engaged
        # and a valid pressed-button reading is available.
        if self.clutch.engaged and button == 1:

            self.target, self.yaw = self.mapper.desired(
                wrist,
                angle,
            )

        # Hold the previous target when disengaged.
        return self.target.copy()


# ============================================================
# 5. Offline dual-leader validation
# ============================================================

def main():

    print("\n===== DASL SCRIPT 21 =====")
    print("Virtual RB-Y1 dual leader")
    print("Leader arms: 2")
    print("Leader joints: 14")
    print("Hardware commands: NONE")
    print("==========================\n")

    # Load Taeuk's existing simulation settings.
    settings, _ = load_settings(
        REPO / "configs/sim.yaml"
    )

    # Use the same flange reference as Script 08.
    robot = RB5Model(np.zeros(3))

    start, _ = robot.tcp(
        settings.ready_pose.joints_deg
    )

    # Create two independent virtual leader hands.
    left = VirtualHand("left", settings, start)

    right = VirtualHand("right", settings, start)

    # Each row represents seven leader joint angles.
    # Row 0 = left arm.
    # Row 1 = right arm.
    q = np.zeros((2, 7))

    # Begin with both virtual elbows bent 45 degrees.
    q[:, 3] = np.deg2rad(-45)

    # --------------------------------------------------------
    # Test 1. Verify the two wrist kinematic chains
    # --------------------------------------------------------

    left_wrist = left.model.wrist_center_mm(q[0])

    right_wrist = right.model.wrist_center_mm(q[1])

    print("1. Leader wrist positions")

    print("Left wrist (mm):", left_wrist.round(3))

    print("Right wrist (mm):", right_wrist.round(3))

    # At this symmetric test pose, the URDF specifies
    # a 300 mm separation between the wrist centers.
    np.testing.assert_allclose(
        left_wrist - right_wrist,
        [0, 300, 0],
        atol=1e-6,
    )

    print("Wrist separation: PASSED\n")

    # Helper for reading both virtual hands.
    def sample(l=True, r=True):

        return (
            left.update(q[0], handle(l, 250)),
            right.update(q[1], handle(r, 750)),
        )

    # --------------------------------------------------------
    # Test 2. Independent clutch engagement
    # --------------------------------------------------------

    print("2. Testing clutch engagement")

    # Taeuk's clutch requires an initial released reading.
    sample(False, False)

    # First pressed reading.
    sample()

    np.testing.assert_equal(
        [left.clutch.engaged, right.clutch.engaged],
        [False, False],
    )

    # Second pressed reading completes debouncing.
    sample()

    np.testing.assert_equal(
        [left.clutch.engaged, right.clutch.engaged],
        [True, True],
    )

    print("Left clutch:", left.clutch.engaged)

    print("Right clutch:", right.clutch.engaged)

    print("Clutch engagement: PASSED\n")

    # --------------------------------------------------------
    # Test 3. Independent gripper trigger inputs
    # --------------------------------------------------------

    print("3. Testing gripper triggers")

    np.testing.assert_allclose(
        [left.open_fraction, right.open_fraction],
        [0.25, 0.75],
    )

    print("Left opening request:", left.open_fraction)

    print("Right opening request:", right.open_fraction)

    print("Independent triggers: PASSED\n")

    # --------------------------------------------------------
    # Test 4. Move only the left virtual leader
    # --------------------------------------------------------

    print("4. Moving left leader elbow by -5 degrees")

    q[0, 3] -= np.deg2rad(5)

    held, other = sample()

    # Right target must remain stationary.
    np.testing.assert_allclose(
        other,
        start,
        atol=1e-8,
    )

    # Left target must move more than 1 mm.
    np.testing.assert_array_less(
        1.0,
        np.linalg.norm(held - start),
    )

    print("Left displacement (mm):", (held - start).round(3))

    print("Right displacement (mm):", (other - start).round(3))

    print("Independent left movement: PASSED\n")

    # --------------------------------------------------------
    # Test 5. Release left clutch and move right leader
    # --------------------------------------------------------

    print("5. Testing independent clutch release")

    sample(False, True)

    # Reposition the released left leader.
    q[0, 3] += np.deg2rad(12)

    # Move the engaged right leader.
    q[1, 3] -= np.deg2rad(3)

    frozen, moved = sample(False, True)

    # Released left target must remain unchanged.
    np.testing.assert_allclose(
        frozen,
        held,
        atol=1e-8,
    )

    # Right target must move.
    np.testing.assert_array_less(
        1.0,
        np.linalg.norm(moved - start),
    )

    print("Left target held:", frozen.round(3))

    print("Right displacement (mm):", (moved - start).round(3))

    print("Independent release: PASSED\n")

    # --------------------------------------------------------
    # Test 6. Re-engage without a target jump
    # --------------------------------------------------------

    print("6. Testing clutch re-engagement")

    sample()

    np.testing.assert_allclose(
        sample(),
        [held, moved],
        atol=1e-8,
        rtol=0,
    )

    # Move the re-engaged left arm again.
    q[0, 3] -= np.deg2rad(2)

    resumed, other = sample()

    np.testing.assert_array_less(
        1.0,
        np.linalg.norm(resumed - held),
    )

    np.testing.assert_allclose(
        other,
        moved,
        atol=1e-8,
    )

    print("Re-engagement without jump: PASSED\n")

    # --------------------------------------------------------
    # Test 7. Simulate failed left handle communication
    # --------------------------------------------------------

    print("7. Simulating left handle communication failure")

    # Taeuk's default clutch releases after three
    # consecutive failed handle readings.
    for _ in range(3):

        np.testing.assert_allclose(
            left.update(q[0], None),
            resumed,
        )

        right.update(
            q[1],
            handle(True, 500),
        )

    # Only the affected clutch should release.
    np.testing.assert_equal(
        [left.clutch.engaged, right.clutch.engaged],
        [False, True],
    )

    # Verify independent trigger state during dropout.
    np.testing.assert_allclose(
        [left.open_fraction, right.open_fraction],
        [0.25, 0.50],
    )

    print("Left clutch:", left.clutch.engaged)

    print("Right clutch:", right.clutch.engaged)

    print("Communication failure handling: PASSED\n")

    # ========================================================
    # 6. Final results
    # ========================================================

    print("===== SCRIPT 21 RESULTS =====")

    print(
        "Left target change (mm):",
        np.round(resumed - start, 3),
    )

    print(
        "Right target change (mm):",
        np.round(moved - start, 3),
    )

    print("Virtual leader joints: 14")

    print("Independent clutches: PASSED")

    print("Independent triggers: PASSED")

    print("Independent mapping: PASSED")

    print("Handle dropout test: PASSED")

    print("Hardware commands: NONE")

    print("=============================\n")


if __name__ == "__main__":
    main()

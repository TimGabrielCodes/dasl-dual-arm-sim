"""Virtual RB-Y1 leader and simulated handle."""

from io import BytesIO
import xml.etree.ElementTree as ET

import numpy as np

from ..paths import REPO, URDF
from .._teleop.kinematics import RB5Model
from .._teleop.leader import JOINT_NAMES, Clutch, LeaderFilter, LeaderModel
from .._teleop.mapping import Mapper
from .._teleop.settings import load_settings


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
    joints = {joint.get("name"): joint for joint in ET.parse(URDF).findall("joint")}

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

    return LeaderModel(BytesIO(ET.tostring(tree)))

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
        raise ValueError("Expected an unsigned 16-bit trigger reading.")

    return (trigger << 16) | (int(bool(pressed)) << 8)

def update_leader_filter(leader_filter, model, q_rad):
    """Feed one leader frame to a LeaderFilter while the clutch is not pressed.

    Taeuk's loop updates its filter on every valid leader read, pressed or not, so the filter state is
    current at the next press. VirtualRBY1Arm.update does the same only while a hand exists.
    """
    if leader_filter is None:
        return
    q = np.asarray(q_rad, dtype=float)
    leader_filter.update(model.wrist_center_mm(q), np.degrees(q[6]))


class VirtualRBY1Arm:
    """Convert virtual leader readings into RB5 targets."""

    def __init__(self, side, settings, start_mm, leader_filter=None, *, wrist=None):

        self.side = side

        # Taeuk's LeaderFilter (deadband + low-pass on the wrist centre and J6), as teleop/loop.py applies
        # it. None keeps the unfiltered behaviour for callers that have not opted in. The caller owns the
        # filter so its state persists across clutch presses, as Taeuk's loop does.
        self.leader_filter = leader_filter

        # Independent forward kinematics model.
        self.model = wrist_model(side) if wrist is None else wrist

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
            raise ValueError("Expected seven finite joint angles.")

        # Compute the leader wrist position using
        # Taeuk's original forward kinematics.
        wrist = self.model.wrist_center_mm(q)

        angle = np.degrees(q[6])

        if self.leader_filter is not None:
            wrist, angle = self.leader_filter.update(wrist, angle)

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

"""One simulation-only RB5 control channel."""

import numpy as np

from ..inputs import virtual_leader as v
from ..scenes.aligned import SIDES, FLAT_X
from .._teleop.follow import TargetFollower
from .._teleop.kinematics import zyx_from_rot


JOINTS = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")

class Channel:
    """One clutch, mapping, limited Cartesian planner and kinematic follower."""

    def __init__(self, m, settings, side, chain, *, kinematics_factory=None):
        self.side = side
        self.planner = None
        self.dt = settings.servo.period_s
        self.index = SIDES.index(side)
        self.mount = np.array([FLAT_X[side], 0, 0])
        self.rotation = np.eye(3)
        self.wrist = "Link_6" + ("L", "R")[self.index]
        self.leader = [m.joint(n).id for n in chain]
        self.follower = [m.joint(side + "_" + n).id for n in JOINTS]
        self.q = np.array(settings.ready_pose.joints_deg, dtype=float)
        if kinematics_factory is None:
            self.robot = v.RB5Model(np.zeros(3))
        else:
            from ..kinematics import CheckedKinematics

            self.robot = CheckedKinematics(
                kinematics_factory(side)
            )
        self.start, rotation = self.robot.tcp(self.q)
        self.plan = TargetFollower(
            settings, self.robot, np.r_[self.start, zyx_from_rot(rotation)]
        )
        self.hand = v.VirtualRBY1Arm(side, settings, self.start.copy())

    def update(self, m, d, angles, pressed):
        self.angles = angles
        goal = self.hand.update(angles, v.handle(pressed, 500))
        p, r = self.robot.tcp(self.q)
        if self.planner is not None:

            from ..planners import PlannerInput

            # Only generate new targets when engaged.
            if pressed and self.hand.clutch.engaged:

                state = PlannerInput(
                    side=self.side,
                    dt_s=self.dt,
                    current_m=p / 1000,
                    goal_m=np.asarray(goal) / 1000,
                    joints_rad=np.deg2rad(self.q),
                )

                # Public API uses meters.
                # Existing DASL implementation uses millimeters.
                goal = (
                    np.asarray(
                        self.planner.plan(state),
                        dtype=float,
                    )
                    * 1000
                )

                if (
                    goal.shape != (3,)
                    or not np.isfinite(goal).all()
                ):
                    raise ValueError(
                        f"{self.side} planner must return finite XYZ"
                    )

            else:
                # Hold follower position when disengaged.
                goal = p.copy()

        # Preserve the original DASL motion planner.
        step = self.plan.step(goal, np.r_[p, zyx_from_rot(r)], self.q)

        # Preserve the original teleoperation planner diagnostics.
        self.planner_flags = dict(step.flags)

        # Local RB5 Cartesian coordinates in millimeters.
        self.requested_tcp_mm = np.asarray(
            goal, dtype=float
        ).copy()

        self.planned_tcp_mm = np.asarray(
            step.target, dtype=float
        ).copy()

        # Preserve the workspace-constrained request separately.
        self.workspace_tcp_mm = self.plan.cyl.clamp(
            self.requested_tcp_mm
        ).copy()

        if step.stop:
            raise RuntimeError(f"{self.side} planner stopped: {step.stop}")
        # Integrate the planned local displacement using Taeuk's Jacobian.
        dyaw = self.plan.rpy[2] - zyx_from_rot(r)[2]
        dq = self.robot.predict(
            self.q, step.target - p, dyaw_deg=(dyaw + 180) % 360 - 180
        )
        self.q += dq
        d.qpos[m.jnt_qposadr[self.leader]] = angles
        d.qpos[m.jnt_qposadr[self.follower]] = np.deg2rad(self.q)

    def verify(self, d):
        base = d.body("leader")
        wrist = base.xpos + base.xmat.reshape(3, 3) @ self.hand.model.wrist_center_mm(self.angles) / 1000
        self.actual = self.rotation.T @ (d.site(self.side + "_tip").xpos - self.mount) * 1000
        if np.linalg.norm(wrist - d.body(self.wrist).xpos) > 1e-5:
            raise ValueError("Leader frame mismatch")
        if np.linalg.norm(self.actual - self.robot.tcp(self.q)[0]) > 0.01:
            raise ValueError("RB5 flange frame mismatch")

"""Right RB-Y1 wrist to tabletop yaw.

Simulation output only.
"""

import argparse
import time
import xml.etree.ElementTree as ET

from contextlib import ExitStack, nullcontext
from copy import deepcopy

import mujoco as mj
import numpy as np

import leader_pick_place as base

from dasl_rb5_sim import Simulation

from dasl_rb5_sim.adapters.channel import Channel

from dasl_rb5_sim.adapters.workstation import (
    MountedLeader,
    WorkstationAdapter,
)

from dasl_rb5_sim._teleop.kinematics import (
    RB5Model,
    rot_z,
    wrap_deg,
)

from dasl_rb5_sim._teleop.mapping import plan_step

from dasl_rb5_sim.visualization.viewer import (
    SimulationViewer,
)


# ============================================================
# WORKSTATION CONFIGURATION
# ============================================================

PICK = np.array([-0.350, -0.320, 0.865])

PLACE = np.array([-0.450, -0.320, 0.865])

# Downward-facing RB5 tool orientation.
DOWN = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])


# ============================================================
# DIRECTIONAL MARKERS
# ============================================================

class Table(base.PickPlaceTable):

    def build(self, world):

        super().build(world)

        # Mark the cube and tool to make rotation visible.
        for body, z in [
            ("cargo", ".026"),
            ("pickup", "-.085"),
        ]:

            ET.SubElement(
                world.find(f"body[@name='{body}']"),
                "site",
                type="box",
                pos=f".011 0 {z}",
                size=".012 .004 .002",
                rgba=(
                    ".05 .10 .26 1"
                    if body == "cargo"
                    else "1 .82 0 1"
                ),
            )


rig = Table()

# Right RB5 mounting rotation.
M = rig.rotation("right")

# World vertical expressed in the RB5 base frame.
UP = M.T @ np.array([0.0, 0.0, 1.0])


class Blocked(Exception):
    """Recoverable tabletop motion rejection."""


# ============================================================
# TABLETOP KINEMATICS
# ============================================================

class Tool(RB5Model):

    def predict(
        self,
        q,
        dp_mm,
        jac=None,
        dyaw_deg=0.0,
    ):

        J = (
            self.jacobian(q)
            if jac is None
            else jac
        )

        rotation = UP * np.radians(dyaw_deg)

        return np.degrees(
            np.linalg.solve(
                J,
                np.r_[dp_mm, rotation],
            )
        )


# ============================================================
# RIGHT FOLLOWER CONTROLLER
# ============================================================

class Right(Channel):

    anchor = None

    def update(self, m, d, angles, pressed):

        self.angles = angles

        # Reuse the existing leader translation mapping.
        goal = self.hand.update(
            angles,
            int(pressed) << 8,
        )

        p, R = self.robot.tcp(self.q)

        axis = (M @ R)[:, 2]

        yaw = np.degrees(
            np.arctan2(axis[1], axis[0])
        )

        plan = self.plan

        if not pressed or not self.hand.clutch.engaged:

            self.anchor = None

            plan.hold()

        else:

            # Right RB-Y1 wrist yaw joint.
            wrist = np.degrees(angles[6])

            # Establish relative wrist references
            # whenever the clutch engages.
            if self.anchor is None:

                self.anchor = wrist, yaw

            start, zero = self.anchor

            desired = np.clip(
                zero + wrap_deg(wrist - start),
                -45.0,
                45.0,
            )

            self.anchor = wrist, float(desired)

            # Convert the leader position into world space.
            world = rig.to_world(
                "right",
                goal / 1000,
            )

            # Restrict the tabletop experiment.
            world = np.clip(
                world,
                [-0.520, -0.420, 1.015],
                [-0.280, -0.220, 1.180],
            )

            target = 1000 * (
                M.T @ (world - self.mount)
            )

            # Apply the existing speed, acceleration,
            # workspace and singularity checks.
            step = plan_step(
                p,
                target,
                p,
                self.q,
                self.robot,
                plan.cyl,
                dict(
                    target=yaw,
                    tcp=yaw,
                    desired=desired,
                ),
                plan.lim,
                plan.watch,
                plan.prev_step,
            )

            if step.stop:
                raise Blocked(step.stop)

            # Solve position and orientation together.
            q = self.q.copy()

            wanted = (
                M.T
                @ rot_z(step.yaw)
                @ DOWN
            )

            for _ in range(6):

                pos, rot = self.robot.tcp(q)

                delta = step.target - pos

                w = (
                    np.cross(
                        rot.T,
                        wanted.T,
                    ).sum(axis=0) / 2
                )

                if (
                    np.linalg.norm(delta) < 1e-5
                    and np.linalg.norm(rot - wanted) < 1e-7
                ):
                    break

                J = self.robot.jacobian(q)

                q += np.degrees(
                    np.linalg.solve(
                        J,
                        np.r_[delta, w],
                    )
                )

            else:

                raise Blocked("IK failed")

            # Validate the corrected joint solution.
            stop = plan.watch.stop_reason(
                plan.watch.margins(
                    q,
                    self.robot,
                )
            )

            if stop or np.any(
                abs(q - self.q)
                > plan.lim.max_dq_deg + 1e-6
            ):

                raise Blocked(
                    stop or "Joint speed limit"
                )

            # Protect the virtual tool from entering
            # the workstation tabletop.
            if (
                rig.to_world(
                    "right",
                    pos / 1000,
                )[2]
                < 1.015 - 1e-7
            ):

                raise Blocked("Table height")

            self.q = q

            plan.apply(step)

            self.planner_flags = dict(step.flags)

            self.requested_tcp_mm = target.copy()

            self.workspace_tcp_mm = (
                plan.cyl.clamp(target)
            )

            self.planned_tcp_mm = step.target.copy()

        # The existing engine validates these candidate
        # positions before publishing accepted state.
        d.qpos[
            m.jnt_qposadr[self.leader]
        ] = angles

        d.qpos[
            m.jnt_qposadr[self.follower]
        ] = np.deg2rad(self.q)


# ============================================================
# WORKSTATION ADAPTER
# ============================================================

class Adapter(WorkstationAdapter):

    def create_channel(self, model, side, chain):

        # Preserve the original left-arm controller.
        if side == "left":

            return super().create_channel(
                model,
                side,
                chain,
            )

        settings = deepcopy(self.settings)

        settings.ready_pose.joints_deg = list(
            self.ready_poses[1]
        )

        arm = Right(
            model,
            settings,
            side,
            chain,
        )

        arm.mount = rig.position(side)

        arm.rotation = M

        arm.hand = MountedLeader(
            arm.hand,
            arm.start,
            M,
        )

        arm.robot = arm.plan.model = Tool(
            np.zeros(3)
        )

        return arm


# ============================================================
# SYNTHETIC LEADER WRIST ROTATION
# ============================================================

def demo():

    initial = None

    turned = False

    for q, pressed, trigger in base.demo():

        q = q.copy()

        if initial is None:

            initial = q.copy()

        # Rotate the wrist after the cube is lifted.
        if (
            not turned
            and pressed
            and trigger == 0
            and np.allclose(q, initial)
        ):

            turned = True

            for u in np.linspace(0, 1, 180):

                q[6] = np.deg2rad(45 * u)

                yield q.copy(), True, 0

        if turned:

            q[6] = np.deg2rad(45.0)

        yield q, pressed, trigger


# ============================================================
# TELEOPERATION LOOP
# ============================================================

def run(sim, frames, view, check):

    m = sim.model

    display = (
        view.data if view
        else mj.MjData(m)
    )

    cube, wand = [
        m.body_mocapid[m.body(name).id]
        for name in ("cargo", "pickup")
    ]

    targets = sim.observe()[
        "leader_positions"
    ].copy()

    obj = PICK.copy()

    angle = 0.0

    ready = False
    retry = False
    last = False
    held = False
    armed = False
    placed = False

    peak = 0.0

    print("Release the right clutch and wait for READY.")

    for i, (q, pressed, trigger) in enumerate(frames):

        if view and not view.is_running():
            return

        tick = time.monotonic()

        if (
            not np.isfinite(q).all()
            or not 0 <= trigger <= 1000
        ):

            raise SystemExit(
                "Invalid leader frame"
            )

        if ready or not pressed:

            targets[1] = q

            advance = (
                sim.recover
                if retry or (last and not pressed)
                else sim.step
            )

            try:

                result = advance(
                    targets,
                    clutches=(False, pressed),
                )

                if (
                    not result["accepted"]
                    or result.get("limited")
                ):

                    raise Blocked(
                        result["reason"]
                    )

            except (
                Blocked,
                np.linalg.LinAlgError,
            ) as exc:

                if check:
                    raise

                if not retry:

                    print(
                        "HELD",
                        exc,
                        "Release and reposition.",
                    )

                retry = True
                ready = False
                armed = False

            else:

                retry = False

                last = pressed

                obs = result["observation"]

                near = (
                    np.max(
                        abs(
                            obs["leader_positions"][1]
                            - q
                        )
                    )
                    < np.deg2rad(0.5)
                )

                if not pressed:

                    if near and not ready:
                        print("READY")

                    ready = near

                    armed = False

                # Read the actual accepted follower pose.
                tip = sim.data.site("right_tip")

                R = tip.xmat.reshape(3, 3)

                yaw = np.degrees(
                    np.arctan2(
                        R[1, 2],
                        R[0, 2],
                    )
                )

                # Virtual grasp point follows tool orientation.
                point = tip.xpos - 0.15 * R[:, 1]

                if held:

                    obj = point.copy()

                    angle = yaw + grasp_offset

                    peak = max(
                        peak,
                        obj[2] - PICK[2],
                    )

                if (
                    pressed
                    and near
                    and sim.arms[1].hand.clutch.engaged
                ):

                    # Pull the trigger to open.
                    if trigger >= 700:

                        armed = True

                        if (
                            held
                            and point[2]
                            <= PICK[2] + 0.005
                        ):

                            obj[2] = PICK[2]

                            held = False

                            placed = True

                            print(
                                "RELEASED",
                                obj.round(4),
                                round(angle, 2),
                            )

                    # Release the trigger to grasp.
                    elif armed and trigger <= 300:

                        armed = False

                        if (
                            not held
                            and np.linalg.norm(
                                point - obj
                            ) <= 0.015
                        ):

                            grasp_offset = angle - yaw

                            held = True

                            print("GRASPED")

                # Verify downward orientation during testing.
                if check:

                    np.testing.assert_allclose(
                        R[:, 1],
                        [0, 0, 1],
                        atol=1e-6,
                    )

                # Live diagnostics.
                if i % 50 == 0:

                    print(
                        f"Yaw {yaw:.1f} deg"
                        f" | trigger {trigger}"
                        f" | held {held}"
                    )

                # Update the graphical representation.
                with view.lock() if view else nullcontext():

                    display.qpos[:] = sim.data.qpos

                    display.time = sim.data.time

                    display.mocap_pos[cube] = obj

                    display.mocap_pos[wand] = tip.xpos

                    for idx, deg in [
                        (cube, angle),
                        (wand, yaw),
                    ]:

                        a = np.radians(deg) / 2

                        display.mocap_quat[idx] = [
                            np.cos(a),
                            0,
                            0,
                            np.sin(a),
                        ]

                    mj.mj_forward(m, display)

        if view:

            view.sync()

            time.sleep(
                max(
                    0.0,
                    sim.dt - (time.monotonic() - tick),
                )
            )

    error = 1000 * np.linalg.norm(obj - PLACE)

    print(
        f"Lift {peak * 1000:.1f} mm"
        f" | placement error {error:.3f} mm"
        f" | yaw {angle:.2f} deg"
    )

    if check:

        if (
            not placed
            or held
            or peak < 0.099
            or error > 2
            or abs(angle - 45) > 0.1
        ):

            raise SystemExit("FAIL")

        print("PASS")


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--check",
        action="store_true",
    )

    modes.add_argument("--csv")

    modes.add_argument(
        "--leader",
        action="store_true",
    )

    args = parser.parse_args()

    with ExitStack() as stack:

        sim = stack.enter_context(
            Simulation(workstation=rig)
        )

        sim.backend = Adapter(rig)

        sim.partial_motion = False

        # Reuse the verified starting pose.
        base.setup(sim)

        view = None

        if not args.check:

            d = mj.MjData(sim.model)

            d.qpos[:] = sim.data.qpos

            mj.mj_forward(sim.model, d)

            view = stack.enter_context(
                SimulationViewer(
                    sim.model,
                    d,
                    camera_callback=base.camera,
                    top_camera_callback=lambda c: (
                        base.camera(c, True)
                    ),
                    show_left_ui=False,
                    show_right_ui=False,
                )
            )

        if args.leader:

            from dasl_rb5_sim.inputs.leader_diagnostics import (
                check,
            )

            from dasl_rb5_sim.inputs.leader_hardware import (
                DEFAULT_PORT,
                HardwareLeaderSource,
            )

            if check(DEFAULT_PORT):

                raise SystemExit(
                    "Leader check failed"
                )

            frames = base.live(
                stack.enter_context(
                    HardwareLeaderSource()
                )
            )

        elif args.csv:

            frames = base.recording(
                stack.enter_context(
                    open(args.csv, newline="")
                )
            )

        else:

            frames = demo()

        run(
            sim,
            frames,
            view,
            args.check,
        )

        while view and view.is_running():

            view.sync()

            time.sleep(0.03)


if __name__ == "__main__":

    main()

import argparse
import time
from contextlib import ExitStack
from copy import deepcopy
from xml.etree.ElementTree import SubElement

import numpy as np
import mujoco as mj

import leader_pick_place as base

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.adapters.channel import Channel
from dasl_rb5_sim.adapters.workstation import WorkstationAdapter
from dasl_rb5_sim.visualization.viewer import SimulationViewer


# Reference orientation and fixed virtual tool point.
ZERO = np.array([
    [0., 0., 1.],
    [1., 0., 0.],
    [0., 1., 0.],
])

CENTER = np.array([-.35, -.32, .965])

LIMIT = np.array([10., 30.])


class Table(base.PickPlaceTable):

    def build(self, world):

        super().build(world)

        tool = next(
            b for b in world.findall("body")
            if b.get("name") == "pickup"
        )

        # Yellow directional marker for wrist rotation.
        SubElement(
            tool,
            "site",
            type="box",
            pos=".034 0 -.08",
            size=".034 .005 .005",
            rgba="1 .75 0 1",
        )


def measured(tip):

    r = tip.xmat.reshape(3, 3) @ ZERO.T

    return np.degrees([
        np.arctan2(-r[2, 0], r[2, 2]),
        np.arctan2(r[1, 0], r[0, 0]),
    ])


class Wrist(Channel):

    anchor = None

    def update(self, m, d, angles, pressed):

        self.angles = angles

        self.hand.clutch.update(int(pressed) << 8)

        d.qpos[m.jnt_qposadr[self.leader]] = angles

        ids = m.jnt_qposadr[self.follower]

        d.qpos[ids] = np.deg2rad(self.q)

        if not pressed or not self.hand.clutch.engaged:

            self.anchor = None
            return

        mj.mj_forward(m, d)

        tip = d.site("right_tip")

        actual = measured(tip)

        # RB-Y1 right wrist pitch and yaw.
        wrist = np.degrees(angles[5:7])

        # Relative orientation prevents jumps on engagement.
        if self.anchor is None:
            self.anchor = wrist - actual

        self.goal = np.clip(
            wrist - self.anchor,
            -LIMIT,
            LIMIT,
        )

        pitch, yaw = np.radians(
            actual + np.clip(
                self.goal - actual,
                -.3,
                .3,
            )
        )

        c, s = np.cos(yaw), np.sin(yaw)
        a, b = np.cos(pitch), np.sin(pitch)

        # Combined pitch and yaw rotation.
        rot = np.array([
            [c*a, -s, c*b],
            [s*a, c, s*b],
            [-b, 0, a],
        ]) @ ZERO

        # Maintain the virtual tool center position.
        pos = CENTER + .15 * rot[:, 1]

        # Solve the six-dimensional inverse kinematics.
        J = np.empty((6, m.nv))

        for _ in range(7):

            r = tip.xmat.reshape(3, 3)

            dp = pos - tip.xpos

            if (
                np.linalg.norm(dp) < 1e-7
                and np.linalg.norm(rot-r) < 1e-7
            ):
                break

            dw = np.cross(
                r.T,
                rot.T,
            ).sum(axis=0) / 2

            mj.mj_jacSite(
                m,
                d,
                J[:3],
                J[3:],
                tip.id,
            )

            d.qpos[ids] += np.linalg.solve(
                J[:, m.jnt_dofadr[self.follower]],
                np.r_[dp, dw],
            )

            mj.mj_forward(m, d)

        else:

            raise RuntimeError("Wrist IK failed")

        q = np.degrees(d.qpos[ids])

        # Preserve joint and singularity monitoring.
        watch = self.plan.watch

        stop = watch.stop_reason(
            watch.margins(q, self.robot)
        )

        scale, _ = watch.speed_scale(q, self.robot)

        if stop or np.any(
            abs(q-self.q)
            > scale*self.plan.lim.max_dq_deg
        ):

            raise RuntimeError(
                stop or "Joint speed limit"
            )

        self.q = q


class Adapter(WorkstationAdapter):

    def create_channel(self, model, side, chain):

        if side == "left":

            return super().create_channel(
                model,
                side,
                chain,
            )

        cfg = deepcopy(self.settings)

        cfg.ready_pose.joints_deg = list(
            self.ready_poses[1]
        )

        arm = Wrist(model, cfg, side, chain)

        arm.mount = self.workstation.position(side)

        arm.rotation = self.workstation.rotation(side)

        return arm


def demo():

    q = np.zeros(7)

    yield q.copy(), False, 0

    poses = [
        (0, 0),
        (10, 0),
        (-10, 0),
        (0, 0),
        (0, 30),
        (0, -30),
        (10, -30),
        (10, 30),
        (-10, 30),
        (-10, -30),
        (0, 0),
    ]

    for pose in poses:

        start = np.degrees(q[5:7])

        count = int(
            np.ceil(
                max(abs(np.array(pose)-start)) / .28
            )
        )

        for x in np.linspace(start, pose, count+2):

            q[5:7] = np.radians(x)

            yield q.copy(), True, 0

        for _ in range(14):

            yield q.copy(), True, 0


def run(sim, frames, view, check):

    m = sim.model

    marker = m.body_mocapid[
        m.body("pickup").id
    ]

    targets = sim.observe()["leader_positions"]

    ready = False

    labels = ["P+", "P-", "Y+", "Y-", "BOTH"]

    seen = set()

    streak = np.zeros(5, dtype=int)

    print("Release right clutch and wait for READY")

    for i, (q, pressed, _) in enumerate(frames):

        if view and not view.is_running():
            break

        tick = time.monotonic()

        if ready or not pressed:

            # Isolate wrist control for this experiment.
            targets[1, 5:7] = q[5:7]

            res = sim.step(
                targets,
                clutches=(False, pressed),
            )

            if not res["accepted"] or res.get("limited"):

                raise SystemExit(
                    res["reason"] or "Movement limited"
                )

            obs = res["observation"]

            near = max(
                abs(
                    obs["leader_positions"][1, 5:7]
                    - q[5:7]
                )
            ) < .005

            if not pressed:

                if near and not ready:
                    print("READY")

                ready = near

                streak.fill(0)

            tip = sim.data.site("right_tip")

            r = tip.xmat.reshape(3, 3)

            drift = np.linalg.norm(
                tip.xpos - .15*r[:, 1] - CENTER
            ) * 1000

            if drift > .1:

                raise SystemExit(
                    "Virtual tip moved > 0.1 mm"
                )

            arm = sim.arms[1]

            if pressed and arm.anchor is not None:

                p, y = measured(tip)

                raw = np.degrees(q[5:7])

                request = np.clip(
                    raw-arm.anchor,
                    -LIMIT,
                    LIMIT,
                )

                err = max(
                    abs(request-[p, y])
                )

                if i % 10 == 0:

                    print(
                        "J5/J6", raw.round(1),
                        "target", request.round(1),
                        "measured", np.round([p, y], 1),
                        "deg",
                    )

                # Require ten consecutive successful frames.
                if near and err < .5:

                    hits = [
                        p > 5 and abs(y) < 3,
                        p < -5 and abs(y) < 3,
                        y > 12 and abs(p) < 3,
                        y < -12 and abs(p) < 3,
                        abs(p) > 5 and abs(y) > 12,
                    ]

                    streak = np.where(
                        hits,
                        streak+1,
                        0,
                    )

                    for label, count in zip(
                        labels,
                        streak,
                    ):

                        if count >= 10 and label not in seen:

                            seen.add(label)

                            print(
                                "Verified",
                                label,
                                len(seen),
                                "/ 5",
                            )

                            if len(seen) == 5:

                                print(
                                    "PASS - both simulated wrist axes verified"
                                )

                else:

                    streak.fill(0)

            if view:

                with view.lock():

                    d = view.data

                    d.qpos[:] = sim.data.qpos

                    d.time = sim.data.time

                    d.mocap_pos[marker] = tip.xpos

                    mj.mju_mat2Quat(
                        d.mocap_quat[marker],
                        (r @ ZERO.T).ravel(),
                    )

                    mj.mj_forward(m, d)

        if view:

            view.sync()

            time.sleep(
                max(
                    0.,
                    sim.dt - (time.monotonic()-tick),
                )
            )

    if check and len(seen) == 5:

        print("PASS - synthetic test complete")

    if len(seen) < 5:

        print("Missing", sorted(set(labels)-seen))

        if check:
            raise SystemExit("FAIL")


def camera(c, top=False):

    base.camera(c, top)

    c.lookat[:] = [-.35, -.32, 1.05]

    c.distance = .75


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument("--check", action="store_true")

    mode.add_argument("--leader", action="store_true")

    mode.add_argument("--csv")

    args = parser.parse_args()

    with ExitStack() as stack:

        rig = Table()

        sim = stack.enter_context(
            Simulation(workstation=rig)
        )

        sim.backend = Adapter(rig)

        sim.partial_motion = False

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
                    camera_callback=camera,
                    top_camera_callback=lambda c: camera(c, True),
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

        run(sim, frames, view, args.check)

        while view and view.is_running():

            view.sync()

            time.sleep(.03)


if __name__ == "__main__":

    main()


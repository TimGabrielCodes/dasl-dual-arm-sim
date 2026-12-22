"""Both physical RB-Y1 leaders drive simulated RB5s."""

import argparse
import time

from contextlib import ExitStack
from copy import deepcopy

import mujoco as mj
import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.adapters.channel import Channel

from dasl_rb5_sim.adapters.workstation import (
    WorkstationAdapter,
)

from dasl_rb5_sim.scenes.side_by_side import (
    SideBySide,
)

from dasl_rb5_sim.visualization.viewer import (
    SimulationViewer,
)


# Verified mirrored follower starting poses.
RIGHT = np.array([
    -117.1239495,
      12.7591125,
     111.9138672,
      55.3270203,
     -27.1239495,
       0.0,
])

LEFT = RIGHT * [-1, -1, -1, -1, -1, 1]


class Hold(Exception):
    """Recoverable motion rejection."""


class Pose(Channel):

    anchor = None

    def update(self, m, d, angles, pressed):

        self.angles = angles

        self.hand.clutch.update(int(pressed) << 8)

        # Display all seven leader joints.
        d.qpos[m.jnt_qposadr[self.leader]] = angles

        ids = m.jnt_qposadr[self.follower]

        d.qpos[ids] = np.radians(self.q)

        # Hold the follower when clutch is released.
        if not pressed or not self.hand.clutch.engaged:

            self.anchor = None
            return

        mj.mj_forward(m, d)

        tip = d.site(self.side + "_tip")

        # Actual leader wrist position in world coordinates.
        hand = d.body(self.wrist).xpos.copy()

        sign = 1 if self.side == "right" else -1

        zero = np.array([
            [0, 0, sign],
            [sign, 0, 0],
            [0, 1, 0],
        ])

        r = tip.xmat.reshape(3, 3) @ zero.T

        py = np.degrees([
            np.arctan2(-r[2, 0], r[2, 2]),
            np.arctan2(r[1, 0], r[0, 0]),
        ])

        wrist = np.degrees(angles[5:7])

        # Establish relative position and orientation.
        if self.anchor is None:

            self.anchor = (
                hand,
                tip.xpos.copy(),
                wrist - py,
            )

        origin, start, bias = self.anchor

        # Translate from the clutch reference.
        center = np.array([
            -.35 * sign,
            -.32,
            1.115,
        ])

        goal = center + np.clip(
            start + hand - origin - center,
            -.14,
            .14,
        )

        # Maximum translation of 2 mm per cycle.
        delta = goal - tip.xpos

        pos = tip.xpos + delta / max(
            1.,
            np.linalg.norm(delta) / .002,
        )

        # Independent pitch and yaw.
        target = np.clip(
            wrist - bias,
            [-10, -30],
            [10, 30],
        )

        pitch, yaw = np.radians(
            py + np.clip(
                target - py,
                -.3,
                .3,
            )
        )

        a, b = np.cos(pitch), np.sin(pitch)

        c, s = np.cos(yaw), np.sin(yaw)

        rot = np.array([
            [c*a, -s, c*b],
            [s*a, c, s*b],
            [-b, 0, a],
        ]) @ zero

        # Solve the candidate six-dimensional pose.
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

            raise Hold(self.side + " IK failed")

        q = np.degrees(d.qpos[ids])

        # Preserve existing motion constraints.
        watch = self.plan.watch

        stop = watch.stop_reason(
            watch.margins(q, self.robot)
        )

        scale, _ = watch.speed_scale(
            q,
            self.robot,
        )

        if not self.plan.cyl.contains(
            self.robot.tcp(q)[0]
        ):

            raise Hold(
                self.side + " workspace limit"
            )

        if stop or np.any(
            abs(q-self.q)
            > scale*self.plan.lim.max_dq_deg
        ):

            raise Hold(
                self.side + " "
                + (stop or "joint speed limit")
            )

        self.q = q


class Adapter(WorkstationAdapter):

    def create_channel(self, model, side, chain):

        cfg = deepcopy(self.settings)

        cfg.ready_pose.joints_deg = list(
            self.ready_poses[int(side == "right")]
        )

        arm = Pose(model, cfg, side, chain)

        arm.mount = self.workstation.position(side)

        arm.rotation = self.workstation.rotation(side)

        return arm


# Synthetic dual-arm demonstration.
def demo(home):

    for buttons in [
        (False, True),
        (True, False),
        (True, True),
    ]:

        yield home, (False, False)

        for t in np.linspace(0, 2*np.pi, 241):

            h = (1 - np.cos(t)) / 2

            q = home + np.radians([
                [6, -6, 4, -10, 6, 8, 18],
                [-6, 6, -4, -10, -6, -8, -18],
            ]) * h

            yield q, buttons

        yield home, (False, False)


# Physical leader input only.
def live(stack):

    from dasl_rb5_sim.inputs.leader_diagnostics import (
        check,
    )

    from dasl_rb5_sim.inputs.leader_hardware import (
        DEFAULT_PORT,
        HardwareLeaderSource,
    )

    if check(DEFAULT_PORT):

        raise SystemExit("Leader check failed")

    source = stack.enter_context(
        HardwareLeaderSource()
    )

    source.wait_first_frame(1.)

    while True:

        f = source.latest()

        yield f.q.copy(), (
            bool(f.clutch_left),
            bool(f.clutch_right),
        )


def camera(c, close=False):

    c.lookat[:] = (
        [0, -.15, 1.20]
        if close
        else [-.78, 0, .96]
    )

    c.azimuth = 62 if close else 90

    c.elevation = -22

    c.distance = 2.10 if close else 3.15


def run(sim, frames, view, check):

    m = sim.model

    home = sim.observe()["follower_endpoints"]

    leader_ids = [
        m.jnt_qposadr[a.leader]
        for a in sim.arms
    ]

    ready = [False, False]

    retry = False

    peaks = np.zeros((3, 2))

    print("Release both handles. V switches camera.")

    for i, (q, buttons) in enumerate(frames):

        tick = time.monotonic()

        if view and not view.is_running():
            return

        active = tuple(
            b and ok
            for b, ok in zip(buttons, ready)
        )

        try:

            if retry and any(buttons):

                raise Hold("Release both")

            advance = (
                sim.recover if retry
                else sim.step
            )

            result = advance(
                q,
                clutches=active,
            )

            if (
                not result["accepted"]
                or result.get("limited")
            ):

                raise Hold(result["reason"])

        except (Hold, np.linalg.LinAlgError) as exc:

            if check:
                raise

            if not retry:

                print(
                    "HELD",
                    exc,
                    "Release both and reposition.",
                )

            ready = [False, False]

            retry = True

        else:

            retry = False

            obs = result["observation"]

            for j, arm in enumerate(sim.arms):

                if not buttons[j]:

                    near = np.max(
                        abs(
                            obs["leader_positions"][j]
                            - q[j]
                        )
                    ) < .009

                    if near and not ready[j]:

                        print(arm.side, "READY")

                    ready[j] = bool(near)

            mm = 1000 * np.linalg.norm(
                obs["follower_endpoints"] - home,
                axis=1,
            )

            if check:

                k = i // 243

                peaks[k] = np.maximum(
                    peaks[k],
                    mm,
                )

            if i % 50 == 0:

                print(
                    "Clutch L/R",
                    active,
                    "Travel mm",
                    mm.round(1),
                )

        if view:

            with view.lock():

                d = view.data

                d.qpos[:] = sim.data.qpos

                d.time = sim.data.time

                # Always visualize physical leader measurements.
                # Follower poses remain collision validated.
                for j, ids in enumerate(leader_ids):

                    d.qpos[ids] = q[j]

                mj.mj_forward(m, d)

            view.sync()

            time.sleep(
                max(
                    0,
                    sim.dt - (time.monotonic()-tick),
                )
            )

    if check:

        print("Peak travel L/R (mm)", peaks.round(1))

        if not np.array_equal(
            peaks > 10,
            [
                [False, True],
                [True, False],
                [True, True],
            ],
        ):

            raise SystemExit("FAIL")

        print("PASS")


def main():

    parser = argparse.ArgumentParser()

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--check",
        action="store_true",
    )

    modes.add_argument(
        "--leader",
        action="store_true",
    )

    args = parser.parse_args()

    with ExitStack() as stack:

        rig = SideBySide()

        sim = stack.enter_context(
            Simulation(workstation=rig)
        )

        sim.backend = Adapter(rig)

        sim.backend.ready_poses[:] = [
            LEFT,
            RIGHT,
        ]

        sim.partial_motion = False

        sim.reset()

        view = None

        if not args.check:

            m = sim.model

            # Visible orientation markers on both wrists.
            for side in ("left", "right"):

                site = m.site(side + "_tip")

                m.site_type[site.id] = (
                    mj.mjtGeom.mjGEOM_BOX
                )

                m.site_size[site.id] = [
                    .045,
                    .008,
                    .011,
                ]

            d = mj.MjData(m)

            d.qpos[:] = sim.data.qpos

            mj.mj_forward(m, d)

            view = stack.enter_context(
                SimulationViewer(
                    m,
                    d,
                    camera_callback=camera,
                    top_camera_callback=lambda c: camera(
                        c, True
                    ),
                    show_left_ui=False,
                    show_right_ui=False,
                )
            )

        frames = (
            live(stack)
            if args.leader
            else demo(
                sim.observe()["leader_positions"]
            )
        )

        run(sim, frames, view, args.check)

        while view and view.is_running():

            view.sync()

            time.sleep(.03)


if __name__ == "__main__":

    main()


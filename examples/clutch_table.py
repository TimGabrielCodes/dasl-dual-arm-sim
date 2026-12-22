import time
import numpy as np

from copy import deepcopy

from dasl_rb5_sim.adapters.channel import Channel

from dasl_rb5_sim.adapters.workstation import (
    MountedLeader,
    WorkstationAdapter,
)

from dasl_rb5_sim.analysis.cartesian import CartesianSimulation

from dasl_rb5_sim.core.run import run_cli, current_run

from dasl_rb5_sim.diagnostics.workspace import WorkspaceDiagnostics

from dasl_rb5_sim.inputs.leader_diagnostics import check

from dasl_rb5_sim.inputs.leader_hardware import (
    DEFAULT_PORT,
    HardwareLeaderSource,
)

from dasl_rb5_sim.scenes.side_by_side import SideBySide


class Arm(Channel):
    """Original Cartesian controller with strict clutch holding."""

    reset_needed = False

    def update(self, m, d, q, down):

        if not down:

            # Cancel pending motion immediately.
            self.hand.clutch.update(0)

            self.reset_needed = True
            self.angles = q

            # Continue displaying the leader.
            d.qpos[m.jnt_qposadr[self.leader]] = q

            # Preserve the accepted follower configuration.
            d.qpos[m.jnt_qposadr[self.follower]] = np.radians(
                self.q
            )

            p = self.robot.tcp(self.q)[0]

            self.requested_tcp_mm = p
            self.planned_tcp_mm = p
            self.workspace_tcp_mm = p

            self.planner_flags = {}

            return

        if self.reset_needed:

            # Establish a new reference at the held follower pose.
            self.cfg.ready_pose.joints_deg = self.q.tolist()

            fresh = Channel(
                m,
                self.cfg,
                self.side,
                self.chain,
            )

            self.plan = fresh.plan

            self.hand = MountedLeader(
                fresh.hand,
                fresh.start,
                self.rotation,
            )

            self.hand.clutch.update(0)

            self.reset_needed = False

        # Use our original Cartesian planner.
        super().update(m, d, q, down)


class Rig(WorkstationAdapter):
    """Independent controllers for the mounted RB5 robots."""

    def create_channel(self, model, side, chain):

        cfg = deepcopy(self.settings)

        cfg.ready_pose.joints_deg = list(
            self.ready_poses[int(side == "right")]
        )

        a = Arm(model, cfg, side, chain)

        a.cfg = cfg
        a.chain = chain

        a.mount = self.workstation.position(side)

        a.rotation = self.workstation.rotation(side)

        a.hand = MountedLeader(
            a.hand,
            a.start,
            a.rotation,
        )

        return a


def drive(s, source, monitor):

    ids = np.array([a.leader for a in s.arms])

    lo, hi = s.model.jnt_range[ids].transpose(2, 0, 1)

    ready = np.zeros(2, bool)

    last = None
    report = 0.0
    blocked = False

    while s.is_running():

        start = time.monotonic()

        f = source.latest()

        q = f.q.copy()

        # Physical digital clutch buttons only.
        buttons = np.array([
            f.clutch_left,
            f.clutch_right,
        ], bool)

        obs = s.observe()

        # Validate each leader independently.
        bad = (
            ((q < lo) | (q > hi))
            & s.model.jnt_limited[ids].astype(bool)
        ).any(axis=1)

        q[bad] = obs["leader_positions"][bad]

        ready[bad] = False

        if blocked and buttons.any():

            s.render()

        else:

            try:

                r = s.step(
                    q,
                    clutches=tuple(
                        map(bool, buttons & ready)
                    ),
                )

                if not r["accepted"] or r.get("limited"):
                    raise RuntimeError(r.get("reason"))

            except RuntimeError as e:

                if blocked:
                    raise

                print("HELD", e, "Release both buttons")

                ready[:] = False
                blocked = True

            else:

                blocked = False

                # Existing workspace monitoring.
                monitor.inspect()

                gap = np.max(
                    abs(r["observation"]["leader_positions"] - q),
                    axis=1,
                )

                # Reduce readiness changes from small variations.
                ok = (
                    (~bad)
                    & (gap < np.where(ready, .018, .009))
                )

                ready[~buttons] = ok[~buttons]

        state = []

        for j, a in enumerate(s.arms):

            if bad[j]:

                state.append("LIMIT")

            elif blocked or (buttons[j] and not ready[j]):

                state.append("RELEASE")

            elif buttons[j]:

                state.append(
                    "FOLLOW"
                    if a.hand.clutch.engaged
                    else "PRESS"
                )

            else:

                state.append(
                    "READY" if ready[j] else "SYNC"
                )

        if state != last or start >= report:

            print(
                "L/R",
                *state,
                "buttons",
                buttons.astype(int),
                "triggers",
                f.trigger_left,
                f.trigger_right,
            )

            last = state
            report = start + 1

        time.sleep(
            max(0, s.dt - (time.monotonic() - start))
        )


def main():

    if check(DEFAULT_PORT):
        raise SystemExit("Leader check failed")

    rig = SideBySide()

    # Use the existing simulation and visualization suite.
    with CartesianSimulation(
        workstation=rig,
        viewer=True,
    ) as s:

        s.backend = Rig(rig)
        # Mirrored RB5 poses for the DASL workstation.
        # Joint angles are expressed in degrees.

        right = np.array([
            -121.89427898,
              24.48943431,
             114.38148822,
              41.12907747,
             -31.89427898,
               0.0
        ])

        left = right * [-1, -1, -1, -1, -1, 1]

        s.backend.ready_poses[:] = [left, right]


        s.partial_motion = False

        # Enable existing trajectory visualization.
        s.layers.trails = True

        s.reset()

        try:

            with (
                WorkspaceDiagnostics(s) as monitor,
                HardwareLeaderSource() as source,
            ):

                source.wait_first_frame(2)

                drive(s, source, monitor)

        finally:

            # Save accepted leader and follower trajectories.
            np.savez(
                current_run().file(
                    "trajectories",
                    "clutch",
                    ".npz",
                ),
                t=s.timestamps,
                leader=s.leader_samples,
                follower=s.samples,
            )


if __name__ == "__main__":

    try:
        run_cli(main)

    except KeyboardInterrupt:
        print("Stopped")


"""Headless regression tests for DASL-RB5-Sim."""

import csv
import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.core.experiment import Experiment
from dasl_rb5_sim.core.run import experiment
from dasl_rb5_sim.recording.recorder import RecordedSimulation
from dasl_rb5_sim.safety.workspace import WorkspaceDiagnostics
from dasl_rb5_sim.scenes.side_by_side import SideBySide


class Regression(unittest.TestCase):
    """Validate the simulation without graphical windows."""

    def rig(self):
        """Create a workstation and automatically close it."""
        return self.enterContext(
            Simulation(workstation=SideBySide())
        )

    def folder(self):
        """Keep test artifacts outside research outputs."""
        return Path(self.enterContext(TemporaryDirectory()))

    def step(self, sim, q, clutch=(True, True)):
        """Execute a command expected to be accepted."""

        result = sim.step(q, clutches=clutch)

        self.assertTrue(result["accepted"], result["reason"])

        self.assertGreaterEqual(
            result["minimum_clearance"], 0.05
        )

        return result["observation"]

    def same(self, a, b):
        """Compare two simulation observations."""

        for key in (
            "time",
            "leader_positions",
            "follower_positions",
            "follower_endpoints",
        ):
            np.testing.assert_allclose(
                a[key], b[key], atol=1e-10, rtol=0
            )

    # ========================================================
    # 1. INITIALIZATION AND RESET
    # ========================================================

    def test_home_reset(self):

        s = self.rig()
        home = s.observe()

        self.assertEqual(s.model.njnt, 26)
        self.assertAlmostEqual(s.dt, 0.02)

        self.assertEqual(
            home["leader_positions"].shape, (2, 7)
        )

        self.assertEqual(
            home["follower_positions"].shape, (2, 6)
        )

        expected = [
            [431.439, -460.271, 1430.738],
            [-431.439, -460.271, 1430.738],
        ]

        np.testing.assert_allclose(
            home["follower_endpoints"] * 1000,
            expected,
            atol=0.01,
        )

        q = home["leader_positions"].copy()
        q[:, 3] -= 0.05

        self.step(s, q)

        s.reset()

        self.same(home, s.observe())

    # ========================================================
    # 2. OBSERVATION INDEPENDENCE
    # ========================================================

    def test_observation_copy(self):

        s = self.rig()

        before = s.observe()
        copy = s.observe()

        for key in (
            "leader_positions",
            "follower_positions",
            "follower_endpoints",
        ):
            copy[key][:] = np.nan

        self.same(before, s.observe())

    # ========================================================
    # 3. INDEPENDENT MOTION AND CLUTCHES
    # ========================================================

    def test_motion_and_clutches(self):

        s = self.rig()

        both = (True, True)

        cases = [
            ((-5, 0), both),
            ((0, -5), both),
            ((-5, -5), both),
            ((-5, -5), (False, True)),
            ((-5, -5), (True, False)),
        ]

        for offset, clutch in cases:

            with self.subTest(
                offset=offset,
                clutch=clutch,
            ):
                s.reset()

                home = s.observe()

                q = home["leader_positions"].copy()
                q[:, 3] += np.deg2rad(offset)

                for _ in range(50):
                    end = self.step(s, q, clutch)

                self.assertAlmostEqual(end["time"], 1)

                np.testing.assert_allclose(
                    end["leader_positions"],
                    q,
                    atol=1e-10,
                )

                delta = (
                    end["follower_endpoints"]
                    - home["follower_endpoints"]
                )

                expected = [
                    15.633 if a and b else 0
                    for a, b in zip(offset, clutch)
                ]

                np.testing.assert_allclose(
                    np.linalg.norm(delta, axis=1) * 1000,
                    expected,
                    atol=0.01,
                )

    # ========================================================
    # 4. CARTESIAN TRACKING AND FORWARD KINEMATICS
    # ========================================================

    def test_tracking_and_fk(self):

        s = self.rig()
        home = s.observe()

        def wrists():
            return np.array([
                s.data.body(a.wrist).xpos
                for a in s.arms
            ])

        start = wrists()
        peak = np.zeros(2)

        # Reproduce Example 16 without real-time delays.
        for t in np.linspace(0, 2 * np.pi, 401)[1:]:

            q = home["leader_positions"].copy()

            q[:, 3] += np.deg2rad(5) * np.sin(t)

            q[:, 0] += (
                np.deg2rad(2) * (1 - np.cos(t))
            )

            q[:, 1] += (
                np.deg2rad([2, -2]) * np.sin(2 * t)
            )

            actual = self.step(s, q)["follower_endpoints"]

            delta = actual - home["follower_endpoints"]

            peak = np.maximum(
                peak,
                np.linalg.norm(delta, axis=1),
            )

            # Compare world-frame Cartesian displacements.
            error = delta - (wrists() - start)

            self.assertLess(
                np.linalg.norm(error, axis=1).max(),
                1e-5,
            )

            # Compare analytical FK with MuJoCo.
            for arm, point in zip(
                s.arms, actual, strict=True
            ):
                world = s.workstation.to_world(
                    arm.side,
                    arm.robot.tcp(arm.q)[0] / 1000,
                )

                self.assertLess(
                    np.linalg.norm(point - world),
                    1e-5,
                )

        self.assertTrue((peak > 0.03).all())
        self.assertAlmostEqual(s.data.time, 8)

    # ========================================================
    # 5. INVALID COMMAND REJECTION
    # ========================================================

    def test_invalid_commands(self):

        s = self.rig()
        before = s.observe()

        for q in (
            np.zeros((2, 6)),
            np.full((2, 7), np.nan),
            np.full((2, 7), np.inf),
        ):
            with self.assertRaises(ValueError):
                s.step(q)

            self.same(before, s.observe())

        q = before["leader_positions"].copy()
        q[0, 0] = 2 * np.pi

        result = s.step(q)

        self.assertFalse(result["accepted"])

        self.assertIn(
            "limit",
            result["reason"].lower(),
        )

        self.same(before, s.observe())

        self.step(s, before["leader_positions"])

    # ========================================================
    # 6. COLLISION MONITORING
    # ========================================================

    def test_clearances(self):

        s = self.rig()
        monitor = s.workstation_monitor

        self.assertEqual(
            (len(s.pairs), len(monitor.pairs)),
            (48, 228),
        )

        self.assertAlmostEqual(monitor.limit, 0.020)

        self.assertAlmostEqual(
            monitor.nearest(s.data)[0],
            0.083,
            places=5,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Workstation clearance",
        ):
            Simulation(
                workstation=SideBySide(),
                workstation_clearance=0.100,
            )

    # ========================================================
    # 7. COLLISION REJECTION AND CONTROLLER RECOVERY
    # ========================================================

    def rollback(self, station):

        s = self.rig()
        reference = self.rig()

        q = s.observe()["leader_positions"]
        q[:, 3] -= np.deg2rad(5)

        for _ in range(4):
            self.step(s, q)
            self.step(reference, q)

        # Inject a controlled clearance violation.
        if station:
            fault = patch.object(
                s.workstation_monitor,
                "nearest",
                return_value=(
                    0.01,
                    "left_link3",
                    "center_rail_0",
                ),
            )
        else:
            fault = patch(
                "dasl_rb5_sim.core.engine.mj.mj_geomDistance",
                return_value=0.01,
            )

        with fault:
            result = s.step(
                q,
                clutches=(False, True),
            )

        self.assertFalse(result["accepted"])

        self.assertIn(
            "clearance",
            result["reason"].lower(),
        )

        self.assertEqual(s.enabled, reference.enabled)

        self.same(s.observe(), reference.observe())

        # Compare against an unaffected reference simulation.
        for _ in range(50):
            self.same(
                self.step(s, q),
                self.step(reference, q),
            )

    def test_interarm_rollback(self):
        self.rollback(False)

    def test_workstation_rollback(self):
        self.rollback(True)

    # ========================================================
    # 8. EXPERIMENT MANAGEMENT
    # ========================================================

    def test_naming(self):

        root = self.folder()

        with self.assertRaises(SystemExit):
            Experiment.from_cli(" ", root=root)

        self.assertFalse(list(root.iterdir()))

        a, b = [
            Experiment("Dual Arm Test", root=root)
            for _ in range(2)
        ]

        self.assertNotEqual(a.directory, b.directory)

        for run in (a, b):

            info = json.loads(
                run.file("", "metadata", ".json").read_text()
            )

            self.assertEqual(
                info["run_id"],
                run.directory.name,
            )

            self.assertTrue(
                run.run_id.endswith("_dual-arm-test")
            )

            with self.assertRaises(ValueError):
                run.file("../outside", "test", ".csv")

    # ========================================================
    # 9. WORKSPACE EVENTS
    # ========================================================

    def events(self, reset):

        s = self.rig()

        # Example 17 demonstration profile.
        s.backend.settings.range.z_max_mm = 335.0

        s.reset()

        home = s.observe()["leader_positions"]

        q = home.copy()
        q[:, 3] += np.deg2rad(5)

        run = Experiment(
            "Boundary audit",
            root=self.folder(),
        )

        with (
            patch.object(
                Experiment,
                "from_cli",
                return_value=run,
            ),
            experiment(run.name),
        ):
            log = WorkspaceDiagnostics(s)

            try:
                for target in (q, home):

                    if reset and target is home:
                        s.reset()

                    for _ in range(35):
                        self.step(s, target)
                        log.inspect()

            finally:
                log.close()

        with run.file(
            "events",
            "workspace_events",
            ".csv",
        ).open() as stream:
            return list(csv.DictReader(stream))

    def test_reversal(self):

        rows = self.events(False)

        for side in ("left", "right"):

            events = [
                row for row in rows
                if row["side"] == side
            ]

            self.assertEqual(
                [row["event"] for row in events],
                ["LIMIT_REACHED", "RECOVERED"],
            )

            self.assertAlmostEqual(
                float(events[0]["constrained_z_mm"]),
                335,
            )

            self.assertGreater(
                float(events[1]["time_s"]),
                float(events[0]["time_s"]),
            )

    # ========================================================
    # 10. RECORDING AND EPISODE MANAGEMENT
    # ========================================================

    def test_recording(self):

        folder = self.folder()

        with RecordedSimulation(
            folder=folder,
            workstation=SideBySide(),
        ) as s:

            q = s.observe()["leader_positions"]
            q[:, 3] -= 0.05

            self.step(s, q)

            self.assertFalse(
                s.step(q + 10)["accepted"]
            )

            s.reset()

            self.step(s, q)

            s.save_episode()

        files = list(folder.glob("*.npz"))

        self.assertEqual(len(files), 2)

        for file in files:

            with np.load(
                file,
                allow_pickle=False,
            ) as data:

                self.assertEqual(
                    data["qpos"].shape,
                    (2, 26),
                )

                np.testing.assert_allclose(
                    data["time_s"],
                    [0, 0.02],
                )

    # ========================================================
    # KNOWN DEFECTS
    # Remove each decorator when its defect is corrected.
    # ========================================================

    @unittest.expectedFailure
    def test_reset_is_not_recovery(self):

        events = [
            row["event"]
            for row in self.events(True)
        ]

        self.assertEqual(
            events.count("LIMIT_REACHED"),
            2,
        )

        self.assertNotIn("RECOVERED", events)

    @unittest.expectedFailure
    def test_close_saves_episode(self):

        folder = self.folder()

        with RecordedSimulation(
            folder=folder,
            workstation=SideBySide(),
        ) as s:

            self.step(
                s,
                s.observe()["leader_positions"],
            )

        self.assertEqual(
            len(list(folder.glob("*.npz"))),
            1,
        )

    @unittest.expectedFailure
    def test_flat_mounts(self):

        with Simulation() as s:

            for arm in s.arms:

                tip = s.data.site(
                    arm.side + "_tip"
                ).xpos

                origin = (
                    tip
                    - arm.robot.tcp(arm.q)[0] / 1000
                )

                np.testing.assert_allclose(
                    arm.mount,
                    origin,
                    atol=1e-6,
                    rtol=0,
                )


if __name__ == "__main__":
    unittest.main()

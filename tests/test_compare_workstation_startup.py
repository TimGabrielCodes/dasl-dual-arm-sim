"""Offline regression tests for startup CB06 capture in compare_workstation_teleop.

No hardware is contacted: rbpodo.CobotData is replaced by a scripted fake.
"""
import importlib
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge  # noqa: E402
from dasl_rb5_sim.hardware.telemetry import RB5Telemetry  # noqa: E402
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation  # noqa: E402
from dasl_rb5_sim.simulation import Simulation  # noqa: E402

compare = importlib.import_module("compare_workstation_teleop")

POSE = [70.14, -1.38, 117.63, 63.76, -109.88, 0.0]


def packet(jnt_deg=POSE, init=6, mode=0, stamp=1.0):
    state = types.SimpleNamespace(
        init_state_info=init,
        real_vs_simulation_mode=mode,
        time=stamp,
        jnt_ang=list(jnt_deg),
    )
    return types.SimpleNamespace(sdata=state)


class ScriptedChannel:
    """Stands in for rbpodo.CobotData; each request pops one scripted item."""

    script = []

    def __init__(self, ip):
        self.ip = ip
        self.calls = 0

    def request_data(self, timeout):
        self.calls += 1
        item = ScriptedChannel.script.pop(0) if ScriptedChannel.script else packet()
        return item() if callable(item) else item


class CompareStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = DASLWorkstation()
        cls.sim = Simulation(
            viewer=False, workstation=cls.rig, workstation_clearance=0.020
        )
        cls.model = cls.sim.model

    def setUp(self):
        self.bridge = RB5TelemetryBridge(self.sim)  # fresh validator state
        ScriptedChannel.script = []
        patcher = mock.patch("rbpodo.CobotData", ScriptedChannel)
        patcher.start()
        self.addCleanup(patcher.stop)

    def capture(self, script, side="left"):
        ScriptedChannel.script = list(script)
        return compare.capture_measured_pose(
            self.bridge, self.model, side, "scripted"
        )

    # ---- controller timestamp is diagnostic, never proof of staleness ----

    def test_equal_controller_timestamps_are_accepted_as_unverified(self):
        measured, display, status = self.capture(
            [packet(stamp=7.0), packet(stamp=7.0)]
        )
        self.assertEqual(status, "unverified")
        np.testing.assert_allclose(measured, POSE, atol=1e-9)
        self.assertEqual(np.round(np.degrees(display), 2).tolist()[0], 70.14)

    def test_identical_stationary_joints_are_not_stale(self):
        # A stationary arm can report identical encoder values and timestamps.
        measured, _, status = self.capture(
            [packet(stamp=3.0), packet(stamp=3.0)]
        )
        self.assertEqual(status, "unverified")
        np.testing.assert_allclose(measured, POSE, atol=1e-9)

    def test_advancing_controller_timestamps_report_advancing(self):
        _, _, status = self.capture([packet(stamp=1.0), packet(stamp=2.0)])
        self.assertEqual(status, "advancing")

    def test_right_arm_capture_uses_right_joints(self):
        right = [-70.14, 1.38, -117.63, -63.76, 109.88, 0.0]
        measured, _, _ = self.capture(
            [packet(right, stamp=1.0), packet(right, stamp=2.0)], side="right"
        )
        np.testing.assert_allclose(measured, right, atol=1e-9)

    # ---- communication and controller-status failures stay fatal ----

    def test_timeout_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable or invalid"):
            self.capture([None, None])

    def test_incomplete_initialization_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "initialization"):
            self.capture([packet(init=3), packet(init=3)])

    def test_unknown_controller_mode_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable or invalid"):
            self.capture([packet(mode=2), packet(mode=2)])

    # ---- invalid data is rejected ----

    def test_non_finite_joint_is_rejected(self):
        bad = [float("nan")] + POSE[1:]
        with self.assertRaisesRegex(RuntimeError, "unavailable or invalid"):
            self.capture([packet(bad), packet(bad)])

    def test_joint_without_equivalent_angle_is_rejected_not_clipped(self):
        # J2 = 50 deg has no equivalent angle inside a [0, 10] deg window
        # (50 - 360 and 50 + 360 both fall outside), so the mapping must raise.
        from dasl_rb5_sim.hardware.physical_telemetry_viewer import display_pose
        limits = np.deg2rad(np.array([[-179.9, 179.9]] * 6))
        limits[1] = np.deg2rad([0.0, 10.0])
        raw = RB5Telemetry(
            arm="left", timestamp=time.monotonic(),
            joint_positions_rad=tuple(np.deg2rad([70.0, 50.0, 0, 0, 0, 0])),
            connected=True, sequence=1,
        )
        with self.assertRaises(ValueError):
            display_pose(raw, limits)

    def test_out_of_range_sample_is_rejected_by_bridge(self):
        now = time.monotonic()
        sample = RB5Telemetry(
            arm="right", timestamp=now, sequence=5, connected=True,
            joint_positions_rad=tuple(np.deg2rad([0, 200.0, 0, 0, 0, 0])),
        )
        # 200 deg is outside the follower joint window, so the validator
        # rejects it without an equivalent-angle shift.
        result = self.bridge.apply(sample, now=now)
        self.assertFalse(result.valid)
        self.assertTrue(any("outside joint limits" in e for e in result.errors))

    def test_stale_host_receipt_is_rejected_by_bridge(self):
        now = time.monotonic()
        sample = RB5Telemetry(
            arm="left", timestamp=now - 1.0, sequence=3, connected=True,
            joint_positions_rad=tuple(np.deg2rad(POSE)),
        )
        result = self.bridge.apply(sample, now=now)
        self.assertFalse(result.valid)
        self.assertIn("Stale telemetry", result.errors)

    def test_missing_controller_data_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.capture([packet(jnt_deg=[1.0, 2.0]), packet(jnt_deg=[1.0, 2.0])])


if __name__ == "__main__":
    unittest.main()

"""Offline mount checks. Never open USB, TCP or a viewer."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import numpy as np

from dasl_rb5_sim.adapters.workstation import WorkstationAdapter
from dasl_rb5_sim._teleop.kinematics import RB5Model, CylinderRange
from dasl_rb5_sim._teleop.safety import Watch
from dasl_rb5_sim.hardware.physical_telemetry_viewer import apply_snapshot, display_pose
from dasl_rb5_sim.hardware.rbpodo_telemetry import RBPodoTelemetry
from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge
from dasl_rb5_sim.scenes.connector_down import ConnectorDown, make_workstation
from dasl_rb5_sim.scenes.side_by_side import SideBySide
from dasl_rb5_sim.robots.poses import mirrored_ready_pose


class PlannerTests(unittest.TestCase):
    def test_original(self):
        rig = make_workstation("original")
        self.assertIs(type(rig), SideBySide)
        backend = WorkstationAdapter(rig)
        np.testing.assert_array_equal(backend.ready_poses,
            mirrored_ready_pose(backend.settings.ready_pose.joints_deg))

    def test_ready(self):
        rig = make_workstation("connector-down")
        backend = WorkstationAdapter(rig)
        model = RB5Model(np.zeros(3))
        cyl = CylinderRange.from_settings(backend.settings.range)
        watch = Watch(backend.settings.safety)
        for side, sign, q in zip(("left", "right"), (1, -1), backend.ready_poses):
            p, r = model.tcp(q)
            np.testing.assert_allclose(cyl.clamp(p), p, atol=1e-6)
            self.assertEqual(watch.start_problems(q, model), [])
            world = rig.to_world(side, p / 1000)
            np.testing.assert_allclose(world, [sign*.41, -.22, 1.12], atol=.0002)
            np.testing.assert_allclose(-rig.rotation(side) @ r[:, 1], [0, 0, -1], atol=.001)
            np.testing.assert_allclose(rig.rotation(side)[:, 1], [0, 0, -1], atol=1e-12)

    def test_fake_controller(self):
        sample = NS(time=4.57594e-41, jnt_ang=[180.845,-54.481,-16.113,-72.225,18.365,97.005],
                    init_state_info=6, real_vs_simulation_mode=1)
        src = RBPodoTelemetry(NS(request_data=lambda timeout: NS(sdata=sample)))
        for _ in range(2):
            raw = src.read()
            view = display_pose(raw, np.tile(np.deg2rad([-179.91, 179.91]), (6,1)))
            self.assertAlmostEqual(np.degrees(view.joint_positions_rad[0]), -179.155)
            self.assertAlmostEqual(np.degrees(raw.joint_positions_rad[0]), 180.845)
            self.assertFalse(src.controller_clock_advancing)


class SceneTests(unittest.TestCase):
    def setUp(self):
        from dasl_rb5_sim.simulation import Simulation
        self.sim = self.enterContext(Simulation(workstation=ConnectorDown()))

    def test_snapshot_isolation(self):
        sim = self.sim
        expected = sim.data.qpos.copy()
        addr = RB5TelemetryBridge(sim).qpos_addresses["left"]
        apply_snapshot(sim)
        expected[addr] = np.deg2rad([-179.155,-54.481,-16.113,-72.225,18.365,97.005])
        np.testing.assert_allclose(sim.data.qpos, expected, atol=1e-12)
        np.testing.assert_allclose(sim.observe()["follower_endpoints"][0],
                                   [.576574,-.803747,1.285648], atol=.00002)

    def test_clearance_and_recovery(self):
        sim = self.sim
        home = sim.observe()["leader_positions"]
        reset = sim.data.qpos.copy()
        for arm in sim.arms:
            arm.verify(sim.data)
        target = home.copy()
        target[:, 3] -= .025
        for _ in range(12):
            result = sim.step(target)
            self.assertTrue(result["accepted"], result["reason"])
        held = sim.data.qpos.copy()
        for arm in sim.arms:
            addr = sim.model.jnt_qposadr[arm.follower]
            self.assertGreater(np.linalg.norm(held[addr] - reset[addr]), 1e-5)
            arm.verify(sim.data)
        with patch.object(sim.workstation_monitor, "violation", return_value="test frame"):
            self.assertFalse(sim.step(home)["accepted"])
        with patch.object(sim.arm_monitor, "violation", return_value="test self-contact"):
            self.assertFalse(sim.step(home)["accepted"])
        np.testing.assert_array_equal(sim.data.qpos, held)
        with patch("dasl_rb5_sim.core.engine.mj.mj_geomDistance", return_value=.01):
            self.assertFalse(sim.step(home)["accepted"])
            self.assertFalse(sim.recover(home)["accepted"])
        np.testing.assert_array_equal(sim.data.qpos, held)
        self.assertTrue(sim.recover(target)["accepted"])
        np.testing.assert_allclose(sim.data.qpos, held, atol=1e-9)
        sim.reset()
        np.testing.assert_allclose(sim.data.qpos, reset, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

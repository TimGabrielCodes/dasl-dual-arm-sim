'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from copy import copy, deepcopy
from dataclasses import dataclass, replace
import sys
import threading
import time
from types import SimpleNamespace
import unittest
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import EXPANDED_LOWER_MM, EXPANDED_UPPER_MM, MAX_AGE, PERIOD, SIDES, StaleLeaderFrame, TRAVEL_MM, arm_from_args, configured_send_gap, selected_sides
from dasl_rb5_sim.control.direct_rb5.controller import DirectLoop
from dasl_rb5_sim.control.direct_rb5.diagnostics import diagnostic_lines
from dasl_rb5_sim.control.direct_rb5.geometry import HeadlessClearance
from dasl_rb5_sim.control.direct_rb5.planning import cycle_fk_model
from dasl_rb5_sim.control.direct_rb5.profiles import OperatingProfile, PROFILE_FIELDS, configured_limits, profile_from_args, reference_at_speed, reference_profile, workspace_factory, workspace_from_args
from dasl_rb5_sim.control.direct_rb5.telemetry import Observation, ReadOnlyPair, confirm_physical_startup, guard_unopened_bus, reviewed_history_view
from dasl_rb5_sim.control.direct_rb5.transport import CommissionedEnvelope, CoordinatedStop, PhysicalBackend, PhysicalLifecycle
from dasl_rb5_sim.validation.direct_rb5.harness import SimulationHarness, reference_fixture_settings


class Regression(SimulationHarness, unittest.TestCase):
    def setUp(self):
        self.setup_profile(OperatingProfile())

    def test_dual_plan_and_independent_release(self):
        self.activate()
        self.assertEqual(self.loop.lifecycle.active, set(SIDES))
        for s in SIDES:
            st = self.loop.state[s]
            self.assertGreater(np.linalg.norm(st.target-st.home), 0.)
            self.assertLessEqual(np.linalg.norm(st.target-st.home), .04000001)
        self.step(False, True, .2)
        self.assertEqual(self.loop.lifecycle.active, {"right"})
        self.assertEqual(self.loop.lifecycle.backends["left"].counts["end"], 1)
        self.step()
        self.assertFalse(self.loop.lifecycle.active)
        self.assertEqual(self.loop.lifecycle.backends["right"].counts["end"], 1)

    def test_arm_flag_precedence(self):
        self.assertEqual(arm_from_args(SimpleNamespace(), {}), "both")
        self.assertEqual(arm_from_args(SimpleNamespace(), {"DASL_ARM":"right"}), "right")
        self.assertEqual(arm_from_args(SimpleNamespace(arm="left"), {"DASL_ARM":"right"}), "left")
        with self.assertRaises(ValueError):
            arm_from_args(SimpleNamespace(), {"DASL_ARM":"invalid"})

    def test_single_arm_modes(self):
        for arm in SIDES:
            with self.subTest(arm=arm):
                self.setup_profile(OperatingProfile(), arm=arm)
                peer = next(s for s in SIDES if s != arm)
                self.activate(arm == "left", arm == "right")
                self.assertEqual(self.loop.lifecycle.active, {arm})
                self.assertEqual(set(self.loop.last_proposed), {arm})
                self.assertGreater(np.linalg.norm(self.loop.state[arm].previous), 0.)
                self.assertIsNone(self.loop.state[peer].hand)
                self.assertEqual(self.loop.lifecycle.backends[peer].counts,
                                 dict(begin=0, send=0, end=0, stop=0))
                lines = dict(zip(SIDES, diagnostic_lines(self.loop, self.obs, self.now, 3.)))
                self.assertIn(f"mode={arm}", lines[arm])
                self.assertIn("selection=selected", lines[arm])
                self.assertIn("selection=monitor-only", lines[peer])
                self.assertIn("gate=MONITOR_ONLY", lines[peer])
                self.assertIn("proposed_tcp=n/a", lines[peer])
                self.step()
                self.assertEqual(self.loop.lifecycle.backends[arm].counts["end"], 1)
                self.assertFalse(self.loop.lifecycle.active)

    def test_unselected_clutch_fault(self):
        for arm in SIDES:
            for already_active in (False, True):
                with self.subTest(arm=arm, already_active=already_active):
                    self.setup_profile(OperatingProfile(), arm=arm)
                    if already_active:
                        self.activate(arm == "left", arm == "right")
                    n = self.loop.commands
                    with self.assertRaisesRegex(RuntimeError, "not enabled"):
                        self.step(True, True, .2)
                    self.assertEqual(self.loop.commands, n)
                    self.assertTrue(self.loop.lifecycle.fault)
                    self.assertTrue(all(b.counts["stop"] == 1
                                        for b in self.loop.lifecycle.backends.values()))

    def test_unselected_clutch_late_change_fault(self):
        for arm in SIDES:
            self.setup_profile(OperatingProfile(), arm=arm)
            self.activate(arm == "left", arm == "right")
            n = self.loop.commands
            with self.assertRaisesRegex(RuntimeError, "not enabled"):
                self.step(arm == "left", arm == "right", .2,
                          latest=lambda: self.frame(True, True, .2))
            self.assertEqual(self.loop.commands, n)

    def test_monitored_peer_fault_stops_selected_arm(self):
        for arm in SIDES:
            self.setup_profile(OperatingProfile(), arm=arm)
            self.activate(arm == "left", arm == "right")
            peer = next(s for s in SIDES if s != arm)
            n = self.loop.commands
            self.obs[peer] = replace(self.obs[peer], received=self.now-MAX_AGE-.001)
            with self.assertRaisesRegex(RuntimeError, f"{peer}: stale"):
                self.step(arm == "left", arm == "right", .2)
            self.assertEqual(self.loop.commands, n)
            self.assertTrue(all(b.counts["stop"] == 1
                                for b in self.loop.lifecycle.backends.values()))

    def test_recording_lifecycle_rejects_unselected_arm(self):
        for arm in SIDES:
            lifecycle = CoordinatedStop(arm=arm)
            peer = next(s for s in SIDES if s != arm)
            with self.assertRaisesRegex(RuntimeError, "not selected"):
                lifecycle.begin(peer)
            with self.assertRaisesRegex(RuntimeError, "not selected"):
                lifecycle.send(peer, np.zeros(3), np.zeros(3))
            self.assertEqual(lifecycle.backends[peer].counts["begin"], 0)
            self.assertEqual(lifecycle.backends[peer].counts["send"], 0)

    def test_physical_modes_and_profiles_mocked(self):
        for arm in ("left","right","both"):
            for reference in (False, True):
                with self.subTest(arm=arm, reference=reference):
                    cfg = reference_fixture_settings() if reference else None
                    profile = reference_profile(cfg,SimpleNamespace()) if reference else OperatingProfile()
                    lc = self.physical_fixture(arm,profile,cfg)
                    self.activate_physical(arm)
                    self.assertEqual(lc.active,set(selected_sides(arm)))
                    self.assertEqual(self.loop.commands,len(selected_sides(arm)))
                    self.assertEqual(set(self.mock_backends),set(selected_sides(arm)))
                    lc.trip("test end")
                    for b in self.mock_backends.values():
                        self.assertTrue(b.stop_event.wait(1.))

    def test_physical_envelope_rejects_unapproved_profile_and_peer(self):
        lc = self.physical_fixture("left")
        bad = deepcopy(self.envelope_data)
        bad["modes"]["left"]["radial_mm_s"] = 19.
        with self.assertRaisesRegex(ValueError,"ceiling"):
            CommissionedEnvelope(bad,"left",OperatingProfile())
        with self.assertRaisesRegex(ValueError,"does not authorize"):
            CommissionedEnvelope(self.envelope_data,"both",OperatingProfile())
        self.activate_physical("left")
        n = self.loop.commands
        self.obs["right"] = replace(self.obs["right"],q_ref=self.obs["right"].q+31)
        with self.assertRaisesRegex(RuntimeError,"right: outside commissioned"):
            self.physical_step(True,False,.2)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))
        self.assertTrue(lc.fault)

    def test_physical_release_independent_and_idle_verification(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.physical_step(False,True,.2)
        self.assertEqual(lc.active,{"right"})
        st = lc.stopping["left"]
        ack = st.future.result(timeout=1.)
        self.assertEqual(self.mock_backends["right"].counts["stop"],0)
        # Stop acknowledgement is not idle confirmation.
        lc.observe(self.obs)
        self.assertIn("left", lc.stopping)
        for dt in (.005,.01):
            self.now = ack+dt
            self.obs = {s:replace(o,received=self.now) for s,o in self.obs.items()}
            lc.observe(self.obs)
            if dt == .005:
                lc.observe(self.obs)  # Cannot count same packet twice.
                self.assertIn("left",lc.stopping)
        self.assertNotIn("left",lc.stopping)
        self.physical_step(False,True,.3)
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_physical_moving_unselected_fault(self):
        lc = self.physical_fixture("right")
        self.activate_physical("right")
        n = self.loop.commands
        self.obs["left"] = replace(self.obs["left"],robot_state=3)
        with self.assertRaisesRegex(RuntimeError,"left: unexpected robot state"):
            self.physical_step(False,True,.2)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_physical_submission_failure_stops_selected_pair(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.mock_backends["left"].fail=True
        n = self.mock_backends["right"].counts["send"]
        with self.assertRaisesRegex(RuntimeError,"submission failure"):
            self.physical_step(True,True,.2)
        self.assertEqual(self.mock_backends["right"].counts["send"],n)
        self.assertTrue(lc.fault)
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))

    def test_physical_no_deadline_bypass_or_missing_clutch_reread(self):
        for disabled in (False,True):
            lc = self.physical_fixture("left")
            with self.assertRaisesRegex(RuntimeError,"physical deadline|fresh clutch"):
                self.loop.cycle(self.frame(),self.obs,enforce_deadline=not disabled)
            self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))
            self.assertEqual(self.loop.commands,0)

    def test_physical_changed_feedback_blocks_dispatch(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        frame = self.frame(True,True,.2)
        current = dict(self.obs)
        current["right"] = replace(current["right"],q=current["right"].q+.06)
        with self.assertRaisesRegex(RuntimeError,"measured joints changed"):
            self.loop.cycle(frame,self.obs,latest=lambda:frame,
                            latest_observations=lambda:current)
        self.assertEqual(self.loop.commands,n)
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))

    def moving_samples(self, arm, changed_side, delta=.06):
        """Advancing controller-reference and encoder packets, with real FK."""
        from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
        from dasl_rb5_sim.hardware.cb06_health import assess_cb06
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace())
        lc = self.physical_fixture(arm, profile, cfg)
        self.activate_physical(arm)
        old = {s: replace(o, received=self.now-.006) for s,o in self.obs.items()}
        fresh = dict(self.obs)
        o = fresh[changed_side]
        q = o.q.copy()
        q[0] += delta
        # Measured joints lag the reference slightly, within the unchanged
        # health limit; actual and reference TCP are independently derived.
        q_ref = q.copy()
        q_ref[0] += .01
        p, r = self.models[changed_side].tcp(q)
        pr, rr = self.models[changed_side].tcp(q_ref)
        active = changed_side in lc.active
        packet = SimpleNamespace(jnt_ang=q, jnt_ref=q_ref,
            real_vs_simulation_mode=0, init_state_info=6, is_freedrive_mode=0,
            collision_detect_onoff=1, op_stat_collision_occur=0,
            op_stat_self_collision=0, op_stat_sos_flag=0, op_stat_ems_flag=0,
            op_stat_soft_estop_occur=0, default_speed=.1,
            robot_state=3 if active else 1)
        fresh[changed_side] = replace(o, q=q, q_ref=q_ref,
            tcp=np.r_[p,zyx_from_rot(r)], tcp_ref=np.r_[pr,zyx_from_rot(rr)],
            health=assess_cb06(packet, active=active), robot_state=packet.robot_state)
        frame = self.frame("left" in lc.active, "right" in lc.active, .2)
        return lc, old, fresh, frame

    def test_reference_planner_separate_from_measured_clearance(self):
        from unittest.mock import patch
        from dasl_rb5_sim.control.dual_cycle import plan_candidate
        lc, old, fresh, frame = self.moving_samples("right", "right")
        calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: calls.append((obs,inc)))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate", wraps=plan_candidate) as planner:
            self.loop.cycle(frame, fresh, latest=lambda:frame, latest_observations=lambda:fresh)
            args = planner.call_args.args
            np.testing.assert_array_equal(args[2], fresh["right"].tcp_ref[:3])
            np.testing.assert_array_equal(args[3], fresh["right"].q_ref)
        self.assertIs(calls[-1][0],fresh)
        target = self.loop.state["right"].target
        o = fresh["right"]
        dq = self.models["right"].predict(o.q_ref, target-o.tcp_ref[:3], dyaw_deg=0.)
        np.testing.assert_allclose(calls[-1][1]["right"], o.q_ref+dq-o.q, atol=1e-10)
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_advancing_feedback_revalidated_for_all_arm_modes(self):
        for arm,side in (("left","left"),("right","right"),("both","right")):
            with self.subTest(arm=arm):
                lc,old,fresh,frame = self.moving_samples(arm,side)
                calls = []
                self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: calls.append((obs,inc)))
                n = self.loop.commands
                self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
                self.assertEqual(self.loop.commands-n,len(selected_sides(arm)))
                self.assertIs(calls[-1][0],fresh)
                self.assertEqual(set(calls[-1][1]),set(selected_sides(arm)))
                self.assertIsNone(lc.fault)
                lc.trip("test end")
                self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_dual_refresh_after_first_submission(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        readings = iter((old,fresh))
        calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: calls.append((obs,inc)))
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:next(readings))
        self.assertEqual(self.loop.commands-n,2)
        self.assertIs(calls[-1][0],fresh)
        self.assertEqual(set(calls[-1][1]),set(SIDES))
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_paired_independent_progress_bound(self):
        from unittest.mock import patch
        gate = HeadlessClearance.__new__(HeadlessClearance)
        model = SimpleNamespace(
            jnt_bodyid=np.arange(1,13),
            body_parentid=np.array([0,0,1,2,3,4,5,0,7,8,9,10,11]),
            geom_bodyid=np.array([6,12]),
            geom_type=np.array([1,2]), geom_rbound=np.array([.05,.05]))
        trial = SimpleNamespace(qpos=np.zeros(12),
            geom_xpos=np.array([[1.,0.,0.],[2.,0.,0.]]),
            xanchor=np.zeros((12,3)))
        ids = dict(left=np.arange(6),right=np.arange(6,12))
        gate.scene = SimpleNamespace(model=model,
                                     data=SimpleNamespace(qpos=np.zeros(12)))
        gate.bridge = SimpleNamespace(joint_ids=ids,qpos_addresses=ids)
        gate.gate = SimpleNamespace(trial=trial,
            pairs=[(0,1,.05,False,"Inter-arm clearance")])
        gate.convert = np.radians
        mj = SimpleNamespace(mjtGeom=SimpleNamespace(mjGEOM_BOX=1,mjGEOM_MESH=2),
            mj_kinematics=lambda *a:None, mj_geomDistance=lambda *a:.25)
        inc = {side:np.array([.5,0,0,0,0,0]) for side in SIDES}
        with patch.dict(sys.modules, {"mujoco":mj}):
            self.assertTrue(gate.pair_separated(self.obs,inc))
            mj.mj_geomDistance = lambda *a:.051
            self.assertFalse(gate.pair_separated(self.obs,inc))
            mj.mj_geomDistance = lambda *a:.25
            model.geom_type[0] = 999
            self.assertFalse(gate.pair_separated(self.obs,inc))

    def test_paired_fresh_snapshot_and_serial_fallback(self):
        for separated in (True, False):
            with self.subTest(separated=separated):
                lc, old, fresh, frame = self.moving_samples("both", "right")
                calls, reads = [], []
                self.loop.max_gap_s = .050
                self.loop.paired_dispatch = True
                self.loop.clearance = SimpleNamespace(
                    validate=lambda obs, inc: calls.append((obs, inc)),
                    pair_separated=lambda *a: separated)
                # Barrier proves that both workers can enter their SDK
                # call before either returns; only for mock transports.
                if separated:
                    barrier = threading.Barrier(2, timeout=.5)
                    for b in lc.backends.values():
                        original = b.send_servo
                        def send(xyz, rpy, original=original):
                            barrier.wait()
                            original(xyz, rpy)
                        b.send_servo = send
                n = self.loop.commands
                try:
                    self.loop.cycle(frame, old, latest=lambda: frame,
                        latest_observations=lambda: reads.append(1) or fresh)
                    self.assertEqual(self.loop.commands, n+2)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(len(reads), 1 if separated else 3)
                    self.assertEqual(self.loop.last_dispatch_mode,
                                     "paired" if separated else "serial-fallback")
                    self.assertIs(calls[0][0], fresh)
                finally:
                    lc.trip("mock test complete")
                    self.assertTrue(all(b.stop_event.wait(1.) for b in lc.backends.values()))

    def test_paired_revalidation_rejects_stale_and_released(self):
        for mode in ("stale", "clutch", "clearance"):
            with self.subTest(mode=mode):
                lc, old, fresh, frame = self.moving_samples("both", "right")
                self.loop.paired_dispatch = True
                n = self.loop.commands
                def validate(obs, inc):
                    if mode == "clearance":
                        raise RuntimeError("mock clearance rejected")
                def separation(*args):
                    if mode == "stale":
                        self.now += MAX_AGE+.001
                    return True
                self.loop.clearance = SimpleNamespace(validate=validate,
                                                       pair_separated=separation)
                reads = []
                def leader():
                    reads.append(1)
                    if mode == "clutch" and len(reads)>1:
                        return self.frame(False, True, .2)
                    return SimpleNamespace(**{**vars(frame), "t_mono": self.now})
                try:
                    if mode == "clutch":
                        self.loop.cycle(frame, old, latest=leader,
                                        latest_observations=lambda:fresh)
                        self.assertIn("HOLD", self.loop.last_gate)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "stale|clearance"):
                            self.loop.cycle(frame, old, latest=leader,
                                            latest_observations=lambda:fresh)
                    self.assertEqual(self.loop.commands, n)
                finally:
                    lc.trip("mock test complete")
                    self.assertTrue(all(b.stop_event.wait(1.) for b in lc.backends.values()))

    def test_paired_hung_submission_stops_peer_without_channel_race(self):
        lc, old, fresh, frame = self.moving_samples("both", "right")
        self.loop.paired_dispatch = True
        self.loop.max_gap_s = .050
        self.loop.clearance = SimpleNamespace(validate=lambda *a:None,
                                              pair_separated=lambda *a:True)
        blocked, unblock = threading.Event(), threading.Event()
        left, right = lc.backends["left"], lc.backends["right"]
        def slow(*args):
            blocked.set()
            unblock.wait(2.)
        left.send_servo = slow
        try:
            with self.assertRaisesRegex(RuntimeError, "paired dispatch failed"):
                self.loop.cycle(frame, old, latest=lambda:frame,
                                latest_observations=lambda:fresh)
            self.assertTrue(blocked.is_set())
            self.assertTrue(right.stop_event.wait(1.))
            self.assertFalse(left.stop_event.is_set())
            self.assertTrue(lc.fault)
        finally:
            unblock.set()
            self.assertTrue(left.stop_event.wait(1.))

    def test_envelope_free_reference_feedback(self):
        _,old,fresh,frame = self.moving_samples("right","right")
        ids = {"left":np.arange(6),"right":np.arange(6,12)}
        model = SimpleNamespace(jnt_range=np.tile([-np.pi,np.pi],(12,1)))
        calls = []
        clearance = SimpleNamespace(bridge=SimpleNamespace(joint_ids=ids),
            scene=SimpleNamespace(model=model), convert=lambda q: np.deg2rad((q+180)%360-180),
            validate=lambda obs, inc: calls.append((obs,inc)))
        lc = PhysicalLifecycle("right",self.mock_backends,clock=lambda:self.now,
            clearance=clearance,joint_limits=self.loop.settings.safety.joint_limit_deg)
        lc.active.add("right")  # Existing stream, entirely mocked.
        self.loop.lifecycle = lc
        self.loop.clearance = clearance
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands-n,1)
        self.assertIsNone(lc.envelope)
        self.assertIs(calls[-1][0],fresh)
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_stationary_peer_drift_still_blocks_dispatch(self):
        lc,old,fresh,frame = self.moving_samples("left","right")
        n = self.loop.commands
        with self.assertRaisesRegex(RuntimeError,"stationary joints changed"):
            self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))

    def test_fresh_sweep_rejection_stops_before_send(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        def validate(obs,inc):
            if obs is fresh:
                raise RuntimeError("refreshed clearance rejection")
        self.loop.clearance = SimpleNamespace(validate=validate)
        n = self.loop.commands
        with self.assertRaisesRegex(RuntimeError,"refreshed clearance rejection"):
            self.loop.cycle(frame,old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_missing_reference_tcp_rejected(self):
        lc,old,fresh,frame = self.moving_samples("right","right")
        fresh["right"] = replace(fresh["right"],tcp_ref=None)
        n = self.loop.commands
        with self.assertRaisesRegex(RuntimeError,"missing controller reference"):
            self.loop.cycle(frame, old,latest=lambda:frame,latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_revalidation_can_exceed_nominal_period_within_send_gap(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        def validate(obs,inc):
            if obs is fresh:
                self.now += PERIOD+.001
        self.loop.clearance = SimpleNamespace(validate=validate)
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda: SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                        latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n+2)
        self.assertEqual(self.loop.late_cycles,0)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_dual_gap_override_is_explicit_and_bounded(self):
        cfg = reference_fixture_settings()
        for arm in ("left", "right", "both"):
            self.assertEqual(configured_send_gap(cfg, arm), .030)
        self.assertEqual(configured_send_gap(cfg, "both", 60), .060)
        self.assertEqual(cfg.safety.max_gap_s, .030)
        for arm in SIDES:
            with self.assertRaisesRegex(ValueError, "requires --arm both"):
                configured_send_gap(cfg, arm, 60)
        for invalid in (float("nan"), float("inf"), -1, 29, 60.1):
            with self.assertRaises(ValueError):
                configured_send_gap(cfg, "both", invalid)

    def test_dual_gap_accepts_45ms_and_stops_after_three_late_cycles(self):
        lc = self.physical_fixture("both", dual_send_gap_ms=60)
        self.activate_physical("both")
        self.assertEqual(self.loop.max_submission_s, .030)
        self.advance_feedback_clock(.045)
        count = self.loop.commands
        self.physical_step(True, True, .2)
        self.assertEqual(self.loop.commands, count+2)
        self.assertEqual(self.loop.late_cycles, 0)
        for _ in range(2):
            self.advance_feedback_clock(.061)
            self.physical_step(True, True, .3)
        count = self.loop.commands
        self.advance_feedback_clock(.061)
        with self.assertRaisesRegex(RuntimeError, "3 consecutive late send-gap cycles"):
            self.physical_step(True, True, .4)
        self.assertEqual(self.loop.commands, count)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_expired_planning_snapshot_requires_fresh_revalidated_pair(self):
        modes = (
            "fresh",
            "stale",
            "collision",
            "expires_during_validation",
            "stale_peer_send",
        )

        for mode in modes:
            with self.subTest(mode=mode):
                lc, old, fresh, frame = self.moving_samples("both", "right")
                self.loop.max_gap_s = .060
                n = self.loop.commands
                calls = []
                reads = 0

                def validate(obs, increments):
                    calls.append((obs, tuple(increments)))
                    if obs is old:
                        self.now += .046
                    elif mode == "collision":
                        raise RuntimeError("mock fresh-pair collision")
                    elif mode == "expires_during_validation":
                        self.now += MAX_AGE + .001

                def reread():
                    nonlocal reads
                    reads += 1
                    if mode == "stale" or (
                        mode == "stale_peer_send" and reads == 2
                    ):
                        return old
                    return {
                        side: replace(o, received=self.now)
                        for side, o in fresh.items()
                    }

                def clutch():
                    return SimpleNamespace(
                        **{**vars(frame), "t_mono": self.now}
                    )

                self.loop.clearance = SimpleNamespace(validate=validate)

                if mode == "fresh":
                    self.loop.cycle(
                        frame, old,
                        latest=clutch,
                        latest_observations=reread,
                    )
                    self.assertEqual(self.loop.commands, n + 2)
                    self.assertEqual(reads, 2)
                    self.assertEqual(set(calls[-1][1]), set(SIDES))
                    self.assertIsNot(calls[-1][0], old)
                    self.assertIsNone(lc.fault)
                    self.assertEqual(self.loop.late_cycles, 0)

                    for line in diagnostic_lines(
                        self.loop, old, self.now, 46.
                    ):
                        self.assertIn("telemetry_age=52.0 ms", line)
                        self.assertIn("last_send_pair_age=0.0 ms", line)
                else:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "stale controller telemetry|fresh-pair collision"
                    ):
                        self.loop.cycle(
                            frame, old,
                            latest=clutch,
                            latest_observations=reread,
                        )

                    self.assertEqual(
                        self.loop.commands,
                        n + (mode == "stale_peer_send")
                    )
                    self.assertIsNotNone(lc.fault)

                lc.trip("test complete")
                self.assertTrue(all(
                    b.stop_event.wait(1.)
                    for b in self.mock_backends.values()
                ))

    def test_dual_override_preserves_submission_limit(self):
        lc = self.physical_fixture("both", dual_send_gap_ms=60)
        self.activate_physical("both")
        send = self.mock_backends["left"].send_servo
        def delayed_send(xyz, rpy):
            send(xyz, rpy)
            self.now += .031
        self.mock_backends["left"].send_servo = delayed_send
        count = self.mock_backends["right"].counts["send"]
        with self.assertRaisesRegex(RuntimeError, "submission exceeded configured send gap"):
            self.physical_step(True, True, .2)
        self.assertEqual(self.mock_backends["right"].counts["send"], count)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_dual_override_does_not_extend_telemetry_freshness(self):
        lc = self.physical_fixture("both", dual_send_gap_ms=60)
        self.activate_physical("both")
        count = self.loop.commands
        self.obs["right"] = replace(self.obs["right"], received=self.now-.051)
        with self.assertRaisesRegex(RuntimeError, "stale controller telemetry"):
            self.physical_step(True, True, .2)
        self.assertEqual(self.loop.commands, count)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_taeuk_gap_accepts_24ms_and_late_recovery_resets(self):
        lc = self.physical_fixture("right")
        self.activate_physical("right")
        self.advance_feedback_clock(.024)
        self.physical_step(False,True,.2)
        self.assertAlmostEqual(self.loop.last_gap["right"],.024)
        self.assertEqual(self.loop.late_cycles,0)
        held = self.loop.state["right"].target.copy()
        self.advance_feedback_clock(.031)
        self.physical_step(False,True,.4)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertIn("HOLD (late send gap",self.loop.last_gate)
        np.testing.assert_array_equal(self.loop.state["right"].target,held)
        np.testing.assert_array_equal(self.loop.state["right"].previous,np.zeros(3))
        self.advance_feedback_clock(.020)
        self.physical_step(False,True,.5)
        self.assertEqual(self.loop.late_cycles,0)
        self.assertFalse(np.array_equal(self.loop.state["right"].target,held))
        lc.trip("test end")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_taeuk_late_streak_freezes_both_then_stops(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        held = {s:self.loop.state[s].target.copy() for s in SIDES}
        n = self.loop.commands
        for i in range(2):
            self.advance_feedback_clock(.031)
            self.physical_step(True,True,.3+i*.1)
            self.assertEqual(self.loop.commands,n+2*(i+1))
            self.assertEqual(self.loop.late_cycles,i+1)
            for s in SIDES:
                np.testing.assert_array_equal(self.loop.state[s].target,held[s])
        self.advance_feedback_clock(.031)
        with self.assertRaisesRegex(RuntimeError,"3 consecutive late send-gap cycles"):
            self.physical_step(True,True,.6)
        self.assertEqual(self.loop.commands,n+4)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_late_hold_must_pass_clearance(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.advance_feedback_clock(.031)
        n = self.loop.commands
        def blocked(obs,inc):
            self.assertEqual(set(inc),set(SIDES))
            raise RuntimeError("late hold collision")
        self.loop.clearance = SimpleNamespace(validate=blocked)
        with self.assertRaisesRegex(RuntimeError,"late hold collision"):
            self.physical_step(True,True,.3)
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_late_after_first_refresh_freezes_before_submission(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        held = {s:self.loop.state[s].target.copy() for s in SIDES}
        calls = []
        def validate(obs,inc):
            calls.append(obs)
            if obs is fresh and sum(o is fresh for o in calls)==1:
                self.now += .031
        self.loop.clearance = SimpleNamespace(validate=validate)
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda:SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                        latest_observations=lambda:fresh)
        self.assertEqual(self.loop.commands,n+2)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertGreaterEqual(sum(o is fresh for o in calls),2)
        for side in SIDES:
            np.testing.assert_array_equal(self.loop.state[side].target,held[side])
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def partial_late_fixture(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.advance_feedback_clock(.025)
        snapshot = dict(self.obs)
        calls = 0

        def latest_observations():
            nonlocal calls
            calls += 1
            if calls == 2:
                self.advance_feedback_clock(.006)
                return self.obs
            return snapshot

        frame = self.frame(True,True,.2)
        return lc, snapshot, frame, latest_observations

    def test_partial_dispatch_late_freezes_unsent_and_revalidates(self):
        lc,snapshot,frame,latest_observations = self.partial_late_fixture()
        held = {s:self.loop.state[s].target.copy() for s in SIDES}
        calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs,inc:calls.append((obs,inc)))
        n = self.loop.commands
        self.loop.cycle(frame,snapshot,latest=lambda:SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                        latest_observations=latest_observations)
        self.assertEqual(self.loop.commands,n+2)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertFalse(np.array_equal(self.loop.state["left"].target,held["left"]))
        np.testing.assert_array_equal(self.loop.state["right"].target,held["right"])
        self.assertEqual(set(calls[-1][1]),set(SIDES))
        self.assertIs(calls[-1][0],self.obs)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_partial_late_hold_clearance_failure_stops_pair(self):
        lc,snapshot,frame,latest_observations = self.partial_late_fixture()
        n = self.loop.commands
        def validate(obs,inc):
            if obs is self.obs:
                raise RuntimeError("mixed pair late hold collision")
        self.loop.clearance = SimpleNamespace(validate=validate)
        with self.assertRaisesRegex(RuntimeError,"mixed pair late hold collision"):
            self.loop.cycle(frame,snapshot,latest=lambda:SimpleNamespace(**{**vars(frame),"t_mono":self.now}),
                            latest_observations=latest_observations)
        self.assertEqual(self.loop.commands,n+1)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_late_policy_reads_fixture_settings(self):
        cfg = reference_fixture_settings()
        cfg.safety.max_gap_s = .027
        cfg.safety.max_late_cycles = 2
        lc = self.physical_fixture("left", reference_profile(cfg,SimpleNamespace()),cfg)
        self.activate_physical("left")
        self.advance_feedback_clock(.028)
        self.physical_step(True,False,.3)
        self.assertEqual(self.loop.late_cycles,1)
        self.advance_feedback_clock(.028)
        with self.assertRaisesRegex(RuntimeError,"2 consecutive late send-gap cycles"):
            self.physical_step(True,False,.4)
        self.assertTrue(self.mock_backends["left"].stop_event.wait(1.))

    def test_clutch_release_during_fresh_sweep_blocks_send(self):
        lc,old,fresh,frame = self.moving_samples("both","right")
        released = self.frame(False,True,.2)
        frames = iter((frame,frame,released))
        n = self.loop.commands
        self.loop.cycle(frame,old,latest=lambda:next(frames),latest_observations=lambda:fresh)
        self.assertIn("clutch changed during physical revalidation", self.loop.last_gate)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(self.loop.latches[s].latched for s in SIDES))
        self.assertEqual(self.loop.commands,n)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def confirm_mock_stops(self):
        lc = self.loop.lifecycle
        acks = [st.future.result(timeout=1.) for st in lc.stopping.values()]
        for dt in (.005,.010):
            self.now = max([self.now,*acks]) + dt
            self.obs = {s:replace(o,received=self.now,robot_state=1)
                        for s,o in self.obs.items()}
            lc.observe(self.obs)
        self.assertFalse(lc.stopping)

    def test_dual_slow_startup_has_no_first_cycle_servo_send(self):
        lc = self.physical_fixture("both")
        self.physical_step()
        self.physical_step(True,True)
        self.physical_step(True,True)
        begin = self.mock_backends["right"].begin_streaming
        def delay():
            begin()
            self.now += .031
        self.mock_backends["right"].begin_streaming = delay
        self.physical_step(True,True,.1)
        self.assertEqual(set(self.loop.startup_anchors),set(SIDES))
        self.assertEqual(self.loop.commands,0)
        self.assertEqual(self.loop.last_send,{})
        self.advance_feedback_clock(.020)
        self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,2)
        self.assertFalse(self.loop.startup_anchors)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_staggered_start_prepares_peer_only_after_due_send(self):
        lc = self.physical_fixture("both")
        self.activate_physical("left")
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.1)
        count = self.mock_backends["left"].counts["send"]
        begin = self.mock_backends["right"].begin_streaming
        def delay():
            self.assertGreater(self.mock_backends["left"].counts["send"],count)
            begin()
            self.now += .031
        self.mock_backends["right"].begin_streaming = delay
        self.physical_step(True,True,.2)
        self.assertIn("right",self.loop.startup_anchors)
        self.assertEqual(self.mock_backends["right"].counts["send"],0)
        self.advance_feedback_clock(.001)
        self.physical_step(True,True,.3)
        self.assertEqual(self.loop.late_cycles,1)
        self.assertEqual(self.mock_backends["right"].counts["send"],0)
        self.advance_feedback_clock(.020)
        self.physical_step(True,True,.4)
        self.assertEqual(self.mock_backends["right"].counts["send"],1)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_first_submission_refuses_unexpected_prepared_pose_drift(self):
        lc = self.physical_fixture("right")
        self.physical_step()
        self.physical_step(False,True)
        self.physical_step(False,True)
        self.physical_step(False,True,.1)
        self.assertEqual(self.loop.commands,0)
        self.obs["right"] = replace(self.obs["right"],q=self.obs["right"].q+.06)
        with self.assertRaisesRegex(RuntimeError,"pose/state changed before first"):
            self.physical_step(False,True,.2)
        self.assertEqual(self.loop.commands,0)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_tracking_policy_active_idle_and_prepared(self):
        lc = self.physical_fixture("both")
        self.activate_physical("left")
        left = replace(self.obs["left"],health=replace(
            self.obs["left"].health,tracking_error_deg=.3))
        right = replace(self.obs["right"],health=replace(
            self.obs["right"].health,tracking_error_deg=.3))
        self.loop._check_feedback("left",left)
        with self.assertRaisesRegex(RuntimeError,r"tracking 0.300 deg > 0.1 deg"):
            self.loop._check_feedback("right",right)
        excessive = replace(left,health=replace(left.health,tracking_error_deg=.501))
        with self.assertRaisesRegex(RuntimeError,r"tracking 0.501 deg > 0.5 deg"):
            self.loop._check_feedback("left",excessive)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.2)
        self.assertIn("right",self.loop.startup_anchors)
        with self.assertRaisesRegex(RuntimeError,r"tracking 0.300 deg > 0.1 deg"):
            self.loop._check_feedback("right",right)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_rejected_proposal_stops_and_latches_until_fresh_release(self):
        from unittest.mock import patch
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        count = self.loop.commands
        reason = "predicted J3 9.9 deg from its limit < 10.0 deg"
        denied = SimpleNamespace(reason=reason,plan=SimpleNamespace(stop=reason))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate",return_value=denied):
            self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,count)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(self.loop.latches[s].latched for s in SIDES))
        self.confirm_mock_stops()
        self.physical_step(True,True,.3)
        self.assertEqual(self.loop.commands,count)
        self.physical_step(False,True,.3)
        self.assertTrue(self.loop.latches["left"].latched)
        self.physical_step(False,False)
        self.assertFalse(any(self.loop.latches[s].latched for s in SIDES))
        self.physical_step(True,True)
        self.physical_step(True,True)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,count+2)
        self.assertIsNone(lc.fault)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_joint_margin_holds_recovery_until_valid_feedback_and_release(self):
        from dasl_rb5_sim._teleop.kinematics import zyx_from_rot

        lc = self.physical_fixture("both")
        self.activate_physical("both")

        count = self.loop.commands

        self.loop._interrupt("mock rejected proposal")
        self.confirm_mock_stops()

        old = self.obs["left"]

        # Synthetic fixture only: emulate a reference just inside
        # Taeuk's stop margin without changing real configuration.
        caps = list(self.loop.watch.s.joint_limit_deg)
        caps[5] = abs(old.q[5]) + 10.01
        self.loop.watch.s.joint_limit_deg = caps

        qr = old.q_ref.copy()
        qr[5] += np.copysign(.02, qr[5])

        pr, rr = self.models["left"].tcp(qr)

        self.obs["left"] = replace(
            old,
            q_ref=qr,
            tcp_ref=np.r_[pr, zyx_from_rot(rr)]
        )

        for held in (False, True, False):

            self.advance_feedback_clock(.01)
            self.physical_step(held, held)

            self.assertEqual(self.loop.commands, count)
            self.assertIsNone(lc.fault)
            self.assertFalse(lc.active)

            self.assertTrue(all(
                self.loop.latches[s].latched
                for s in SIDES
            ))

            self.assertIn(
                "left reference: J6 margin=",
                self.loop.last_gate
            )

            self.assertEqual(
                self.loop.clearance_status,
                "CHECKED (sampled model)"
            )

        # Safe reference restored; held clutches must not restart motion.
        self.obs["left"] = replace(old, received=self.now)

        self.advance_feedback_clock(.01)
        self.physical_step(True, True)

        self.assertTrue(all(
            self.loop.latches[s].latched for s in SIDES
        ))

        self.physical_step(False, False)

        self.assertFalse(any(
            self.loop.latches[s].latched for s in SIDES
        ))

        self.assertEqual(self.loop.commands, count)

    def test_recovery_margin_still_enforces_hard_limits_and_clearance(self):

        for hard in (False, True):

            with self.subTest(hard_limit=hard):

                lc = self.physical_fixture("both")
                self.activate_physical("both")

                count = self.loop.commands

                self.loop._interrupt("mock rejected proposal")
                self.confirm_mock_stops()

                caps = list(self.loop.watch.s.joint_limit_deg)

                caps[5] = (
                    abs(self.obs["left"].q[5])
                    + (-.01 if hard else 9.99)
                )

                self.loop.watch.s.joint_limit_deg = caps

                if not hard:
                    def reject(obs, inc):
                        raise RuntimeError(
                            "mock collision during recovery"
                        )

                    self.loop.clearance = SimpleNamespace(
                        validate=reject
                    )

                with self.assertRaisesRegex(
                    RuntimeError,
                    "predicted J6|mock collision during recovery"
                ):
                    self.physical_step(False, False)

                self.assertEqual(self.loop.commands, count)
                self.assertIsNotNone(lc.fault)
                self.assertFalse(lc.active)

    def test_sampled_joint_travel_proposal_is_recoverable(self):
        from unittest.mock import patch
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.loop.profile = replace(self.loop.profile,joint_travel_deg=.01)
        count = self.loop.commands
        candidate = SimpleNamespace(reason=None,plan=None,
            target=self.obs["left"].tcp[:3].copy(),
            dq=np.array([.05,0.,0.,0.,0.,0.]))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate",return_value=candidate):
            self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,count)
        self.assertIn("outside commissioning envelope (joint travel)",self.loop.last_gate)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_clutch_change_after_first_submission_stops_pair(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        frame = self.frame(True,True,.2)
        released = self.frame(True,False,.2)
        frames = iter((frame,frame,released))
        n = self.loop.commands
        self.loop.cycle(frame,self.obs,latest=lambda:next(frames),latest_observations=lambda:self.obs)
        self.assertEqual(self.loop.commands,n+1)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))
        self.assertTrue(all(self.loop.latches[s].latched for s in SIDES))

    def test_stale_leader_pauses_and_requires_new_clutch_press(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        self.advance_feedback_clock(.057)
        frame = self.frame(True,True,.2)
        frame.t_mono -= .057
        self.loop.cycle(frame,self.obs,latest=lambda:frame,latest_observations=lambda:self.obs)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNone(lc.fault)
        self.assertEqual(self.loop.leader_watch.failures,1)
        self.confirm_mock_stops()
        self.physical_step(True,True,.3)
        self.assertEqual(self.loop.leader_watch.failures,0)
        self.assertEqual(self.loop.commands,n)
        self.physical_step(False,False)
        self.assertFalse(any(self.loop.latches[s].latched for s in SIDES))
        self.physical_step(True,True)
        self.physical_step(True,True)
        self.physical_step(True,True,.1)
        self.physical_step(True,True,.2)
        self.assertEqual(self.loop.commands,n+2)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_three_consecutive_stale_leader_cycles_latch_fault(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        for i in range(2):
            self.advance_feedback_clock(.020)
            self.loop.pause_stale_leader("mock stale frame",self.obs)
            self.assertEqual(self.loop.leader_watch.failures,i+1)
        self.advance_feedback_clock(.020)
        with self.assertRaisesRegex(RuntimeError,"3 consecutive telemetry failures"):
            self.loop.pause_stale_leader("mock stale frame",self.obs)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNotNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_stale_reread_after_partial_dispatch_blocks_peer(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        frame = self.frame(True,True,.2)
        n = self.loop.commands
        calls = 0
        def latest():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise StaleLeaderFrame("mock 57 ms stale reread")
            return frame
        self.loop.cycle(frame,self.obs,latest=latest,latest_observations=lambda:self.obs)
        self.assertEqual(self.loop.commands,n+1)
        self.assertEqual(self.loop.leader_watch.failures,1)
        self.assertIsNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_recovery_stop_failure_remains_latched(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        def failed_stop():
            raise RuntimeError("mock stop failed")
        self.mock_backends["left"].request_stop = failed_stop
        # The background stop may fail before this cycle polls it, or on
        # the next cycle. Either way there must be a latched failure.
        try:
            self.loop.pause_stale_leader("mock stale frame",self.obs)
        except RuntimeError as exc:
            self.assertIn("STOP NOT CONFIRMED",str(exc))
        else:
            with self.assertRaisesRegex(RuntimeError,"mock stop failed"):
                lc.stopping["left"].future.result(timeout=1.)
            self.advance_feedback_clock(.005)
            with self.assertRaisesRegex(RuntimeError,"STOP NOT CONFIRMED"):
                self.physical_step(False,False)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNotNone(lc.fault)
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))

    def test_actual_pose_violation_not_a_recoverable_proposal(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        n = self.loop.commands
        self.loop.profile = replace(self.loop.profile,joint_travel_deg=.01)
        self.obs["left"] = replace(self.obs["left"],q=self.obs["left"].q+np.array([.02,0,0,0,0,0]))
        # Released clutch takes the zero-motion measured-pose path.
        with self.assertRaisesRegex(RuntimeError,"outside commissioning envelope"):
            self.physical_step(False,True,.2)
        self.assertEqual(self.loop.commands,n)
        self.assertIsNotNone(lc.fault)
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_fk_cache_exact_upstream_equivalence(self):
        # Distinct inputs, both models and all upstream FK consumers.
        for side in SIDES:
            model = self.models[side]
            cached = cycle_fk_model(model)
            for shift in (0., .001, .06, -.02):
                q = self.obs[side].q.copy()
                q[0] += shift
                np.testing.assert_array_equal(cached.flange(q), model.flange(q))
                self.assertEqual(cached.shoulder_margin(q), model.shoulder_margin(q))
                for a,b in zip(cached.tcp(q),model.tcp(q)):
                    np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(cached.jacobian(q),model.jacobian(q))
                np.testing.assert_array_equal(cached.predict(q, [1.,0.,0.]),
                                              model.predict(q, [1.,0.,0.]))

    def test_fk_cache_reuses_only_exact_pose_and_is_isolated(self):
        from unittest.mock import patch
        model = self.models["left"]
        q = self.obs["left"].q.copy()
        with patch.object(model, "flange", wraps=model.flange) as fk:
            cached = cycle_fk_model(model)
            cached.shoulder_margin(q)
            cached.tcp(q)
            first = cached.flange(q)
            first[:] = 0.  # Returned arrays cannot corrupt the cache.
            self.assertEqual(fk.call_count,1)
            self.assertFalse(np.all(cached.flange(q)==0.))
            q[0] += .000001
            cached.tcp(q)
            self.assertEqual(fk.call_count,2)
            cycle_fk_model(model).tcp(q)
            self.assertEqual(fk.call_count,3)

    def test_dh_cache_reuses_unchanged_joint_transforms(self):
        from unittest.mock import patch
        model = self.models["left"]
        q1 = self.obs["left"].q.copy()
        q2 = q1.copy()
        q2[0] += .01
        expected1, expected2 = model.flange(q1), model.flange(q2)
        with patch.object(model, "_dh", wraps=model._dh) as dh:
            cached = cycle_fk_model(model)
            np.testing.assert_array_equal(cached.flange(q1), expected1)
            first = dh.call_count
            self.assertGreater(first, 1)
            np.testing.assert_array_equal(cached.flange(q2), expected2)
            self.assertEqual(dh.call_count, first + 1)
            # New cycle has no previous transform state.
            np.testing.assert_array_equal(cycle_fk_model(model).flange(q2), expected2)
            self.assertEqual(dh.call_count, 2 * first + 1)

    def test_fk_cache_cleared_after_success_and_rejection(self):
        self.activate()
        self.assertIsNone(self.loop._cycle_models)
        self.now += MAX_AGE + .001
        with self.assertRaisesRegex(RuntimeError,"stale"):
            self.step(True,True)
        self.assertIsNone(self.loop._cycle_models)

    def test_physical_sdk_adapter_checked_returns(self):
        from dasl_rb5_sim.hardware.tcp_config import verified_offset
        events = []
        result = SimpleNamespace(type=lambda: "success")
        failure = SimpleNamespace(type=lambda: "error")
        robot = SimpleNamespace(
            move_servo_l=lambda *a,**kw: events.append(("servo",kw)) or result,
            task_stop=lambda *a,**kw: events.append(("stop",kw)) or result,
            eval=lambda rc,cmd,**kw: events.append((cmd,kw)) or result,
            enable_waiting_ack=lambda *a: events.append(("ack",{})) or True)
        rb5 = SimpleNamespace(rb=SimpleNamespace(ReturnType=SimpleNamespace(Success="success")),
                robot=robot, rc=object(), servo_args=(.02,.1,1.,.5),
                tcp_offset=lambda:(verified_offset("left"),0.),
                begin_streaming=lambda:events.append(("begin",{})),
                check_errors=lambda:None)
        backend = PhysicalBackend(rb5,"left")
        backend.begin_streaming()
        backend.send_servo(np.zeros(3),np.zeros(3))
        backend.request_stop()
        self.assertEqual(backend.counts,dict(begin=1,send=1,end=0,stop=1))
        self.assertEqual([event for event,_ in events],
                         ["begin","servo","task stop","ack","stop"])
        self.assertEqual(events[-1][1]["timeout"],.5)
        self.assertFalse(backend._ack_disabled_possible)
        # When ACK mode was never disabled, no restoration is necessary.
        backend.request_stop()
        self.assertEqual([event for event,_ in events[-2:]], ["stop","stop"])
        self.assertEqual(backend.counts["stop"],2)

        # Simulate the native handshake failing after a stop submission.
        backend.begin_streaming()
        robot.enable_waiting_ack = lambda *a: events.append(("ack_failed",{})) or False
        with self.assertRaisesRegex(RuntimeError,"ACK restoration failed"):
            backend.request_stop()
        self.assertEqual([event for event,_ in events[-2:]],
                         ["task stop","ack_failed"])
        self.assertEqual(backend.counts["stop"],2)
        self.assertTrue(backend._ack_disabled_possible)
        robot.enable_waiting_ack = lambda *a: True
        robot.eval = lambda *a,**kw: failure
        with self.assertRaisesRegex(RuntimeError,"initial task_stop submission"):
            backend.request_stop()
        self.assertEqual(backend.counts["stop"],2)
        robot.eval = lambda *a,**kw: result
        robot.move_servo_l=lambda *a,**kw:failure
        robot.task_stop=lambda *a,**kw:failure
        with self.assertRaisesRegex(RuntimeError,"servo submission"):
            backend.send_servo(np.zeros(3),np.zeros(3))
        with self.assertRaisesRegex(RuntimeError,"task_stop"):
            backend.request_stop()

    def test_blocked_ack_restoration_does_not_confirm_stop(self):
        from dasl_rb5_sim.hardware.tcp_config import verified_offset
        lc = self.physical_fixture("both")
        requested = threading.Event()
        waiting = threading.Event()
        unblock = threading.Event()
        result = SimpleNamespace(type=lambda: "success")

        def submit(rc, command, **kw):
            self.assertEqual(command, "task stop")
            requested.set()
            return result

        def restore(rc):
            waiting.set()
            return unblock.wait(2.)

        robot = SimpleNamespace(eval=submit, enable_waiting_ack=restore,
                                 task_stop=lambda *a, **kw: result)
        rb5 = SimpleNamespace(
            rb=SimpleNamespace(ReturnType=SimpleNamespace(Success="success")),
            robot=robot, rc=object(),
            tcp_offset=lambda: (verified_offset("left"), 0.),
            begin_streaming=lambda: None, check_errors=lambda: None)
        left = PhysicalBackend(rb5, "left")
        lc.backends["left"] = left
        lc.begin("left")
        lc.begin("right")
        try:
            lc.trip("mock emergency")
            self.assertTrue(waiting.wait(1.))
            self.assertTrue(requested.is_set())
            self.assertTrue(lc.backends["right"].stop_event.wait(1.))
            self.assertEqual(left.counts["stop"], 0)
            self.assertFalse(lc.stopping["left"].future.done())
            self.now += 3.1
            with self.assertRaisesRegex(RuntimeError, "STOP NOT CONFIRMED"):
                lc.observe(self.obs)
            self.assertIn("ack=pending", lc.stop_errors["left"])
            with self.assertRaisesRegex(RuntimeError, "stream not permitted"):
                lc.begin("left")
        finally:
            unblock.set()
            lc.stopping["left"].future.result(timeout=1.)

    def test_physical_failed_stop_still_requests_peer(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        def fail():
            raise RuntimeError("mock stop failure")
        self.mock_backends["left"].request_stop=fail
        lc.trip("fault")
        self.assertTrue(self.mock_backends["right"].stop_event.wait(1.))
        with self.assertRaisesRegex(RuntimeError,"mock stop failure"):
            lc.stopping["left"].future.result(timeout=1.)
        with self.assertRaisesRegex(RuntimeError,"STOP NOT CONFIRMED"):
            lc.observe(self.obs)

    def test_existing_workspace_rejects_reported_tcp(self):
        # An asymmetric restriction stands in for the installed workspace.
        # This uses no synthetic limits in physical mode.
        st = self.loop.state["left"]
        home = st.home.copy()
        st.workspace = SimpleNamespace(clamp=lambda p: np.minimum(p, home+np.array([.01,10.,10.])))
        self.obs["left"] = replace(self.obs["left"],tcp=self.obs["left"].tcp+np.array([.02,0,0,0,0,0]))
        with self.assertRaisesRegex(RuntimeError,"reported TCP outside DASL workspace"):
            self.step()
        self.assertEqual(self.loop.commands,0)

    def test_existing_workspace_rejects_sampled_fk(self):
        st = self.loop.state["left"]
        home = st.home.copy()
        st.workspace = SimpleNamespace(clamp=lambda p: home.copy())
        self.obs["left"] = replace(self.obs["left"], q=self.obs["left"].q+np.array([.001,0,0,0,0,0]))
        with self.assertRaisesRegex(RuntimeError,"sampled FK TCP outside DASL workspace"):
            self.step()
        self.assertEqual(self.loop.commands,0)

    def test_existing_workspace_rejects_planner_target(self):
        from unittest.mock import patch
        st = self.loop.state["left"]
        home = st.home.copy()
        st.workspace = SimpleNamespace(clamp=lambda p: home.copy())
        self.step()
        self.step(True,False)
        self.step(True,False)
        unsafe = SimpleNamespace(reason=None,target=home+np.array([1.,0.,0.]),dq=np.zeros(6))
        with patch("dasl_rb5_sim.control.dual_cycle.plan_candidate",return_value=unsafe):
            with self.assertRaisesRegex(RuntimeError,"proposed TCP outside DASL workspace"):
                self.step(True,False,.1)
        self.assertEqual(self.loop.commands,0)

    def test_held_start_and_duplicate_frame(self):
        for x in range(4): self.step(True, True, x*.1)
        self.assertEqual(self.loop.commands, 0)
        self.step()
        f = self.frame(True, False)
        for _ in range(4): self.loop.cycle(f, self.obs)
        self.assertEqual(self.loop.commands, 0)

    def test_stale_and_latched_fault(self):
        self.activate()
        n = self.loop.commands
        self.now += .051
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.step(True, True)
        self.assertEqual(self.loop.commands, n)
        self.assertTrue(all(b.counts["stop"] == 1 for b in self.loop.lifecycle.backends.values()))
        with self.assertRaisesRegex(RuntimeError, "latched"): self.step()

    def test_send_failure_stops_both(self):
        self.activate()
        self.loop.lifecycle.backends["left"].fail.add("send")
        n = self.loop.lifecycle.backends["right"].counts["send"]
        with self.assertRaisesRegex(RuntimeError, "injected"): self.step(True, True, .15)
        self.assertEqual(self.loop.lifecycle.backends["right"].counts["send"], n)
        self.assertFalse(self.loop.lifecycle.active)
        self.assertTrue(all(b.counts["stop"] == 1 for b in self.loop.lifecycle.backends.values()))

    def test_begin_failure_stops_both(self):
        self.loop.lifecycle.backends["right"].fail.add("begin")
        with self.assertRaisesRegex(RuntimeError, "injected"): self.activate(False, True)
        self.assertTrue(all(b.counts["stop"] == 1 for b in self.loop.lifecycle.backends.values()))

    def test_stop_failure_still_attempts_peer(self):
        self.activate()
        self.loop.lifecycle.backends["left"].fail.add("stop")
        with self.assertRaisesRegex(RuntimeError, "RECORDED STOP FAILURE"):
            self.loop.close()
        self.assertEqual(self.loop.lifecycle.backends["right"].counts["stop"], 1)
        self.assertTrue(self.loop.lifecycle.fault)

    def test_release_during_planning(self):
        self.activate()
        n = self.loop.commands
        self.step(True, True, .2, latest=lambda: self.frame(False, True, .2))
        self.assertEqual(self.loop.commands, n)
        self.assertEqual(self.loop.lifecycle.active, {"right"})

    def test_fault_on_peer_prevents_both_records(self):
        self.activate()
        n = self.loop.commands
        old = self.obs["right"]
        self.obs["right"] = Observation(old.q, old.tcp, old.received,
            SimpleNamespace(ok=False, tracking_error_deg=0., reasons=("fault",)))
        with self.assertRaisesRegex(RuntimeError, "controller fault"):
            self.step(True, True, .2)
        self.assertEqual(self.loop.commands, n)

    def test_clock_deadline(self):
        self.activate()
        n = self.loop.commands
        def later():
            self.now += PERIOD + .001
            return self.frame(True, True, .2)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            self.step(True, True, .2, latest=later)
        self.assertEqual(self.loop.commands, n)

    def test_only_recording_transport(self):
        with self.assertRaises(ValueError):
            CoordinatedStop({"left": object(), "right": object()})
        self.assertFalse(self.loop.lifecycle.physical)

    def test_profile_limits_and_precedence(self):
        args = SimpleNamespace(speed_mm_s=8.)
        pr = profile_from_args(args, {"DASL_SPEED_MM_S":"12", "DASL_ACCEL_MM_S2":"50"})
        self.assertEqual(pr.speed_mm_s, 8.)
        self.assertEqual(pr.accel_mm_s2, 50.)
        self.assertEqual(pr.joint_speed_deg_s, 20.)
        for field, _, cap in PROFILE_FIELDS:
            for bad in (0., -1., float("nan"), float("inf"), cap+1.):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError): replace(pr, **{field:bad})

    def test_tuned_limits_are_applied_to_both_arms(self):
        self.setup_profile(OperatingProfile(speed_mm_s=4., accel_mm_s2=50.,
                                            joint_speed_deg_s=10., lead_mm=1.))
        self.assertAlmostEqual(self.loop.limits.max_step_mm, .08)
        self.assertAlmostEqual(self.loop.limits.max_dstep_mm, .02)
        self.assertLessEqual(max(self.loop.limits.max_dq_deg), .2)
        self.assertLessEqual(self.loop.limits.max_lead_mm, 1.)
        self.activate()
        self.assertEqual(set(self.loop.last_proposed), set(SIDES))
        for side in SIDES:
            st = self.loop.state[side]
            self.assertLessEqual(np.linalg.norm(st.previous), .02000001)

    def test_rectangular_mode_no_hidden_radius(self):
        self.setup_profile(OperatingProfile(), workspace="rectangular")
        for side in SIDES:
            st = self.loop.state[side]
            offset = st.workspace.R.T @ np.array([100., 0., 0.])
            p = st.home + offset
            np.testing.assert_allclose(st.workspace.clamp(p), p, atol=1e-8)
            self.assertGreater(np.linalg.norm(offset), TRAVEL_MM)
            # Inject synthetic FK, so the sampled FK path also crosses the
            # old radius; no physical interpretation of this pose is intended.
            model = self.loop.models[side]
            original_model = model
            class ShiftedModel:
                def tcp(self, q):
                    tcp, r = original_model.tcp(q)
                    return tcp + offset, r
                def __getattr__(self, name):
                    return getattr(original_model, name)
            self.loop.models[side] = ShiftedModel()
            self.loop._check_pose(side, replace(self.obs[side], tcp=np.r_[p, self.obs[side].tcp[3:]]), np.zeros(6))
            self.loop.models[side] = original_model
            outside = st.home + st.workspace.R.T @ np.array([151.,0.,0.])
            with self.assertRaisesRegex(RuntimeError, "outside DASL workspace"):
                self.loop._check_workspace(side, outside, "test target")
            # Verify original vertical boundary for connector-down mounting.
            outside = st.home + st.workspace.R.T @ np.array([0.,0.,51.])
            with self.assertRaisesRegex(RuntimeError, "outside DASL workspace"):
                self.loop._check_workspace(side, outside, "test target")

    def test_expanded_workspace_is_explicit_and_bounded(self):
        cfg = reference_fixture_settings()
        self.assertFalse(reference_profile(cfg, SimpleNamespace()).expanded_workspace)
        for invalid in (30, 45, 60):
            with self.assertRaises(ValueError):
                reference_profile(cfg, SimpleNamespace(joint_travel_deg=invalid))
        with self.assertRaisesRegex(ValueError, "requires explicit"):
            reference_profile(cfg, SimpleNamespace(workspace="expanded"))
        for cap in (30, 45, 60):
            profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=cap))
            self.assertTrue(profile.expanded_workspace)
            self.assertEqual(profile.joint_travel_deg, cap)
            self.assertEqual(profile.speed_mm_s, cfg.mapping.speed_mm_s)
            self.assertEqual(profile.joint_caps_deg_s, (75.,60.,60.,60.,60.,60.))
        for cap in (61, float("nan"), -1):
            with self.assertRaises(ValueError):
                reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=cap))

    def test_expanded_workspace_asymmetric_world_bounds(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=30))
        for side in SIDES:
            rotation = (np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
                        if side == "left" else np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]]))
            origin = self.obs[side].tcp[:3]
            box = workspace_factory({side:rotation}, profile, "expanded")(side,origin)
            self.assertEqual(EXPANDED_LOWER_MM, (-1650., -1300., -50.))
            self.assertEqual(EXPANDED_UPPER_MM, (1650., 150., 2550.))
            for raw,expected in [([1800,200,2700], EXPANDED_UPPER_MM),
                                 ([-1800,-1500,-1200], EXPANDED_LOWER_MM),
                                 ([200,100,700],[200,100,700]),
                                 ([1500,-1000,2000],[1500,-1000,2000]),
                                 ([0,0,2300],[0,0,2300]),
                                 ([0,0,2550],[0,0,2550]),
                                 ([0,0,2600],[0,0,2550]),
                                 ([0,-1250,0],[0,-1250,0]),
                                 ([0,200,0],[0,150,0]),
                                 ([0,0,-100],[0,0,-50])]:
                p = origin+rotation.T@np.array(raw,dtype=float)
                np.testing.assert_allclose(box.world_offset(box.clamp(p)), expected, atol=1e-8)
        with self.assertRaises(ValueError):
            workspace_factory({}, OperatingProfile(), "expanded")
        with self.assertRaisesRegex(ValueError, "spherical cap"):
            workspace_from_args(SimpleNamespace(workspace="expanded", travel_mm=25.), {})

    def test_expanded_workspace_requires_matching_profile_and_clearance(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=30))
        lim = configured_limits(cfg,profile)
        rotations = {s: np.eye(3) for s in SIDES}
        factory = workspace_factory(rotations,profile,"expanded")
        with self.assertRaisesRegex(RuntimeError,"requires MuJoCo clearance"):
            DirectLoop(cfg,self.models,self.loop.watch,lim,self.obs,
                       factory,None,None,profile=profile,workspace="expanded",clock=lambda:self.now)
        with self.assertRaisesRegex(ValueError,"profile/workspace"):
            DirectLoop(cfg,self.models,self.loop.watch,lim,self.obs,
                       factory,None,None,profile=profile,workspace="rectangular",clock=lambda:self.now)

    def test_expanded_workspace_preserves_actual_pose_and_clearance_checks(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace(workspace="expanded", joint_travel_deg=30))
        lim = configured_limits(cfg,profile)
        rotations = {s: np.eye(3) for s in SIDES}
        factory = workspace_factory(rotations,profile,"expanded")
        calls = []
        guard = SimpleNamespace(validate=lambda obs,inc:calls.append(inc))
        loop = DirectLoop(cfg,self.models,self.loop.watch,lim,self.obs,
                          factory,None,None,profile=profile,workspace="expanded",
                          clock=lambda:self.now,clearance=guard)
        self.assertEqual(len(calls),1)
        def reject(obs,inc):
            raise RuntimeError("Inter-arm clearance: mocked")
        guard.validate = reject
        with self.assertRaisesRegex(RuntimeError, "Inter-arm clearance"):
            loop._check_clearance(self.obs,{})
        self.assertEqual(loop.clearance_status,"REJECTED")
        self.assertEqual(loop.commands,0)

    def _history_fixture(self):
        from dasl_rb5_sim.hardware.cb06_health import CB06Health
        pair = ReadOnlyPair(None, {s: "" for s in SIDES}, physical=True)
        now = time.monotonic()
        clean = CB06Health(True, True, 0., ())
        for s in SIDES:
            obs = replace(self.obs[s], received=now, q_ref=self.obs[s].q.copy(),
                          health=clean)
            pair._store(s, obs)
        right = pair.samples["right"]
        old = replace(right, collision_history=1,
                      health=CB06Health(False, True, 0., ("previous out-collision state 1",)))
        pair._store("right", old)
        return pair, old

    def test_recording_history_snapshot_is_read_only_and_monitored(self):
        physical, _ = self._history_fixture()
        with self.assertRaisesRegex(RuntimeError, "recording-only"):
            physical.recording_history_snapshot()

        for event in ("history changed", "self-collision reported"):
            pair, old = self._history_fixture()
            pair.physical = False
            snapshot = pair.recording_history_snapshot()
            self.assertTrue(snapshot["right"].health.ok)
            self.assertEqual(snapshot["right"].collision_history, 1)
            self.assertFalse(pair.samples["right"].health.ok)
            if event == "history changed":
                bad = replace(old, collision_history=2,
                    health=replace(old.health,
                                   reasons=("previous out-collision state 2",)))
            else:
                bad = replace(old, health=replace(old.health,
                    reasons=old.health.reasons + ("self-collision reported",)))
            pair._store("right", bad)
            pair._store("right", old)
            with self.assertRaisesRegex(RuntimeError, event):
                pair.latest()

        pair, old = self._history_fixture()
        pair.physical = False
        pair._store("right", replace(old, health=replace(old.health,
            reasons=old.health.reasons + ("out-collision reported",))))
        with self.assertRaisesRegex(RuntimeError, "out-collision reported"):
            pair.recording_history_snapshot()
        self.assertFalse(pair.history_acknowledged)

    def test_collision_history_requires_session_review(self):
        pair, old = self._history_fixture()
        self.assertFalse(pair.latest()["right"].health.ok)
        baseline = pair.begin_collision_review()
        self.assertFalse(pair.latest()["right"].health.ok)
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            pair.complete_collision_review(baseline, confirmed=False)
        pair.complete_collision_review(baseline, confirmed=True)
        self.assertTrue(pair.latest()["right"].health.ok)
        self.assertEqual(pair.latest()["right"].collision_history, 1)
        self.assertFalse(pair.samples["right"].health.ok)

    def test_single_arming_prompt_defers_collision_acknowledgement(self):
        pair, old = self._history_fixture()
        review = pair.begin_collision_review()

        preview = reviewed_history_view(old, old.collision_history)

        self.assertTrue(preview.health.ok)
        self.assertFalse(pair.history_acknowledged)
        self.assertFalse(pair.latest()["right"].health.ok)

        prompts = []

        def decline(prompt):
            prompts.append(prompt)
            return "CANCEL"

        self.assertFalse(
            confirm_physical_startup(pair, review, ask=decline)
        )

        self.assertEqual(len(prompts), 1)
        self.assertFalse(pair.history_acknowledged)

        def accept(prompt):
            prompts.append(prompt)
            self.assertFalse(pair.history_acknowledged)
            return "ARM"

        self.assertTrue(
            confirm_physical_startup(pair, review, ask=accept)
        )

        self.assertEqual(len(prompts), 2)
        self.assertTrue(pair.history_acknowledged)
        self.assertTrue(pair.latest()["right"].health.ok)

    def test_single_arming_prompt_rejects_changed_history(self):
        pair, old = self._history_fixture()
        review = pair.begin_collision_review()

        def accept_with_changed_history(prompt):
            changed = replace(
                old,
                collision_history=2,
                health=replace(
                    old.health,
                    reasons=("previous out-collision state 2",)
                )
            )
            pair._store("right", changed)
            return "ARM"

        with self.assertRaisesRegex(RuntimeError, "feedback changed"):
            confirm_physical_startup(
                pair, review,
                ask=accept_with_changed_history
            )

        self.assertFalse(pair.history_acknowledged)

    def test_collision_history_cannot_mask_current_fault(self):
        pair, old = self._history_fixture()
        live_fault = replace(old, health=replace(old.health,
            reasons=old.health.reasons + ("out-collision reported",)))
        pair._store("right", live_fault)
        with self.assertRaisesRegex(RuntimeError, "out-collision reported"):
            pair.begin_collision_review()

    def test_collision_history_same_code_current_event_latches(self):
        pair, old = self._history_fixture()
        pair.complete_collision_review(pair.begin_collision_review(), confirmed=True)
        live_fault = replace(old, health=replace(old.health,
            reasons=old.health.reasons + ("self-collision reported",)))
        pair._store("right", live_fault)
        self.assertFalse(pair.latest(for_shutdown=True)["right"].health.ok)
        pair._store("right", old)
        with self.assertRaisesRegex(RuntimeError, "self-collision reported"):
            pair.latest()
        self.assertTrue(pair.latest(for_shutdown=True)["right"].health.ok)

    def test_collision_history_changed_during_review_blocks_arming(self):
        pair, old = self._history_fixture()
        baseline = pair.begin_collision_review()
        changed = replace(old, collision_history=2,
            health=replace(old.health, reasons=("previous out-collision state 2",)))
        pair._store("right", changed)
        pair._store("right", old)
        with self.assertRaisesRegex(RuntimeError, "feedback changed"):
            pair.complete_collision_review(baseline, confirmed=True)

    def test_collision_history_changed_after_review_latches(self):
        pair, old = self._history_fixture()
        pair.complete_collision_review(pair.begin_collision_review(), confirmed=True)
        changed = replace(old, collision_history=3,
            health=replace(old.health, reasons=("previous out-collision state 3",)))
        pair._store("right", changed)
        with self.assertRaisesRegex(RuntimeError, "history changed"):
            pair.latest()
        self.assertFalse(pair.latest(for_shutdown=True)["right"].health.ok)

    def test_workspace_fault_reports_world_axis_and_excess(self):
        self.setup_profile(OperatingProfile(), workspace="rectangular")
        st = self.loop.state["left"]
        outside = st.home + st.workspace.R.T @ np.array([0., 150.02, 0.])
        with self.assertRaisesRegex(RuntimeError, r"outside DASL workspace.*world XYZ=.*excess="):
            self.loop._check_workspace("left", outside, "reference TCP")

    def test_workspace_flag_and_legacy_travel(self):
        self.assertEqual(workspace_from_args(SimpleNamespace(), {}), "rectangular")
        self.assertEqual(workspace_from_args(SimpleNamespace(benchmark=True), {}), "commissioning")
        self.assertEqual(workspace_from_args(SimpleNamespace(travel_mm=5.), {}), "commissioning")
        with self.assertRaisesRegex(ValueError, "spherical cap"):
            workspace_from_args(SimpleNamespace(workspace="rectangular", travel_mm=25.), {})

    def test_rectangular_approval_cannot_reuse_spherical_approval(self):
        self.physical_fixture("both")
        with self.assertRaisesRegex(ValueError, "does not authorize the rectangular workspace"):
            CommissionedEnvelope(self.envelope_data, "both", OperatingProfile(), "rectangular")
        spec = deepcopy(self.envelope_data)
        spec["modes"]["both"]["workspace"] = "rectangular"
        del spec["modes"]["both"]["travel_mm"]
        approved = CommissionedEnvelope(spec, "both", OperatingProfile(), "rectangular")
        self.assertEqual(approved.workspace, "rectangular")
        with self.assertRaisesRegex(ValueError, "does not authorize"):
            CommissionedEnvelope(spec, "both", OperatingProfile(), "commissioning")

    def test_physical_requires_clearance(self):
        lc = self.physical_fixture("both")
        self.loop.clearance = None
        with self.assertRaisesRegex(RuntimeError, "requires clearance"):
            self.physical_step()
        self.assertEqual(self.loop.commands, 0)
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))
        self.assertIsNotNone(lc.fault)

    def test_clearance_failure_stops_both_before_submission(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.assertIn(("left", "right"), self.mock_clearance_calls)
        count = self.loop.commands
        def reject(observations, increments):
            self.assertEqual(set(increments), set(SIDES))
            raise RuntimeError("Inter-arm clearance: mocked rejection")
        self.loop.clearance = SimpleNamespace(validate=reject)
        with self.assertRaisesRegex(RuntimeError, "Inter-arm clearance"):
            self.physical_step(True, True, .2)
        self.assertEqual(self.loop.commands, count)
        self.assertEqual(self.loop.clearance_status, "REJECTED")
        for b in self.mock_backends.values():
            self.assertTrue(b.stop_event.wait(1.))
        self.assertIsNotNone(lc.fault)

    def test_headless_dispatch_preserves_single_and_dual_sweeps(self):
        self.setup_profile(OperatingProfile())
        guard = HeadlessClearance.__new__(HeadlessClearance)
        guard.convert = lambda q: np.radians(q)
        guard.scene = SimpleNamespace(model=SimpleNamespace(jnt_range=np.tile([-7.,7.],(12,1))),
                                      data=SimpleNamespace(qpos=np.zeros(12)))
        ids = dict(left=np.arange(6), right=np.arange(6,12))
        guard.bridge = SimpleNamespace(joint_ids=ids, qpos_addresses=ids)
        calls = []
        guard.gate = SimpleNamespace(validate=lambda s,d: calls.append(s),
                                     validate_pair=lambda inc: calls.append("pair"))
        guard.validate(self.obs, {})
        self.assertEqual(calls, ["pair"])
        calls.clear()
        guard.validate(self.obs, {"right":np.zeros(6)})
        self.assertEqual(calls, ["right"])
        calls.clear()
        guard.validate(self.obs, {"left":np.zeros(6), "right":np.zeros(6)})
        self.assertEqual(calls, ["left", "right", "pair"])
        np.testing.assert_allclose(guard.scene.data.qpos, np.radians(np.r_[self.obs["left"].q,self.obs["right"].q]))

    def test_tuned_envelope_enforced(self):
        self.setup_profile(OperatingProfile(travel_mm=.01, joint_travel_deg=.01))
        side = "left"
        with self.assertRaisesRegex(RuntimeError, "outside commissioning envelope"):
            self.loop._check_pose(side, self.obs[side], np.array([1.,0,0,0,0,0]))

    def test_diagnostics_truthful_and_per_arm(self):
        self.activate()
        lines = list(diagnostic_lines(self.loop, self.obs, self.now, 6.0))
        self.assertEqual(len(lines), 2)
        for side, line in zip(SIDES, lines):
            for field in (f"side={side}", "left=PRESSED right=PRESSED",
                          "measured_tcp=[", "proposed_tcp=[", "tracking=0.000 deg",
                          "displacement_from_start=", "gate=ACCEPTED (planner only)",
                          "clearance=NOT EVALUATED", "transmission=DISABLED",
                          "telemetry_age=0.0 ms", "cycle=6.00 ms"):
                self.assertIn(field, line)
        self.step(False, True, .15)
        lines = list(diagnostic_lines(self.loop, self.obs, self.now, 1.0))
        self.assertIn("side=left", lines[0])
        self.assertIn("proposed_tcp=n/a", lines[0])
        self.assertIn("gate=n/a", lines[0])
        self.assertIn("gate=ACCEPTED (planner only)", lines[1])
        self.step()
        self.assertTrue(all("proposed_tcp=n/a" in line
                            for line in diagnostic_lines(self.loop, self.obs, self.now, 1.0)))

    def test_physical_debug_retains_fields_and_reports_send_timing(self):
        lc = self.physical_fixture("both")
        self.activate_physical("both")
        self.advance_feedback_clock(.024)
        self.physical_step(True,True,.2)
        lines = list(diagnostic_lines(self.loop,self.obs,self.now,24.0))
        self.assertEqual(len(lines),2)
        for side,line in zip(SIDES,lines):
            for field in (f"side={side}", "left=PRESSED right=PRESSED",
                          "measured_tcp=[", "proposed_tcp=[", "tracking=",
                          "displacement_from_start=", "gate=SUBMITTED",
                          "clearance=CHECKED", "transmission=ENABLED",
                          "telemetry_age=", "cycle=24.00 ms", "records=",
                          "send_gap=24.00 ms", "late_cycles=0"):
                self.assertIn(field,line)
        self.advance_feedback_clock(.031)
        self.physical_step(True,True,.4)
        for line in diagnostic_lines(self.loop,self.obs,self.now,31.0):
            self.assertIn("gate=HOLD (late send gap",line)
            self.assertIn("send_gap=31.00 ms",line)
            self.assertIn("late_cycles=1",line)
            self.assertIn("clearance=CHECKED",line)
        self.advance_feedback_clock(.020)
        self.physical_step(True,True,.5)
        for line in diagnostic_lines(self.loop,self.obs,self.now,20.0):
            self.assertIn("gate=SUBMITTED",line)
            self.assertIn("send_gap=20.00 ms",line)
            self.assertIn("late_cycles=0",line)
        lc.trip("test end")
        self.assertTrue(all(b.stop_event.wait(1.) for b in self.mock_backends.values()))

    def test_unopened_serial_cleanup(self):
        calls = []
        bus = SimpleNamespace(port=SimpleNamespace(ser=None), close=lambda: calls.append("closed"))
        guard_unopened_bus(bus)
        bus.close()
        self.assertEqual(calls, [])
        bus.port.ser = object()
        bus.close()
        self.assertEqual(calls, ["closed"])

    def test_unknown_port_cleanup_not_suppressed(self):
        calls = []
        bus = SimpleNamespace(port=object(), close=lambda: calls.append("closed"))
        guard_unopened_bus(bus).close()
        self.assertEqual(calls, ["closed"])

    def test_reference_yaml_limits_kept_and_scaled(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace())
        self.assertEqual(profile.speed_mm_s, 250.)
        self.assertEqual(profile.tangential_speed_mm_s, 360.)
        self.assertAlmostEqual(profile.lead_mm, 14.4)
        self.assertEqual(profile.joint_caps_deg_s, (75.,60.,60.,60.,60.,60.))
        scaled = reference_at_speed(profile, 100.)
        lim = configured_limits(deepcopy(cfg), scaled)
        self.assertAlmostEqual(lim.max_step_mm, 2.)
        self.assertAlmostEqual(lim.max_tangential_step_mm, 2.88)
        np.testing.assert_allclose(lim.max_dq_deg, [1.5,1.2,1.2,1.2,1.2,1.2])
        self.assertAlmostEqual(lim.max_lead_mm, 5.76)
        self.assertEqual(cfg.mapping.speed_mm_s, 250.)
        with self.assertRaises(ValueError):
            reference_profile(cfg, SimpleNamespace(speed_mm_s=251.))
        with self.assertRaises(ValueError):
            configured_limits(deepcopy(cfg), replace(profile, tangential_speed_mm_s=361.))

    def test_reference_real_planner_two_directions(self):
        cfg = reference_fixture_settings()
        profile = reference_profile(cfg, SimpleNamespace())
        for direction in ("vertical", "tangential"):
            self.setup_profile(profile, cfg, direction=direction)
            self.step()
            self.step(True,True)
            self.step(True,True)
            self.step(True,True,1.5)
            self.assertEqual(self.loop.commands, 2)
            self.assertTrue(all(np.linalg.norm(self.loop.state[s].previous)>0. for s in SIDES))

    def test_reference_override_preserves_joint_asymmetry(self):
        cfg = reference_fixture_settings()
        pr = reference_profile(cfg, SimpleNamespace(joint_speed_deg_s=70., accel_mm_s2=500., lead_mm=4.))
        self.assertEqual(pr.joint_caps_deg_s, (70.,60.,60.,60.,60.,60.))
        self.assertEqual(pr.accel_mm_s2, 500.)
        self.assertEqual(pr.lead_mm, 4.)

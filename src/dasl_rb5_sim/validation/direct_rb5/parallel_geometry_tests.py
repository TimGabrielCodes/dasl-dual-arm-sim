"""Offline multiprocessing and collision regression."""

import os
import time
import unittest

from types import SimpleNamespace
from dataclasses import replace

import numpy as np

from dasl_rb5_sim.control.direct_rb5.geometry_workers import (
    _Workers,
    ParallelGeometry,
    SingleWorkerGeometry,
)


def _fake(conn, mode, variant, unused):

    conn.send(("ready", "test"))

    try:

        while True:

            seq, q, dq = conn.recv()

            if mode in ("pair", "serial"):

                if variant == "timeout":
                    time.sleep(.5)

                if variant == "exit":
                    os._exit(1)

                if variant == "sequence":
                    seq -= 1

                if variant == "reject":
                    conn.send((seq, "test collision"))
                    continue

            conn.send((seq, None))

    except (EOFError, OSError):

        pass

    finally:

        conn.close()


class WorkerRegression(unittest.TestCase):

    def test_success_and_communication_failures(self):

        for variant in (
            "ok",
            "reject",
            "sequence",
            "exit",
            "timeout",
        ):

            with self.subTest(variant=variant):

                workers = _Workers(
                    variant,
                    None,
                    "test",
                    target=_fake,
                    timeout_s=.15,
                    startup_s=15.,
                )

                try:

                    pids = {
                        p.pid
                        for _, p in workers.children.values()
                    }

                    self.assertEqual(len(pids), 3)

                    if variant == "ok":

                        for _ in range(3):
                            workers.validate({}, {})

                        self.assertEqual(workers.seq, 3)

                    else:

                        with self.assertRaises(RuntimeError):
                            workers.validate({}, {})

                        self.assertTrue(workers.fault)

                        with self.assertRaisesRegex(
                            RuntimeError,
                            "unavailable",
                        ):
                            workers.validate({}, {})

                finally:

                    workers.close()

                self.assertFalse(workers.children)


def real_regression():

    from dasl_rb5_sim.control.direct_rb5.configuration import (
        repo_root,
        real_config,
    )

    from dasl_rb5_sim.control.direct_rb5.geometry import (
        HeadlessClearance,
    )

    from dasl_rb5_sim.control.direct_rb5.profiles import (
        mounts,
        upstream_settings,
        reference_profile,
    )

    from dasl_rb5_sim.validation.direct_rb5.harness import (
        SimulationHarness,
    )

    from dasl_rb5_sim._teleop.kinematics import (
        zyx_from_rot,
    )

    root = repo_root()
    settings = upstream_settings(root)

    _, rotations = mounts(
        root / real_config()["geometry"]["mounts"]
    )

    serial = HeadlessClearance(
        rotations,
        joint_limits=settings.safety.joint_limit_deg,
    )

    sides = ("left", "right")

    assert len(serial.gate.pairs) == 318

    baseline = {
        "left": np.array([
            197.32, -63.52, -79.95,
            52.77, -31.8, 247.95,
        ]),
        "right": np.array([
            153.62, 65.97, 81.43,
            -66.68, 154.57, 1.5,
        ]),
    }

    # Your most recent captured physical configurations.
    live_pose = {
        "left": np.array([
            180.773605, -55.357822, -53.322849,
            -7.140243, -160.294876, 342.840454,
        ]),
        "right": np.array([
            166.327576, 68.476807, 72.158203,
            -67.702324, 147.745224, -332.145416,
        ]),
    }

    live_step = {
        "left": np.array([
            -.026268, -.296972, .580994,
            -.226467, -.010054, .061653,
        ]),
        "right": np.array([
            .022410, -.251811, .221531,
            .003243, -.005452, -.031970,
        ]),
    }

    guard = ParallelGeometry(serial)

    try:

        print("===== PARALLEL GEOMETRY | OFFLINE ONLY =====")

        cases = [
            (
                baseline,
                {
                    s: np.array([v,0,0,0,0,0])
                    for s in sides
                },
            )
            for v in (.05, .2, .5)
        ]

        cases.append((live_pose, live_step))

        timings = []

        for q, dq in cases:

            obs = {
                s: SimpleNamespace(q=q[s])
                for s in sides
            }

            serial.validate(obs, dq)

            expected_separation = serial.pair_separated(
                obs, dq
            )

            for _ in range(5):

                started = time.perf_counter()

                guard.validate(obs, dq)

                timings.append(
                    (time.perf_counter()-started)*1000
                )

            assert (
                guard.pair_separated(obs, dq)
                == expected_separation
            )

        print(
            "PASS: all three sweeps at recorded poses; "
            f"max={max(timings):.3f} ms"
        )

        # Exercise the real controller path with MOCK transports.
        fixture = SimulationHarness()

        life = fixture.physical_fixture(
            "both",
            reference_profile(
                settings,
                SimpleNamespace(),
            ),
            settings,
            dual_send_gap_ms=50,
        )

        fixture.loop.clearance = guard

        try:

            fixture.activate_physical("both")
            fixture.loop.paired_dispatch = True

            count = fixture.loop.commands
            modes = []

            for i in range(30):

                fixture.advance_feedback_clock(.02)

                fixture.physical_step(
                    True,
                    True,
                    .10+.05*np.sin(i*.12),
                )

                modes.append(
                    fixture.loop.last_dispatch_mode
                )

                for side in sides:

                    o = fixture.obs[side]

                    dq = fixture.models[side].predict(
                        o.q_ref,
                        fixture.loop.state[side].target
                        - o.tcp_ref[:3],
                        dyaw_deg=0.,
                    )

                    q = o.q_ref+dq

                    xyz, rot = fixture.models[side].tcp(q)

                    tcp = np.r_[xyz, zyx_from_rot(rot)]

                    fixture.obs[side] = replace(
                        o,
                        q=q,
                        q_ref=q.copy(),
                        tcp=tcp,
                        tcp_ref=tcp.copy(),
                    )

            assert fixture.loop.commands-count == 60
            assert "paired" in modes
            assert not life.fault

            print(
                "PASS: 30 integrated mocked dual-arm cycles"
            )

        finally:

            life.trip("offline test complete")

            for backend in life.backends.values():
                assert backend.stop_event.wait(1.)

        # A predicted endpoint outside the physical bounds
        # must be rejected, including inside the workers.
        obs = {
            s: SimpleNamespace(q=baseline[s].copy())
            for s in sides
        }

        obs["left"].q[0] = (
            settings.safety.joint_limit_deg[0]-.01
        )

        dq = {
            "left": np.array([.02,0,0,0,0,0]),
            "right": np.zeros(6),
        }

        try:
            serial.validate(obs, dq)
        except RuntimeError:
            pass
        else:
            raise AssertionError(
                "serial gate accepted invalid endpoint"
            )

        try:
            guard.validate(obs, dq)
        except RuntimeError as exc:
            assert "outside display limits" in str(exc)
        else:
            raise AssertionError(
                "parallel gate accepted invalid endpoint"
            )

        assert guard.workers.fault

        print(
            "PASS: invalid endpoint rejected "
            "and worker session latched"
        )

    finally:

        guard.close()

    print("Physical servo commands sent: 0")



class SingleWorkerRegression(unittest.TestCase):

    def test_protocol(self):
        for variant in ("ok", "reject", "sequence", "exit", "timeout"):
            with self.subTest(variant=variant):
                w = _Workers(
                    variant, None, "test",
                    target=_fake,
                    timeout_s=.15,
                    startup_s=15.,
                    modes=("serial",)
                )

                try:
                    self.assertEqual(set(w.children), {"serial"})

                    if variant == "ok":
                        for dq in (
                            {},
                            {"left": np.zeros(6)},
                            {"right": np.zeros(6)},
                            {
                                s: np.zeros(6)
                                for s in ("left", "right")
                            }
                        ):
                            w.validate({}, dq)

                        self.assertEqual(w.seq, 4)
                    else:
                        with self.assertRaises(RuntimeError):
                            w.validate({}, {})

                        self.assertTrue(w.fault)
                finally:
                    w.close()

    def test_exact_idle_reuse(self):
        from unittest.mock import Mock

        g = SingleWorkerGeometry.__new__(SingleWorkerGeometry)
        g.serial = Mock()
        g.workers = Mock()
        g.workers.fault = False

        proc = Mock()
        proc.is_alive.return_value = True
        g.workers.children = {"serial": (None, proc)}
        g._idle_key = None

        o = {
            s: SimpleNamespace(q=np.zeros(6))
            for s in ("left", "right")
        }

        g.validate(o, {})
        g.validate(o, {})
        self.assertEqual(g.workers.validate.call_count, 1)

        o["right"].q[0] = .000001
        g.validate(o, {})
        self.assertEqual(g.workers.validate.call_count, 2)

        g.validate(o, {"left": np.zeros(6)})
        g.validate(o, {})
        self.assertEqual(g.workers.validate.call_count, 4)

        proc.is_alive.return_value = False

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            g.validate(o, {})

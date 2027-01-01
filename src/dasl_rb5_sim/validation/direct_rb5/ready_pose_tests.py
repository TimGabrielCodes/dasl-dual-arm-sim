import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace
import numpy as np

from dasl_rb5_sim.control.direct_rb5 import cli
from dasl_rb5_sim.control.direct_rb5 import ready_pose as r
from dasl_rb5_sim.control.direct_rb5.configuration import real_config


class ReadyTests(unittest.TestCase):

    def test_tim_expanded_defaults(self):
        from dasl_rb5_sim.control.direct_rb5.profiles import workspace_factory

        cfg = real_config()
        ws = cfg["workspace"]

        cases = [
            (["--ready"], True),

            (
                ["--ready", "--transmit"],
                True,
            ),

            (
                ["--profile", "tim"],
                True,
            ),

            (
                [
                    "--profile", "tim",
                    "--paired-dispatch",
                    "--transmit",
                ],
                True,
            ),

            (
                [
                    "--profile", "tim",
                    "--workspace", "rectangular",
                ],
                False,
            ),

            (
                [
                    "--profile", "tim",
                    "--arm", "left",
                ],
                False,
            ),

            (
                ["--profile", "taeuk"],
                False,
            ),
        ]

        for flags, expanded in cases:
            with patch.dict(
                "os.environ", {}, clear=True
            ), patch(
                "sys.argv", ["test"] + flags
            ), patch.object(
                cli, "live"
            ) as live:

                cli.main()

                profile = live.call_args.args[0]
                kw = live.call_args.kwargs

                self.assertEqual(
                    kw["workspace"],
                    "expanded" if expanded else "rectangular",
                )

                self.assertEqual(
                    profile.expanded_workspace,
                    expanded,
                )

                self.assertEqual(
                    profile.joint_travel_deg,
                    60 if expanded else 20,
                )

                if "--ready" in flags:
                    self.assertTrue(
                        kw["native_geometry"]
                    )
                    self.assertTrue(
                        kw["check_clearance"]
                    )

                if expanded:
                    box = workspace_factory(
                        {"left": np.eye(3)},
                        profile,
                        "expanded",
                    )(
                        "left",
                        np.zeros(3),
                    )

                    np.testing.assert_allclose(
                        box.clamp(np.full(3, 1e4)),
                        ws["expanded_upper_mm"],
                    )

                    np.testing.assert_allclose(
                        box.clamp(np.full(3, -1e4)),
                        ws["expanded_lower_mm"],
                    )

                    for key in (
                        "speed_mm_s",
                        "tangential_speed_mm_s",
                        "accel_mm_s2",
                        "lead_mm",
                        "joint_caps_deg_s",
                    ):
                        np.testing.assert_allclose(
                            getattr(profile, key),
                            cfg["profiles"]["tim"][key],
                        )


    def test_options(self):
        for tx in (False, True):
            args = ["teleop", "--ready"] + (
                ["--transmit"] if tx else []
            )

            with patch("sys.argv", args), patch.object(
                cli, "live"
            ) as live, patch.dict(
                "os.environ", {}, clear=True
            ):
                cli.main()

                kw = live.call_args.kwargs

                self.assertTrue(kw["ready"])
                self.assertEqual(kw["physical"], tx)
                self.assertEqual(kw["paired_dispatch"], tx)
                self.assertEqual(
                    kw["dual_send_gap_ms"],
                    50 if tx else None,
                )
                self.assertEqual(kw["arm"], "both")

    def test_sequence(self):
        cases = [
            ("dry", []),
            ("cancel", []),
            ("both", ["left", "right"]),
            ("one", ["right"]),
            ("skip", []),
            ("fail", ["left"]),
        ]

        for case, expected in cases:
            st = real_config()["startup"]

            q = {
                s: np.array(x, float)
                for s, x in st["poses"][st["pose"]].items()
            }

            if case != "skip":
                q["right"][0] += 1

            if case not in ("skip", "one"):
                q["left"][0] += 1

            calls = []

            def move(s, start, goal, *args):
                calls.append(s)

                if case == "fail":
                    raise RuntimeError("failure")

                q.update(goal)

            with patch.object(
                r, "snapshot", side_effect=lambda _: q.copy()
            ), patch.object(
                r, "configure_bare_frame"
            ), patch.object(
                r, "validate_serial_path"
            ), patch.object(
                r, "move", move
            ), patch(
                "builtins.input",
                return_value="NO" if case == "cancel" else "MOVE",
            ):
                def run():
                    return r.prepare(
                        None,
                        None,
                        None,
                        case != "dry",
                        Mock(),
                    )

                if case == "fail":
                    self.assertRaises(RuntimeError, run)
                else:
                    self.assertEqual(
                        run() is None,
                        case in ("dry", "cancel"),
                    )

                self.assertEqual(calls, expected)

    def test_sweeps(self):
        from dasl_rb5_sim.control.direct_rb5.geometry import HeadlessClearance
        from dasl_rb5_sim.control.direct_rb5.profiles import mounts
        from dasl_rb5_sim.control.direct_rb5.configuration import repo_root

        cfg = real_config()

        _, rot = mounts(
            repo_root() / cfg["geometry"]["mounts"]
        )

        g = HeadlessClearance(rot)
        r.configure_bare_frame(g)

        poses = cfg["startup"]["poses"]

        def pose(key):
            return {
                s: np.array(x, float)
                for s, x in poses[key].items()
            }

        r.validate_serial_path(
            g,
            pose("bare_frame_ready"),
            pose("tabletop_ready"),
        )

        import os

        if os.environ.get("DASL_TEST_NATIVE") == "1":
            from dasl_rb5_sim.safety.native_geometry import NativeGeometryGate

            g.gate = NativeGeometryGate(
                g.scene,
                g.bridge,
            )

            r.validate_serial_path(
                g,
                pose("bare_frame_ready"),
                pose("tabletop_ready"),
            )

    def test_motion_fault(self):
        from dasl_rb5_sim.control.direct_rb5 import ready_driver

        q = {
            s: np.zeros(6)
            for s in r.SIDES
        }

        goal = {
            **q,
            "left": np.ones(6),
        }

        with patch.object(
            ready_driver, "ReadyDriver"
        ) as driver, patch.object(
            r, "snapshot", return_value=q
        ), patch.object(
            r, "stop"
        ) as stop:
            driver.return_value.move_j.side_effect = RuntimeError(
                "no ack"
            )

            with self.assertRaisesRegex(RuntimeError, "no ack"):
                r.move(
                    "left",
                    q,
                    goal,
                    None,
                    Mock(),
                    Mock(),
                    Mock(),
                )

            stop.assert_called_once_with("left", None)

    def test_stale(self):
        pair = Mock()

        pair.latest.return_value = {
            s: SimpleNamespace(received=0.)
            for s in r.SIDES
        }

        self.assertRaisesRegex(
            RuntimeError,
            "stale",
            r.snapshot,
            pair,
        )

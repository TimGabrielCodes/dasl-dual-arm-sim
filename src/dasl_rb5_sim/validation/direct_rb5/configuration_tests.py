"""Offline configuration tests."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import yaml

from dasl_rb5_sim.control.direct_rb5.configuration import load_real_config
from dasl_rb5_sim.control.direct_rb5.profiles import (
    configured_profile, reference_profile, profile_from_args, upstream_settings
)
from .harness import reference_fixture_settings

class ConfigurationRegression(unittest.TestCase):
    def setUp(self):
        self.config = load_real_config()
        self.settings = reference_fixture_settings()

    def test_local_reference_default_matches_published_profile(self):
        args=SimpleNamespace(profile="taeuk")
        self.assertEqual(configured_profile(args,self.settings,self.config),
                         reference_profile(self.settings,args))

    def test_cli_override_parity(self):
        for kwargs in (
            dict(speed_mm_s=100.,tangential_speed_mm_s=120.),
            dict(joint_speed_deg_s=50.),
            dict(joint_caps_deg_s=[60,40,40,40,40,40]),
            dict(workspace="expanded",joint_travel_deg=50.),
            dict(lead_mm=5.,accel_mm_s2=1000.),
        ):
            args=SimpleNamespace(profile="taeuk",**kwargs)
            self.assertEqual(configured_profile(args,self.settings,self.config),
                             reference_profile(self.settings,args))

    def test_commissioning_defaults_and_env_precedence(self):
        args=SimpleNamespace(profile="commissioning")
        env={"DASL_SPEED_MM_S":"8"}
        self.assertEqual(configured_profile(args,None,self.config,env),
                         profile_from_args(args,env))
        args.speed_mm_s=6.
        self.assertEqual(configured_profile(args,None,self.config,env),
                         profile_from_args(args,env))

    def test_lower_profile_applied(self):
        self.config["profiles"]["taeuk"]["speed_mm_s"]=175.
        args=SimpleNamespace(profile="taeuk")
        self.assertEqual(configured_profile(args,self.settings,self.config).speed_mm_s,175.)
        args.speed_mm_s=200.
        with self.assertRaises(ValueError):
            configured_profile(args,self.settings,self.config)

    def test_invalid_profile_above_upstream_not_admitted(self):
        self.config["profiles"]["taeuk"]["speed_mm_s"]=251.
        with self.assertRaises(ValueError):
            configured_profile(SimpleNamespace(profile="taeuk"),self.settings,self.config)

    def test_fixed_timing_workspace_and_wiring_drift_rejected(self):
        for key,field,value in (
            ("timing","paired_send_gap_ms",60),
            ("workspace","expanded_upper_mm",[1650.,150.,3000.]),
            ("followers","left","10.0.2.7"),
        ):
            cfg=deepcopy(self.config)
            cfg[key][field]=value
            with TemporaryDirectory() as td:
                file=Path(td)/"configs/real.yaml"
                file.parent.mkdir()
                file.write_text(yaml.safe_dump(cfg))
                with self.assertRaises(ValueError):
                    load_real_config(td)

    def test_duplicate_key_and_missing_file_rejected(self):
        with TemporaryDirectory() as td:
            file=Path(td)/"configs/real.yaml"
            with self.assertRaises(FileNotFoundError):
                load_real_config(td)
            file.parent.mkdir()
            file.write_text("leader: {}\nleader: {}\n")
            with self.assertRaises(ValueError):
                load_real_config(td)

    def test_nonfinite_and_unknown_profile_keys_rejected(self):
        for update in ({"lead_mm":float("nan")},{"extra":1}):
            cfg=deepcopy(self.config)
            cfg["profiles"]["taeuk"].update(update)
            with TemporaryDirectory() as td:
                file=Path(td)/"configs/real.yaml"
                file.parent.mkdir()
                file.write_text(yaml.safe_dump(cfg))
                with self.assertRaises(ValueError):
                    load_real_config(td)

    def test_tim_matches_pinned_upstream(self):
        settings = upstream_settings()
        tim = configured_profile(SimpleNamespace(profile="tim"), settings, self.config)
        self.assertEqual(tim, reference_profile(settings, SimpleNamespace()))
        self.assertEqual(tim, configured_profile(SimpleNamespace(profile="taeuk"),
                                                settings, self.config))

    def test_tim_tuning_is_independent(self):
        self.config["profiles"]["tim"]["speed_mm_s"] = 175.
        tim = configured_profile(SimpleNamespace(profile="tim"), self.settings, self.config)
        taeuk = configured_profile(SimpleNamespace(profile="taeuk"), self.settings, self.config)
        self.assertEqual(tim.speed_mm_s, 175.)
        self.assertEqual(taeuk.speed_mm_s, 250.)

    def test_tim_rejects_excessive_caps(self):
        for field, value in (("speed_mm_s", 251.), ("accel_mm_s2", 2501.),
                             ("tangential_speed_mm_s", 361.),
                             ("joint_caps_deg_s", [76., 60., 60., 60., 60., 60.])):
            cfg = deepcopy(self.config)
            cfg["profiles"]["tim"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                configured_profile(SimpleNamespace(profile="tim"), self.settings, cfg)
        self.config["profiles"]["tim"]["speed_mm_s"] = 175.
        with self.assertRaises(ValueError):
            configured_profile(SimpleNamespace(profile="tim", speed_mm_s=200.),
                               self.settings, self.config)

    def test_tim_invalid_yaml_rejected(self):
        for update in ({"lead_mm": float("nan")}, {"extra": 1},
                       {"joint_caps_deg_s": [75., 60.]}):
            cfg = deepcopy(self.config)
            cfg["profiles"]["tim"].update(update)
            with TemporaryDirectory() as td:
                file = Path(td)/"configs/real.yaml"
                file.parent.mkdir()
                file.write_text(yaml.safe_dump(cfg))
                with self.assertRaises(ValueError):
                    load_real_config(td)

    def test_tim_cli_routes_to_existing_reference_controller(self):
        import os
        from unittest.mock import patch
        from contextlib import redirect_stdout
        from io import StringIO
        from dasl_rb5_sim.control.direct_rb5 import cli
        for name, transmit in (("tim", False), ("Tim", True)):
            args = ["direct_rb5_teleop.py", "--profile", name,
                    "--arm", "both", "--workspace", "rectangular"]
            if transmit:
                args += ["--transmit"]
            with patch.dict(os.environ, {}, clear=True), \
                 patch("sys.argv", args), \
                 patch.object(cli, "upstream_settings", return_value=self.settings), \
                 patch.object(cli, "live") as live, redirect_stdout(StringIO()):
                cli.main()
                live.assert_called_once()
                self.assertEqual(live.call_args.args[0],
                                 reference_profile(self.settings, SimpleNamespace()))
                self.assertEqual(live.call_args.kwargs["physical"], transmit)

    def test_commissioning_transmit_still_rejected(self):
        from unittest.mock import patch
        from contextlib import redirect_stderr
        from io import StringIO
        from dasl_rb5_sim.control.direct_rb5 import cli
        with patch("sys.argv", ["direct_rb5_teleop.py", "--transmit",
                                "--profile", "commissioning"]), \
             patch.object(cli, "live") as live, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as exc:
                cli.main()
            self.assertEqual(exc.exception.code, 2)
            live.assert_not_called()

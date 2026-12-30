'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
import argparse
from dataclasses import dataclass, replace
import unittest
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import arm_from_args, configured_send_gap, recording_timing
from dasl_rb5_sim.control.direct_rb5.profiles import OperatingProfile, ReferenceProfile, profile_from_args, reference_at_speed, reference_profile, upstream_settings, workspace_from_args
from dasl_rb5_sim.control.direct_rb5.runtime import live


from .configuration import real_config
from .profiles import configured_profile

def main():
    config = real_config()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--regression", action="store_true")
    mode.add_argument("--geometry-regression", action="store_true",
                      help="offline installed geometry smoke/timing check; no hardware I/O")
    mode.add_argument("--benchmark", action="store_true", help="offline five-profile timing test")
    mode.add_argument(
        "--transmit",
        action="store_true",
        help="explicit physical transmission using Taeuk settings and MuJoCo",
    )
    parser.add_argument("--profile", choices=("commissioning","taeuk"), default="commissioning",
                        help="taeuk reads upstream real/robot YAML; required for physical transmission")
    parser.add_argument("--arm", choices=("left","right","both"),
                        help="select planner arm(s); overrides DASL_ARM (default both)")
    parser.add_argument("--workspace", choices=("rectangular","commissioning","expanded"),
                        help="rectangular default, commissioning radius, or explicit asymmetric expanded candidate")
    parser.add_argument("--check-clearance", action="store_true",
                        help="also run existing headless geometry checks during recording-only live operation")
    parser.add_argument("--leader-port", default=config["leader"]["port"], help="RB-Y1 serial device")
    parser.add_argument("--speed-mm-s", "--speed", type=float, help="Cartesian radial/vertical cap")
    parser.add_argument("--tangential-speed", dest="tangential_speed_mm_s", type=float,
                        help="separate tangential cap (Taeuk profile only)")
    parser.add_argument("--joint-speeds", dest="joint_caps_deg_s", nargs=6, type=float,
                        metavar="DEG_S", help="six per-joint caps (Taeuk profile only)")
    parser.add_argument("--accel-mm-s2", "--accel", type=float, help="acceleration ceiling")
    parser.add_argument("--joint-speed-deg-s", "--joint-speed", type=float, help="uniform joint speed ceiling")
    parser.add_argument("--travel-mm", "--travel", type=float, help="legacy commissioning sphere radius (max 25); not used in rectangular mode")
    parser.add_argument("--joint-travel-deg", "--joint-travel", type=float,
                        help="relative joint envelope (max 20 normally, up to 60 only with expanded workspace)")
    parser.add_argument("--lead-mm", "--lead", type=float, help="target lead ceiling")
    parser.add_argument("--debug-hz", type=float, default=config["diagnostics"]["frequency_hz"], help="status frequency, 0 < Hz <= 5")
    parser.add_argument("--dual-send-gap-ms", type=float,
                        help="explicit dual-arm commissioning candidate, up to 60 ms; upstream default unchanged")
    parser.add_argument("--paired-dispatch", action="store_true",
                        help="opt-in dual dispatch candidate with serial fallback")
    parser.add_argument("--benchmark-speeds", type=float, nargs=5, metavar="MM_S",
                        help="five distinct speed caps; default 20/40/60/80/100%% of --speed")
    parser.add_argument("--benchmark-cycles", type=int, default=100,
                        help="cycles per profile, 20 to 5000 (default 100)")
    parser.add_argument(
        "--record-timing-ms", nargs=2, type=float,
        metavar=("PERIOD", "GAP"),
        help="recording-only dual-arm timing with clearance"
    )

    args = parser.parse_args()

    if args.record_timing_ms is not None:
        if (args.transmit or args.regression or args.geometry_regression
                or args.benchmark or not args.check_clearance
                or args.profile != "taeuk"):
            parser.error(
                "--record-timing-ms requires recording-only Taeuk with --check-clearance"
            )
        try:
            if arm_from_args(args) != "both":
                raise ValueError("--record-timing-ms requires --arm both")
            recording_timing(args.record_timing_ms)
        except ValueError as exc:
            parser.error(str(exc))

    if args.paired_dispatch:
        if not args.transmit or arm_from_args(args) != "both":
            parser.error("--paired-dispatch requires --transmit --arm both")
        if args.dual_send_gap_ms is None:
            args.dual_send_gap_ms = config["timing"]["paired_send_gap_ms"]
        if args.dual_send_gap_ms > config["timing"]["paired_send_gap_ms"]:
            parser.error("paired dispatch candidate uses at most 50 ms")
    if args.dual_send_gap_ms is not None and not args.transmit:
        parser.error("--dual-send-gap-ms requires --transmit and --arm both")
    if args.geometry_regression:
        from dasl_rb5_sim.validation.direct_rb5.benchmarks import geometry_regression
        geometry_regression()
        return

    if args.transmit and args.profile != "taeuk":
        parser.error("--transmit requires --profile taeuk")
    if args.regression:
        from dasl_rb5_sim.validation.direct_rb5.regression import Regression
        from dasl_rb5_sim.validation.direct_rb5.configuration_tests import ConfigurationRegression
        suite = unittest.TestSuite([
            unittest.defaultTestLoader.loadTestsFromTestCase(Regression),
            unittest.defaultTestLoader.loadTestsFromTestCase(ConfigurationRegression),
        ])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(not result.wasSuccessful())
    if args.check_clearance and (args.regression or args.benchmark):
        parser.error("--check-clearance is for live operation")
    if args.profile == "commissioning" and (args.tangential_speed_mm_s is not None
                                            or args.joint_caps_deg_s is not None):
        parser.error("separate tangential/per-joint caps require the Taeuk profile")
    try:
        arm = arm_from_args(args)
        workspace = workspace_from_args(args)
        if workspace == "expanded" and (args.profile != "taeuk" or args.benchmark):
            raise ValueError("expanded workspace requires Taeuk and live geometry checks")
        settings = upstream_settings() if args.profile == "taeuk" else None
        profile = configured_profile(args, settings, config)
        if args.dual_send_gap_ms is not None:
            configured_send_gap(settings, arm, args.dual_send_gap_ms)
        if not np.isfinite(args.debug_hz) or not 0 < args.debug_hz <= 5.:
            raise ValueError("--debug-hz must be in (0, 5]")
        if not 20 <= args.benchmark_cycles <= 5000:
            raise ValueError("--benchmark-cycles must be 20 to 5000")
        if args.benchmark_speeds is not None and not args.benchmark:
            raise ValueError("--benchmark-speeds requires --benchmark")
        if args.benchmark:
            speeds = args.benchmark_speeds or [profile.speed_mm_s*i/5 for i in range(1,6)]
            if len(set(speeds)) != 5:
                raise ValueError("five distinct benchmark speeds required")
            for speed in speeds:
                if not np.isfinite(speed) or not 0 < speed <= profile.speed_mm_s + 1e-9:
                    raise ValueError("benchmark speed exceeds the selected profile cap")
                if type(profile) is OperatingProfile:
                    replace(profile, speed_mm_s=speed)
                else:
                    reference_at_speed(profile, speed)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.benchmark:
        from dasl_rb5_sim.validation.direct_rb5.benchmarks import benchmark, benchmark_reference
        if isinstance(profile, ReferenceProfile):
            raise SystemExit(benchmark_reference(profile, speeds, args.benchmark_cycles, settings, arm=arm, workspace=workspace))
        raise SystemExit(benchmark(profile, speeds, args.benchmark_cycles, arm=arm, workspace=workspace))
    live(
        profile,
        args.debug_hz,
        args.leader_port,
        arm=arm,
        physical=args.transmit,
        workspace=workspace,
        check_clearance=args.check_clearance,
        dual_send_gap_ms=args.dual_send_gap_ms,
        record_timing=args.record_timing_ms,
        paired_dispatch=args.paired_dispatch,
    )

"""Hardware-free tests for the physical RB-Y1 leader input path.

Every test uses scripted fake buses and an injectable clock. Nothing
opens a serial port or sends a packet.
"""

import csv
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dasl_rb5_sim.inputs import leader_diagnostics
from dasl_rb5_sim.inputs.leader_hardware import (
    HardwareLeaderSource,
    LeaderConnectionError,
    LeaderFrameError,
    LeaderStaleError,
    LeaderTimeoutError,
)
from dasl_rb5_sim.inputs.rby1 import DualRBY1Leader, drive

TICKS = 4096
LEFT_IDS = range(7, 14)
RIGHT_IDS = range(7)
TOOL_LEFT = 0x81
TOOL_RIGHT = 0x80


def raw_tool(button, trigger=0):
    """Encode a tool register as the leader firmware reports it."""
    return (trigger << 16) | (button << 8)


class FakeSync:
    """Stands in for GroupSyncRead: serves present-position ticks by ID."""

    def __init__(self, ticks, missing=()):
        self.ticks = dict(ticks)
        self.missing = set(missing)

    def txRxPacket(self):
        return 0

    def isAvailable(self, dxl_id, address, length):
        return dxl_id not in self.missing and dxl_id in self.ticks

    def getData(self, dxl_id, address, length):
        return self.ticks[dxl_id] & 0xFFFFFFFF


class FakePH:
    """Stands in for the packet handler: serves tool register reads."""

    def __init__(self, tools):
        self.tools = dict(tools)

    def read4ByteTxRx(self, port, device, address):
        return self.tools[device], 0, 0


def fake_leader(ticks, tools, missing=()):
    """A DualRBY1Leader with its hardware attributes replaced by fakes."""
    bus = DualRBY1Leader.__new__(DualRBY1Leader)
    bus.port = None
    bus.ph = FakePH(tools)
    bus.sync = FakeSync(ticks, missing)
    return bus


def standard_ticks():
    right = {i: 100 * (i + 1) for i in RIGHT_IDS}
    left = {i: -50 * (i - 6) for i in LEFT_IDS}
    return {**right, **left}


def standard_tools(left_button=0, right_button=0, left_trigger=0, right_trigger=0):
    return {
        TOOL_LEFT: raw_tool(left_button, left_trigger),
        TOOL_RIGHT: raw_tool(right_button, right_trigger),
    }


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class ScriptedBus:
    """Scripted stand-in for DualRBY1Leader used by HardwareLeaderSource.

    Each entry in `script` is returned by read_raw_frame in order. An
    exception instance is raised. A callable is invoked (it may block).
    The last entry repeats once the script is exhausted.
    """

    def __init__(self, script, open_errors=()):
        self.script = list(script)
        self.open_errors = list(open_errors)
        self.opened = False
        self.closed = False
        self.calls = 0

    def open(self, *args, **kwargs):
        if self.open_errors:
            return self.open_errors
        self.opened = True
        return []

    def close(self):
        self.closed = True

    def read_raw_frame(self):
        self.calls += 1
        item = self.script[0] if len(self.script) == 1 else self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item()
        return item


def frame(q=None, raw_left=None, raw_right=None):
    q = np.zeros((2, 7)) if q is None else q
    return (
        np.asarray(q, dtype=float),
        raw_tool(0) if raw_left is None else raw_left,
        raw_tool(0) if raw_right is None else raw_right,
    )


class DualRBY1ReadTests(unittest.TestCase):
    """Golden tests for the existing synchronized acquisition logic."""

    def test_read_frame_returns_both_arms_in_row_order(self):
        bus = fake_leader(
            standard_ticks(),
            standard_tools(left_button=1, right_button=0),
        )
        q, buttons = bus.read_frame()

        expected_right = np.array([100 * (i + 1) for i in RIGHT_IDS]) / TICKS * 2 * np.pi
        expected_left = np.array([-50 * (i - 6) for i in LEFT_IDS]) / TICKS * 2 * np.pi

        self.assertEqual(q.shape, (2, 7))
        np.testing.assert_allclose(q[0], expected_left)
        np.testing.assert_allclose(q[1], expected_right)
        self.assertEqual(buttons, (True, False))

    def test_read_raw_frame_exposes_trigger_bits(self):
        bus = fake_leader(
            standard_ticks(),
            standard_tools(left_trigger=500, right_trigger=1000),
        )
        q, raw_left, raw_right = bus.read_raw_frame()
        self.assertEqual(raw_left >> 16, 500)
        self.assertEqual(raw_right >> 16, 1000)
        self.assertEqual(q.shape, (2, 7))

    def test_each_clutch_is_independent(self):
        for pressed in ((1, 0), (0, 1), (1, 1), (0, 0)):
            with self.subTest(pressed=pressed):
                bus = fake_leader(
                    standard_ticks(),
                    standard_tools(left_button=pressed[0], right_button=pressed[1]),
                )
                _, buttons = bus.read_frame()
                self.assertEqual(buttons, (bool(pressed[0]), bool(pressed[1])))

    def test_missing_right_joint_raises(self):
        bus = fake_leader(standard_ticks(), standard_tools(), missing=[3])
        bus.sync.txRxPacket = lambda: 1
        with self.assertRaises(OSError):
            bus.read_frame()

    def test_missing_left_joint_raises(self):
        bus = fake_leader(standard_ticks(), standard_tools(), missing=[10])
        with self.assertRaises(OSError):
            bus.read_frame()

    def test_invalid_clutch_byte_raises(self):
        for bad in (2, 255):
            with self.subTest(bad=bad):
                bus = fake_leader(
                    standard_ticks(),
                    {**standard_tools(), TOOL_RIGHT: raw_tool(bad)},
                )
                with self.assertRaises(OSError):
                    bus.read_frame()

    def test_failed_tool_read_raises(self):
        bus = fake_leader(standard_ticks(), standard_tools())
        bus.ph.read4ByteTxRx = lambda *a: (0, 1, 0)
        with self.assertRaises(OSError):
            bus.read_frame()


class FakeSimulation:
    """Minimal simulation surface used by rby1.drive."""

    def __init__(self, steps_before_stop=None):
        self.dt = 0.02
        self.time = 0
        self.steps = 0
        self.recovers = 0
        self.last_q = np.zeros((2, 7))
        self.budget = steps_before_stop

    def is_running(self):
        return True

    def render(self):
        pass

    def step(self, q, clutches=(True, True)):
        self.steps += 1
        self.last_q = np.asarray(q)
        return {"accepted": True, "reason": None,
                "observation": {"leader_positions": self.last_q.copy()}}

    def recover(self, q, clutches=(True, True)):
        self.recovers += 1
        return self.step(q, clutches)


class SourceTests(unittest.TestCase):
    def make(self, script, clock=None, **kwargs):
        bus = ScriptedBus(script)
        clock = clock or FakeClock()
        options = dict(max_age_s=0.05, timeout_s=0.1, max_failures=3, clock=clock)
        options.update(kwargs)
        source = HardwareLeaderSource("/dev/fake", bus_factory=lambda port: bus, **options)
        source.open()
        return source, bus, clock

    def test_open_failure_is_connection_error(self):
        bus = ScriptedBus([frame()], open_errors=["port missing"])
        source = HardwareLeaderSource("/dev/fake", bus_factory=lambda port: bus)
        with self.assertRaises(LeaderConnectionError):
            source.open()

    def test_bus_factory_failure_is_connection_error(self):
        def factory(port):
            raise OSError("no device")

        source = HardwareLeaderSource("/dev/fake", bus_factory=factory)
        with self.assertRaises(LeaderConnectionError):
            source.open()

    def test_read_before_any_frame_is_timeout(self):
        source, _, _ = self.make([frame()])
        with self.assertRaises(LeaderTimeoutError):
            source.read()

    def test_fresh_frame_is_returned_in_drive_format(self):
        q = np.full((2, 7), 0.1)
        source, _, _ = self.make([frame(q, raw_tool(1), raw_tool(0))])
        source._step()
        out_q, buttons = source.read()
        np.testing.assert_allclose(out_q, q)
        self.assertEqual(buttons, (True, False))

    def test_clutches_are_independent_in_frame(self):
        source, _, _ = self.make([frame(raw_left=raw_tool(0), raw_right=raw_tool(1))])
        source._step()
        self.assertEqual(source.read()[1], (False, True))

    def test_trigger_values_are_decoded(self):
        source, _, _ = self.make([frame(raw_left=raw_tool(0, 500), raw_right=raw_tool(1, 1000))])
        source._step()
        latest = source.latest()
        self.assertEqual(latest.trigger_left, 500)
        self.assertEqual(latest.trigger_right, 1000)

    def test_frame_older_than_max_age_is_stale(self):
        clock = FakeClock()
        source, _, _ = self.make([frame()], clock=clock, max_age_s=0.05, timeout_s=0.1)
        source._step()
        clock.advance(0.06)
        with self.assertRaises(LeaderStaleError):
            source.read()

    def test_frame_older_than_timeout_is_timeout(self):
        clock = FakeClock()
        source, _, _ = self.make([frame()], clock=clock, max_age_s=0.05, timeout_s=0.1)
        source._step()
        clock.advance(0.2)
        with self.assertRaises(LeaderTimeoutError):
            source.read()

    def test_identical_frames_with_fresh_age_are_not_faults(self):
        clock = FakeClock()
        same = frame(np.full((2, 7), 0.2))
        source, _, _ = self.make([same], clock=clock)
        for _ in range(5):
            source._step()
            clock.advance(0.01)
            source.read()
        self.assertEqual(source.stats.unchanged, 4)
        self.assertEqual(source.stats.failures, 0)

    def test_repeated_reads_may_exceed_acquisition_rate(self):
        clock = FakeClock()
        source, _, _ = self.make([frame()], clock=clock)
        source._step()
        for _ in range(100):
            source.read()
        self.assertEqual(source.stats.failures, 0)

    def test_transient_errors_below_limit_do_not_fail(self):
        clock = FakeClock()
        source, _, _ = self.make(
            [OSError("glitch"), OSError("glitch"), frame()],
            clock=clock,
            max_failures=3,
        )
        source._step()
        source._step()
        source._step()
        self.assertEqual(source.stats.failures, 2)
        source.read()

    def test_persistent_errors_end_in_connection_error(self):
        source, _, _ = self.make([OSError("unplugged")], max_failures=3)
        for _ in range(3):
            source._step()
        with self.assertRaises(LeaderConnectionError):
            source.read()

    def test_success_resets_consecutive_failure_count(self):
        clock = FakeClock()
        source, _, _ = self.make(
            [OSError("a"), OSError("b"), frame(), OSError("c"), OSError("d"), frame()],
            clock=clock,
            max_failures=3,
        )
        for _ in range(6):
            source._step()
        source.read()

    def test_invalid_shape_counts_as_failure(self):
        source, _, _ = self.make([(np.zeros((3, 7)), 0, 0)])
        source._step()
        self.assertEqual(source.stats.failures, 1)
        with self.assertRaises(LeaderTimeoutError):
            source.read()

    def test_non_finite_joint_counts_as_failure(self):
        q = np.zeros((2, 7))
        q[1, 4] = math.nan
        source, _, _ = self.make([(q, 0, 0)])
        source._step()
        self.assertEqual(source.stats.failures, 1)

    def test_invalid_clutch_byte_counts_as_failure(self):
        source, _, _ = self.make([(np.zeros((2, 7)), 0x0200, 0)])
        source._step()
        self.assertEqual(source.stats.failures, 1)

    def test_wait_first_frame_times_out_without_data(self):
        source, _, _ = self.make([frame()])
        with self.assertRaises(LeaderTimeoutError):
            source.wait_first_frame(0.02)

    def test_wait_first_frame_returns_once_data_arrives(self):
        source, _, _ = self.make([frame()])
        source._step()
        self.assertEqual(source.wait_first_frame(0.5).seq, 1)

    def test_invalid_frame_error_is_distinct_type(self):
        self.assertTrue(issubclass(LeaderFrameError, Exception))


class ThreadedSourceTests(unittest.TestCase):
    def test_close_stops_thread_and_closes_port(self):
        bus = ScriptedBus([frame()])
        source = HardwareLeaderSource(
            "/dev/fake", bus_factory=lambda port: bus,
            max_age_s=0.5, timeout_s=1.0, poll_s=0.001,
        )
        source.open()
        source.start()
        time.sleep(0.02)
        self.assertTrue(source.close(join_timeout_s=1.0))
        self.assertTrue(bus.closed)

    def test_hung_read_becomes_timeout_and_shutdown_is_safe(self):
        release = threading.Event()
        entered = threading.Event()

        def hang():
            entered.set()
            release.wait(5.0)
            return frame()

        bus = ScriptedBus([frame(), hang])
        source = HardwareLeaderSource(
            "/dev/fake", bus_factory=lambda port: bus,
            max_age_s=0.02, timeout_s=0.05, poll_s=0.001,
        )
        source.open()
        source.start()
        self.assertTrue(entered.wait(1.0))
        time.sleep(0.1)
        with self.assertRaises(LeaderTimeoutError):
            source.read()

        # The thread is stuck inside the bus read: shutdown must not
        # close the port under it.
        self.assertFalse(source.close(join_timeout_s=0.05))
        self.assertFalse(bus.closed)
        self.assertTrue(source.orphaned)

        release.set()
        time.sleep(0.05)
        self.assertTrue(source.close(join_timeout_s=1.0))
        self.assertTrue(bus.closed)

    def test_thread_death_from_persistent_errors_is_connection_error(self):
        bus = ScriptedBus([OSError("unplugged")])
        source = HardwareLeaderSource(
            "/dev/fake", bus_factory=lambda port: bus,
            max_age_s=0.05, timeout_s=0.1, max_failures=2, poll_s=0.001,
        )
        source.open()
        source.start()
        deadline = time.monotonic() + 1.0
        while source.thread_alive() and time.monotonic() < deadline:
            time.sleep(0.005)
        with self.assertRaises(LeaderConnectionError):
            source.read()
        source.close(join_timeout_s=1.0)

    def test_context_manager_closes_on_exit(self):
        bus = ScriptedBus([frame()])
        with HardwareLeaderSource(
            "/dev/fake", bus_factory=lambda port: bus,
            max_age_s=0.5, timeout_s=1.0, poll_s=0.001,
        ) as source:
            time.sleep(0.02)
            source.read()
        self.assertTrue(bus.closed)


class DriveIntegrationTests(unittest.TestCase):
    """Connection loss during teleoperation must end in an exception."""

    def test_connection_loss_stops_drive_without_further_steps(self):
        clock = FakeClock()
        bus = ScriptedBus([frame(), frame(), OSError("unplugged")], )
        source = HardwareLeaderSource(
            "/dev/fake", bus_factory=lambda port: bus,
            max_age_s=0.05, timeout_s=0.1, max_failures=1, clock=clock,
        )
        source.open()
        sim = FakeSimulation()

        def read():
            source._step()
            return source.read()

        with self.assertRaises(LeaderConnectionError):
            drive(sim, read)

        self.assertEqual(sim.steps, 2)
        self.assertEqual(sim.recovers, 0)

def forbidden_factory(port_name):
    raise AssertionError("the hardware bus must not be opened")


class DiagnosticsCliTests(unittest.TestCase):
    def run_cli(self, argv, bus=None):
        factory = (lambda port: bus) if bus is not None else forbidden_factory
        return leader_diagnostics.main(argv, bus_factory=factory)

    def test_check_without_device_never_opens_bus(self):
        code = leader_diagnostics.main(
            ["check", "--port", "/dev/does-not-exist-rby1"],
            bus_factory=forbidden_factory,
        )
        self.assertEqual(code, 1)

    def test_seconds_below_one_is_config_error(self):
        code = self.run_cli(["monitor", "--synthetic", "--seconds", "0"])
        self.assertEqual(code, 2)

    def test_synthetic_monitor_writes_csv_with_trigger_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "leaders.csv"
            code = self.run_cli(
                ["monitor", "--synthetic", "--seconds", "1", "--csv", str(path)],
            )
            self.assertEqual(code, 0)
            with path.open() as f:
                rows = list(csv.reader(f))
        header = rows[0]
        for column in ("trigger_left", "trigger_right", "clutch_left", "clutch_right"):
            self.assertIn(column, header)
        self.assertGreater(len(rows), 1)

    def test_monitor_reports_connection_loss_with_exit_code_one(self):
        bus = ScriptedBus([OSError("unplugged")])
        with tempfile.TemporaryDirectory() as tmp:
            code = self.run_cli(
                ["monitor", "--seconds", "1", "--csv", str(Path(tmp) / "x.csv")],
                bus=bus,
            )
        self.assertEqual(code, 1)

    def test_out_of_limit_frame_exits_with_violation_code(self):
        q = np.zeros((2, 7))
        q[0, 0] = 10.0  # far outside any URDF joint limit
        bus = ScriptedBus([(q, raw_tool(0), raw_tool(0))])
        with tempfile.TemporaryDirectory() as tmp:
            code = self.run_cli(
                ["monitor", "--seconds", "1", "--csv", str(Path(tmp) / "x.csv")],
                bus=bus,
            )
        self.assertEqual(code, 3)


class SeparationTests(unittest.TestCase):
    """Hardware code must not leak into simulation or Gradio."""

    def test_gradio_and_adapters_do_not_import_hardware(self):
        import ast

        root = Path(__file__).resolve().parents[1] / "src" / "dasl_rb5_sim"
        forbidden = ("leader_hardware", "leader_diagnostics", "rby1", "dynamixel")
        for folder in ("interfaces", "adapters", "core", "scenes"):
            for path in (root / folder).rglob("*.py"):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    names = []
                    if isinstance(node, ast.Import):
                        names = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        names = [node.module or ""]
                    for name in names:
                        for bad in forbidden:
                            self.assertNotIn(bad, name, f"{path} imports {name}")

    def test_hardware_source_does_not_import_simulation(self):
        import ast

        path = Path(__file__).resolve().parents[1] / "src/dasl_rb5_sim/inputs/leader_hardware.py"
        text = path.read_text()
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                module = getattr(node, "module", None) or ""
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [module]
                for name in names:
                    self.assertNotIn("simulation", name)
                    self.assertNotIn("core.engine", name)
                    self.assertNotIn("interfaces", name)


if __name__ == "__main__":
    unittest.main()

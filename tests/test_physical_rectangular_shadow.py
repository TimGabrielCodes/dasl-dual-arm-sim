"""Offline regression tests for examples/physical_rectangular_shadow.py and the
right-arm supervisor. Shadow only: nothing here contacts a controller or a leader.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import physical_rectangular_shadow as shadow  # noqa: E402

from dasl_rb5_sim.hardware.cb06_health import assess_cb06  # noqa: E402
from dasl_rb5_sim.hardware.transmit import InvalidApproval, ServoSender  # noqa: E402
from dasl_rb5_sim.safety.command_gate import CommandGate, GateInputs  # noqa: E402
from dasl_rb5_sim.safety.right_arm_supervisor import (  # noqa: E402
    RejectionLatch,
    TelemetryWatchdog,
    verified_shutdown,
)
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation  # noqa: E402
from dasl_rb5_sim.simulation import Simulation  # noqa: E402
from shared_planner_interactive import TEST_HOME_DEG, Session, resolve  # noqa: E402

PROFILE = {"speed": 15.0, "accel": 100.0, "joint_speed": 10.0, "lead": 2.0}
ARGS = ["--speed", "15", "--accel", "100", "--joint-speed", "10", "--lead", "2", "--joint-travel", "20"]


class SpyBackend:
    def __init__(self):
        self.calls = 0

    def send_servo(self, *args, **kwargs):
        self.calls += 1


class SpyChannel:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.closed = name, fail, 0

    def close(self):
        self.closed += 1
        if self.fail:
            raise OSError("close failed")


def good_inputs(**over):
    base = dict(
        side="right", target_mm=np.array([470.0, -112.0, 372.0]), dq_deg=np.zeros(6),
        max_dq_deg=np.full(6, 1.0), telemetry_age_s=0.01, max_age_s=0.1,
        tracking_error_deg=0.0, tracking_tol_deg=shadow.TRACKING_TOL_DEG, interlock_allowed=True,
    )
    base.update(over)
    return GateInputs(**base)


@pytest.fixture
def session_factory():
    sims = []

    def build():
        rig = DASLWorkstation()
        sim = Simulation(viewer=False, workstation=rig, workstation_clearance=0.020)
        sims.append(sim)
        home = {s: np.asarray(TEST_HOME_DEG, float) for s in ("left", "right")}
        return Session(resolve("rectangular", profile="commissioning"), sim, rig, home, PROFILE, 25.0, 20.0)

    yield build


def frame(raw_right=0):
    return SimpleNamespace(q=np.zeros((2, 7)), raw_left=0, raw_right=raw_right, seq=0)


def fetch_from(session, *, received_age=0.0):
    def fetch():
        q = session.q["right"].copy()
        sdata = shadow.simulated_sdata(q)
        return q, sdata, time.monotonic() - received_age, assess_cb06(sdata, active=False)
    return fetch



# --- transmission guards -------------------------------------------------------

def test_sender_is_disabled_and_never_calls_backend():
    spy = SpyBackend()
    sender = ServoSender(backend=spy, enabled=False)
    approval = CommandGate().evaluate(good_inputs()).approval
    assert sender.send(approval, [0.0, 0.0, 0.0]) is False
    assert spy.calls == 0 and sender.transmitted_count == 0


def test_no_backend_refuses_even_if_enabled():
    sender = ServoSender(backend=shadow._NoBackend(), enabled=False)
    approval = CommandGate().evaluate(good_inputs()).approval
    assert sender.send(approval, [0.0, 0.0, 0.0]) is False


def test_sender_refuses_unapproved_command():
    with pytest.raises(InvalidApproval):
        ServoSender(backend=SpyBackend(), enabled=False).send(
            SimpleNamespace(side="right", target_mm=(1, 2, 3)), [0.0, 0.0, 0.0])


def test_locked_left_arm_is_always_rejected(session_factory):
    decision = shadow.locked_decision(session_factory(), CommandGate())
    assert not decision.accepted and any("interlock" in r for r in decision.reasons)


def test_left_gate_rejects_even_with_good_inputs():
    decision = CommandGate().evaluate(good_inputs(side="left", interlock_allowed=False,
                                                  interlock_reason="left locked"))
    assert not decision.accepted and decision.approval is None


@pytest.mark.parametrize("over, expected", [
    (dict(telemetry_age_s=1.0), "stale telemetry"),
    (dict(tracking_error_deg=1.2), "tracking error"),
    (dict(controller_faults=("collision",)), "controller: collision"),
    (dict(envelope_reason="physical Cartesian travel 26 mm"), "envelope"),
    (dict(dq_deg=np.full(6, 5.0)), "joint speed limit"),
])
def test_gate_rejects_each_supervision_failure(over, expected):
    decision = CommandGate().evaluate(good_inputs(**over))
    assert not decision.accepted and any(expected in r for r in decision.reasons)


def test_physical_travel_is_25mm_sphere_independent_of_rectangle():
    home = np.array([460.0, -110.0, 370.0])
    assert shadow.physical_travel_reason(home + [24.0, 0, 0], home) is None
    assert "physical Cartesian travel" in shadow.physical_travel_reason(home + [26.0, 0, 0], home)
    assert shadow.physical_travel_reason(home + [100.0, 0, 0], home) is not None


# --- rejection latch -----------------------------------------------------------

def test_latch_holds_until_release_not_on_good_frames():
    latch = RejectionLatch()
    latch.reject(["envelope: x"])
    latch.observe_clutch(True)   # still pressed: a good frame does not clear it
    assert not latch.allows_proposal()
    latch.observe_clutch(False)  # released: cleared
    assert latch.allows_proposal()


def test_rejected_proposal_latches_the_controller(session_factory):
    session = session_factory()
    gate = CommandGate()
    sender = ServoSender(backend=shadow._NoBackend(), enabled=False)
    controller = shadow.ShadowController(session, gate, sender, fetch_from(session), max_age_s=0.1)
    controller.latch.reject(["clearance: test"])
    line = controller.step(frame(raw_right=1 << 8))  # pressed: must stay latched
    assert "LATCHED" in line and controller.sent_targets == []
    line = controller.step(frame(raw_right=0))       # released: cleared
    assert "LATCHED" not in line


# --- watchdog, communication failure, exceptions, Ctrl+C -------------------------

def test_watchdog_fails_closed_then_latches_after_repeated_failures(session_factory):
    session = session_factory()
    calls = {"n": 0}

    def broken():
        calls["n"] += 1
        raise ConnectionError("link down")

    controller = shadow.ShadowController(session, CommandGate(), ServoSender(backend=shadow._NoBackend()),
                                         broken, max_age_s=0.1)
    lines = [controller.step(frame()) for _ in range(shadow.WATCHDOG_MAX_FAILURES + 1)]
    assert "NO VALID TELEMETRY" in lines[0]
    assert controller.watchdog.faulted
    assert "FAULTED" in lines[-1]
    # Good frames do not clear a latched fault; only an explicit reset does.
    controller.fetch = fetch_from(session)
    assert "FAULTED" in controller.step(frame())
    controller.watchdog.reset()
    assert not controller.watchdog.faulted


def test_stale_telemetry_is_a_failure(session_factory):
    session = session_factory()
    controller = shadow.ShadowController(session, CommandGate(), ServoSender(backend=shadow._NoBackend()),
                                         fetch_from(session, received_age=5.0), max_age_s=0.1)
    assert "NO VALID TELEMETRY" in controller.step(frame())
    assert controller.sent_targets == []


def test_one_failure_recovers_without_latching():
    wd = TelemetryWatchdog(0.1, max_failures=3)
    assert not wd.record_failure("blip")
    assert wd.record_ok(0.01)
    assert wd.failures == 0 and not wd.faulted


def test_shutdown_disables_sender_and_closes_every_channel_even_on_error():
    sender = ServoSender(backend=SpyBackend(), enabled=True)
    good, bad, later = SpyChannel("telemetry"), SpyChannel("leader", fail=True), SpyChannel("aux")
    report = verified_shutdown(sender, channels=[good, bad, later])
    assert sender.enabled is False
    assert good.closed == 1 and later.closed == 1
    assert report.sender_disabled and report.transmitted_count == 0
    assert not report.ok and report.close_errors and "leader" in report.close_errors[0]


def test_run_shuts_down_on_exception_and_reraises(monkeypatch):
    def boom(self, frame):
        raise RuntimeError("planner exploded")

    monkeypatch.setattr(shadow.ShadowController, "step", boom)
    args = shadow.build_parser().parse_args(ARGS + ["--headless", "--ticks", "5",
                                                    "--test-leader", "--test-startup", "--test-telemetry"])
    with pytest.raises(RuntimeError, match="planner exploded"):
        shadow.run(args)


def test_run_handles_ctrl_c_with_verified_shutdown(monkeypatch, capsys):
    def interrupt(self, frame):
        raise KeyboardInterrupt

    monkeypatch.setattr(shadow.ShadowController, "step", interrupt)
    args = shadow.build_parser().parse_args(ARGS + ["--headless", "--ticks", "5",
                                                    "--test-leader", "--test-startup", "--test-telemetry"])
    report = shadow.run(args)
    out = capsys.readouterr().out
    assert "Ctrl+C" in out and report.sender_disabled and report.transmitted_count == 0


# --- startup, parser and source checks -----------------------------------------

def test_profile_and_workspace_are_fixed_not_selectable():
    parser = shadow.build_parser()
    parser.parse_args(ARGS)
    for extra in (["--profile", "original"], ["--workspace", "sphere"], ["--config", "rectangular"]):
        with pytest.raises(SystemExit):
            parser.parse_args(ARGS + extra)


def test_commissioning_values_are_required():
    with pytest.raises(SystemExit):
        shadow.build_parser().parse_args(["--joint-travel", "20"])


def test_startup_read_uses_telemetry_port_only(monkeypatch):
    ports = []

    class Recorder:
        def __init__(self, ip, port):
            ports.append(port)

        def request_data(self, timeout):
            return None

        def close(self):
            pass

    monkeypatch.setattr(shadow, "CompleteChannel", Recorder)
    with pytest.raises(RuntimeError, match="no valid frame"):
        shadow.read_state("right", "10.0.2.7", attempts=2)
    assert ports == [5001]


def test_module_has_no_command_path():
    source = (ROOT / "examples/physical_rectangular_shadow.py").read_text()
    assert "Cobot(" not in source and "5000" not in source
    assert "servoj" not in source.lower() and "movej" not in source.lower()
    assert source.count("send_servo(") == 1


def test_headless_shadow_transmits_nothing(capsys):
    args = shadow.build_parser().parse_args(ARGS + ["--headless", "--ticks", "120",
                                                    "--test-leader", "--test-startup", "--test-telemetry"])
    report = shadow.run(args)
    out = capsys.readouterr().out
    assert report.transmitted_count == 0 and report.ok
    assert "Shutdown: sender disabled=True | transmitted=0 | ok=True" in out
    assert "LEFT LOCKED" in out


def test_stationary_follower_offset_saturates_at_planner_lead_cap(session_factory):
    """Shadow never transmits, so the physical TCP stays put. The planner target then
    leads the TCP until the planner's own lead cap (0.6 mm = lead_per_step x per-cycle
    step) binds. The 2 mm LEAD_MM check is not the one that binds."""
    session = session_factory()
    start_tcp = session.tcp("right").copy()
    start_q = session.q["right"].copy()
    limits = session.limits
    offsets = []
    session.gates["right"].wait_release = False
    session.tick(frame(raw_right=0))                  # released read arms the clutch
    for k in range(60):
        session.q["right"] = start_q.copy()          # physical follower stays stationary
        session.last_proposal.clear()
        leader = np.zeros((2, 7))
        leader[1, 0] = 0.002 * (k + 1)                 # operator moves the leader slowly
        session.tick(SimpleNamespace(q=leader, raw_left=0, raw_right=1 << 8, seq=k))
        if "right" in session.last_proposal:
            offsets.append(float(np.linalg.norm(session.last_proposal["right"][0] - start_tcp)))
    assert offsets, "expected at least one accepted proposal"
    assert max(offsets) == pytest.approx(limits.max_lead_mm, abs=1e-4)
    assert limits.max_lead_mm == pytest.approx(0.6)
    assert session.lead_mm == 2.0 and max(offsets) < session.lead_mm


def test_combined_workspace_equals_physical_sphere_for_commissioning_travel():
    """With 25 mm of travel inside a 150/150/50 box, the combined workspace must give
    exactly the physical application's ApprovedRange result, for any request."""
    from dasl_rb5_sim.safety.dual_envelope import ApprovedRange
    from dasl_rb5_sim.safety.rectangular_workspace import CombinedWorkspace

    rig = DASLWorkstation()
    home = np.array([460.0, -110.0, 370.0])
    combined = CombinedWorkspace(home, rig.rotation("right"), 25.0)
    sphere = ApprovedRange(home, 25.0)
    rng = np.random.default_rng(1)
    for _ in range(500):
        p = home + rng.uniform(-300, 300, 3)
        np.testing.assert_allclose(combined.clamp(p), sphere.clamp(p), atol=1e-9)


def test_combined_workspace_refuses_sphere_larger_than_box():
    from dasl_rb5_sim.safety.rectangular_workspace import CombinedWorkspace

    with pytest.raises(ValueError):
        CombinedWorkspace(np.zeros(3), np.eye(3), 60.0)


def test_shadow_and_physical_planner_produce_identical_proposals(monkeypatch):
    """Recorded inputs: every plan_candidate call the shadow makes is replayed through
    the physical application's call pattern (its ApprovedRange at the verified home TCP,
    same limits, same lead). Targets, joint increments and reasons must match exactly."""
    import shared_planner_interactive as spi_mod
    from dasl_rb5_sim.control.dual_cycle import plan_candidate as real_plan
    from dasl_rb5_sim.safety.dual_envelope import ApprovedRange

    records = []

    def recording(*args):
        out = real_plan(*args)
        records.append(([np.array(a, copy=True) if isinstance(a, np.ndarray) else a for a in args], out))
        return out

    monkeypatch.setattr(spi_mod, "plan_candidate", recording)
    rig = DASLWorkstation()
    sim = Simulation(viewer=False, workstation=rig, workstation_clearance=0.020)
    home = {s: np.asarray(TEST_HOME_DEG, float) for s in ("left", "right")}
    offsets = {s: shadow.verified_offset(s) for s in ("left", "right")}
    biases = {"left": np.zeros(3), "right": np.array([1.0, -1.0, 0.5])}
    session = Session(resolve("rectangular", profile="commissioning"), sim, rig, home, PROFILE,
                      25.0, 20.0, tcp_offsets=offsets, biases=biases, planner_sphere_mm=25.0)
    session.gates["right"].wait_release = False
    session.tick(frame(raw_right=0))
    for k in range(120):
        leader = np.zeros((2, 7))
        leader[1, 0] = 0.004 * (k + 1)
        leader[1, 2] = 0.002 * np.sin(k / 5.0)
        session.tick(SimpleNamespace(q=leader, raw_left=0, raw_right=1 << 8, seq=k))
    assert len(records) > 20

    home_tcp_right = session.home_tcp["right"]
    compared = 0
    for args, shadow_out in records:
        prev_target, goal, measured, q, model, _ws, limits, watch, prev_step, lead = args
        physical_ws = ApprovedRange(home_tcp_right, 25.0)   # the physical application's object
        physical_out = real_plan(prev_target, goal, measured, q, model, physical_ws, limits,
                                 watch, prev_step, lead)
        assert physical_out.reason == shadow_out.reason
        if shadow_out.target is None:
            assert physical_out.target is None
        else:
            np.testing.assert_allclose(physical_out.target, shadow_out.target, atol=1e-9)
            np.testing.assert_allclose(physical_out.dq, shadow_out.dq, atol=1e-9)
        compared += 1
    assert compared == len(records)
    clamped = [o for _a, o in records if o.target is not None
               and abs(np.linalg.norm(o.target - home_tcp_right) - 25.0) < 1e-3]
    assert clamped, "recorded inputs must include proposals clamped at the 25 mm sphere"


def test_physical_travel_slack_is_floating_point_only():
    home = np.array([460.0, -110.0, 370.0])
    assert shadow.physical_travel_reason(home + [25.0 + 1e-9, 0, 0], home) is None
    assert shadow.physical_travel_reason(home + [25.0 + 1e-3, 0, 0], home) is not None
    assert shadow.PHYSICAL_TRAVEL_SLACK_MM <= 1e-6

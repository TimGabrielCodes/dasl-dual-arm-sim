"""Mocked tests of the physical shutdown path: stop acknowledgement, idle verification,
communication failures, exceptions and Ctrl+C. No controller or backend is contacted."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.safety.right_arm_supervisor import (  # noqa: E402
    idle_from_sdata,
    physical_shutdown,
)


class FakeClock:
    """Deterministic clock: each sleep advances time, so timeouts are reached."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def run(sides, stop, read_idle, **kw):
    clock = FakeClock()
    return physical_shutdown(sides, stop=stop, read_idle=read_idle, clock=clock,
                             sleep=clock.sleep, poll_s=0.1, idle_timeout_s=1.0, **kw)


def test_no_streaming_side_is_ok_and_contacts_nothing():
    calls = []
    report = run([], lambda s: calls.append(("stop", s)), lambda s: calls.append(("idle", s)))
    assert report.ok and report.sides == {} and calls == []


def test_acknowledged_stop_and_idle_is_ok():
    report = run(["right"], lambda s: True, lambda s: True)
    assert report.ok and report.sides["right"].stop_acknowledged and report.sides["right"].idle_verified


def test_stop_retried_until_acknowledged():
    answers = iter([False, False, True])
    report = run(["right"], lambda s: next(answers), lambda s: True)
    assert report.ok
    assert report.sides["right"].errors == ["stop not acknowledged", "stop not acknowledged"]


def test_never_acknowledged_stop_fails_the_side():
    report = run(["right"], lambda s: False, lambda s: True, retries=3)
    assert not report.ok and not report.sides["right"].stop_acknowledged


def test_idle_not_verified_before_timeout_fails():
    report = run(["right"], lambda s: True, lambda s: False)
    assert not report.ok
    assert report.sides["right"].stop_acknowledged and not report.sides["right"].idle_verified
    assert "idle not verified before timeout" in report.sides["right"].errors


def test_communication_failure_during_stop_is_recorded_then_retried():
    attempts = {"n": 0}

    def flaky(side):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionError("link dropped")
        return True

    report = run(["right"], flaky, lambda s: True)
    assert report.ok
    assert any(e.startswith("stop: ConnectionError") for e in report.sides["right"].errors)


def test_communication_failure_during_idle_check_is_recorded_and_retried():
    seq = iter([RuntimeError("timeout"), True])

    def read_idle(side):
        item = next(seq)
        if isinstance(item, Exception):
            raise item
        return item

    report = run(["right"], lambda s: True, read_idle)
    assert report.ok
    assert any(e.startswith("idle: RuntimeError") for e in report.sides["right"].errors)


def test_one_side_failing_does_not_skip_the_other():
    def stop(side):
        if side == "left":
            raise OSError("left unreachable")
        return True

    report = run(["left", "right"], stop, lambda s: True)
    assert not report.ok
    assert not report.sides["left"].ok
    assert report.sides["right"].ok


def test_keyboard_interrupt_propagates_to_caller_for_guarded_shutdown():
    def stop(side):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(["right"], stop, lambda s: True)


def test_guarded_run_performs_shutdown_on_ctrl_c_and_exceptions():
    events = []

    def guarded(body):
        try:
            body()
        except BaseException:
            events.append(run(["right"], lambda s: True, lambda s: True).ok)
            raise

    with pytest.raises(KeyboardInterrupt):
        guarded(lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(RuntimeError):
        guarded(lambda: (_ for _ in ()).throw(RuntimeError("planner error")))
    assert events == [True, True]


def _sdata(**over):
    base = dict(
        real_vs_simulation_mode=0, init_state_info=6, is_freedrive_mode=0,
        collision_detect_onoff=1, op_stat_collision_occur=0, op_stat_self_collision=0,
        op_stat_sos_flag=0, op_stat_ems_flag=0, op_stat_soft_estop_occur=0,
        default_speed=0.05, robot_state=1,
        jnt_ang=[0.0, 0.0, 105.0, 0.0, 90.0, 0.0], jnt_ref=[0.0, 0.0, 105.0, 0.0, 90.0, 0.0],
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_idle_check_accepts_a_clean_idle_state():
    assert idle_from_sdata(_sdata()) is True


@pytest.mark.parametrize("over", [
    dict(robot_state=3),                       # active, not idle
    dict(op_stat_ems_flag=1),                  # emergency stop flag
    dict(op_stat_collision_occur=1),           # collision reported
    dict(jnt_ref=[0.0, 0.0, 105.0, 0.0, 90.0, 5.0]),  # tracking error above tolerance
])
def test_idle_check_rejects_unsafe_states(over):
    assert idle_from_sdata(_sdata(**over)) is False


def test_idle_check_treats_missing_or_bad_data_as_not_idle():
    assert idle_from_sdata(None) is False
    assert idle_from_sdata(SimpleNamespace()) is False

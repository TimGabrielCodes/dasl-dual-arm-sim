"""Fake-controller regression tests for clutch release and shutdown ordering.

Uses a recording fake RB5 only. Nothing here imports rbpodo or opens a socket.
The release callback mirrors stop_active: task_stop first, then the idle wait.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.control.stop_dispatch import ServoStreamState  # noqa: E402

RPY = {"left": np.array([90.0, 0.0, -90.0]), "right": np.array([90.0, 0.0, -90.0])}
HOLD_S = 0.3
PERIOD_S = 0.02
OLD_TARGET = np.array([420.0, -110.0, 310.0])
NEW_TARGET = np.array([400.0, -90.0, 300.0])
MOTION = {"send_servo", "move_servo_l", "move_servo_j", "move_j", "move_l",
          "move_speed_j", "move_speed_l", "servo_j", "servo_l"}


class FakeRB5:
    """Records every call. Motion methods exist so tests can prove none were made."""

    def __init__(self, task_stop_error=None, idle_error=None):
        self.calls = []
        self.task_stop_error = task_stop_error
        self.idle_error = idle_error

    def task_stop(self):
        self.calls.append(("task_stop",))
        if self.task_stop_error is not None:
            raise self.task_stop_error
        if self.idle_error is not None:
            raise self.idle_error

    def end_streaming(self, xyz, rpy, hold_s, period_s):
        self.calls.append(("end_streaming", np.array(xyz, dtype=float).copy()))

    def emergency_stop(self):
        self.calls.append(("emergency_stop",))

    def move_speed_j(self, *a):
        self.calls.append(("move_speed_j",))

    def send_servo(self, *a):
        self.calls.append(("send_servo",))

    def names(self):
        return [c[0] for c in self.calls]


def make_stream(side="left", target=OLD_TARGET):
    st = ServoStreamState()
    st.side = side
    st.target = target.copy()
    return st


def stop_active_for(rb):
    """Stand-in for the script's stop_active: task_stop, then the idle wait."""
    def stop(side):
        rb.task_stop()
    return stop


def shutdown(st, rb, error=None):
    return st.shutdown({"left": rb, "right": rb}, error, RPY, HOLD_S, PERIOD_S)


# 1. Successful clutch release followed by clean exit ---------------------------

def test_release_then_clean_exit_sends_only_the_release_stop():
    rb = FakeRB5()
    st = make_stream()
    st.release(stop_active_for(rb))
    assert st.side is None and st.target is None
    assert shutdown(st, rb, error=None) is None
    assert rb.names() == ["task_stop"]


# 2. Ctrl+C during clutch release ----------------------------------------------

def test_ctrl_c_during_release_after_task_stop_never_ends_streaming():
    rb = FakeRB5()
    st = make_stream()

    def interrupted(side):
        rb.task_stop()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        st.release(interrupted)
    # Script's KeyboardInterrupt handler: exit_error stays None.
    action = shutdown(st, rb, error=None)
    assert action == "emergency_stop"
    assert "end_streaming" not in rb.names()
    assert rb.names() == ["task_stop", "emergency_stop"]


def test_ctrl_c_during_release_keeps_side_so_shutdown_still_stops():
    rb = FakeRB5()
    st = make_stream()

    def interrupted(side):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        st.release(interrupted)
    assert st.side == "left"
    assert shutdown(st, rb, error=None) == "emergency_stop"


# 3. task_stop failure -----------------------------------------------------------

def test_task_stop_failure_leaves_side_set_and_shutdown_uses_emergency_stop():
    rb = FakeRB5(task_stop_error=RuntimeError("Stop not acknowledged"))
    st = make_stream()
    with pytest.raises(RuntimeError, match="Stop not acknowledged"):
        st.release(stop_active_for(rb))
    assert st.side == "left"
    action = shutdown(st, rb, error=RuntimeError("Stop not acknowledged"))
    assert action == "emergency_stop"
    assert rb.names() == ["task_stop", "emergency_stop"]


def test_idle_timeout_after_task_stop_uses_emergency_stop_not_end_streaming():
    rb = FakeRB5(idle_error=RuntimeError("Both controllers not idle"))
    st = make_stream()
    with pytest.raises(RuntimeError, match="not idle"):
        st.release(stop_active_for(rb))
    assert shutdown(st, rb, error=RuntimeError("Both controllers not idle")) == "emergency_stop"
    assert "end_streaming" not in rb.names()


# 4. Re-engagement after release --------------------------------------------------

def test_reengagement_after_release_ends_streaming_on_the_new_target_only():
    rb = FakeRB5()
    st = make_stream(target=OLD_TARGET)
    st.release(stop_active_for(rb))

    # Re-engagement sets side and a fresh target, as the script does.
    st.side = "right"
    st.target = NEW_TARGET.copy()

    assert shutdown(st, rb, error=None) == "end_streaming"
    assert rb.names() == ["task_stop", "end_streaming"]
    end_target = rb.calls[-1][1]
    np.testing.assert_allclose(end_target, NEW_TARGET)
    assert not np.allclose(end_target, OLD_TARGET)


def test_reengagement_with_a_failed_first_release_does_not_reuse_old_target():
    rb = FakeRB5(task_stop_error=RuntimeError("Stop not acknowledged"))
    st = make_stream(target=OLD_TARGET)
    with pytest.raises(RuntimeError):
        st.release(stop_active_for(rb))
    # Side still set after a failed release, so the script must not re-engage
    # blindly; here we check that the target was already invalidated.
    assert st.target is None


# 5. No motion after the stream is invalidated -----------------------------------

MOTION_CALLS = {"send_servo", "move_speed_j", "end_streaming"}


def test_no_motion_after_release_when_exit_is_clean():
    rb = FakeRB5()
    st = make_stream()
    st.release(stop_active_for(rb))
    shutdown(st, rb, error=None)
    assert not MOTION_CALLS & set(rb.names())


def test_no_motion_after_interrupted_release():
    rb = FakeRB5()
    st = make_stream()

    def interrupted(side):
        rb.task_stop()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        st.release(interrupted)
    shutdown(st, rb, error=None)
    assert not (MOTION_CALLS - {"end_streaming"}) & set(rb.names())
    assert "end_streaming" not in rb.names()


# 6. Ordering: the target is invalid before any stop request is sent --------------

def test_target_is_cleared_before_the_stop_request_is_made():
    rb = FakeRB5()
    st = make_stream()
    seen = {}

    def observe(side):
        seen["target_at_stop"] = st.target
        rb.task_stop()

    st.release(observe)
    assert seen["target_at_stop"] is None


# 7. Stop failures are not swallowed by the state object -------------------------

def test_shutdown_does_not_swallow_stop_exceptions():
    class Broken(FakeRB5):
        def emergency_stop(self):
            raise RuntimeError("controller unreachable")

    rb = Broken()
    st = make_stream()
    st.target = None
    with pytest.raises(RuntimeError, match="unreachable"):
        shutdown(st, rb, error=RuntimeError("fault"))

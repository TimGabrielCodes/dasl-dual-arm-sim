"""Mocked-hardware harness for the production physical loop.

Runs examples/dual_cb06_cartesian_async.main() unchanged, with every hardware
touch point replaced through its dependency-injection seam:

  make_channel / startup_channel   telemetry (port 5001) -> FakeChannel
  make_backend                     command backend (port 5000) -> FakeBackend
  make_leader                      RB-Y1 leader -> FakeLeader (scripted frames)
  confirm                          operator prompt -> scripted answer
  event                            decision log -> recorded in Outcome.events

The planner, command gate, interlock, envelope, watchdog, latch, stop dispatch
and shutdown code are all the real production code. Only the I/O is faked.
Nothing in this module opens a socket or sends a command.

Time is controlled through the leader: the main loop calls leader.latest()
once per cycle, so scripted leader frames give a deterministic clock for
clutch, fault and exception scenarios. Follower faults are switched by the
scenario's `on_leader_call` hook, which runs inside the leader call.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from dasl_rb5_sim.control.dry_run import select_active_arms
import rbpodo as rb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "src"))

# Commissioning profile used by the live shadow command (tests only; setdefault keeps any operator value).
for _k, _v in {
    "DASL_SPEED_MM_S": "15", "DASL_ACCEL_MM_S2": "100", "DASL_JOINT_SPEED_DEG_S": "10",
    "DASL_TRAVEL_MM": "25", "DASL_JOINT_TRAVEL_DEG": "20", "DASL_LEAD_MM": "2",
}.items():
    os.environ.setdefault(_k, _v)

import dual_cb06_cartesian_async as phys  # noqa: E402
from dasl_rb5_sim._teleop.kinematics import RB5Model, zyx_from_rot  # noqa: E402
from dasl_rb5_sim.hardware.tcp_config import verified_offset  # noqa: E402

IPS = phys.IPS
HOME_DEG = np.array((0.0, 0.0, 105.0, 0.0, 90.0, 0.0))
LEADER_DOF = 7


def _pose_for(side, q_deg):
    p, R = RB5Model(verified_offset(side)).tcp(np.asarray(q_deg, float))
    return np.concatenate([p, zyx_from_rot(R)])


_MODELS = {}


def _ik_for(side, q_seed_deg, xyz):
    """Joints (deg) whose TCP reaches xyz, from q_seed. Position only; the follower moves to commands."""
    if side not in _MODELS:
        _MODELS[side] = RB5Model(verified_offset(side))
    model = _MODELS[side]
    q = np.asarray(q_seed_deg, float).copy()
    # One Newton step: each command moves the TCP by about one cycle's step, so the linearisation is exact
    # to well under a micrometre. Four iterations cost about 2 ms per send, which is too much for the cycle.
    err = np.asarray(xyz, float) - model.tcp(q)[0]
    return q + model.predict(q, err, dyaw_deg=0.0)


@dataclass
class Context:
    """Everything a scenario can observe or change during one run."""

    follower_mode: dict = field(default_factory=lambda: {"left": "ok", "right": "ok"})
    robot_state: dict = field(default_factory=lambda: {"left": 1, "right": 1})
    device_error: dict = field(default_factory=lambda: {"left": 0, "right": 0})  # op_stat_sos_flag
    stop_ack: dict = field(default_factory=lambda: {"left": True, "right": True})
    events: list = field(default_factory=list)
    commands: list = field(default_factory=list)  # (side, xyz, rpy) reached send_servo
    stops: list = field(default_factory=list)  # task_stop requests, per side
    begin_streams: list = field(default_factory=list)
    error_checks: int = 0
    end_streams: list = field(default_factory=list)
    emergency_stops: list = field(default_factory=list)
    created_backends: list = field(default_factory=list)  # ips of constructed backends
    channel_opens: list = field(default_factory=list)  # (side, ip) per telemetry channel
    leader_calls: int = 0
    leader_closed: bool = False
    confirm_answer: str = "ARM"
    on_leader_call: object = None  # callable(ctx, index) run inside each leader.latest()
    # Follower joints: they move to each absolute command (zero lag), so the encoder-progress guard sees
    # real motion. A stationary mock would trip that guard after 2 s of wall-clock commanded motion.
    joints: dict = field(default_factory=lambda: {"left": HOME_DEG.copy(), "right": HOME_DEG.copy()})
    follower_moves: bool = True  # False: a stationary follower, for fault scenarios


class FakeChannel:
    """Port-5001 telemetry for one follower. Read-only; the pose follows the commands it receives."""

    def __init__(self, side, ctx):
        self.side = side
        self.ctx = ctx
        self.closed = False

    def request_data(self, timeout=0.05):
        mode = self.ctx.follower_mode[self.side]
        if mode == "none_until_failure":
            # Outage that ends once the loop has logged one telemetry failure.
            failed = any(k == "telemetry_failure" for k, _ in self.ctx.events)
            mode = "ok" if failed else "none"
        if mode == "raise":
            raise ConnectionError(f"{self.side}: telemetry link lost")
        if mode == "none":
            return None
        q = self.ctx.joints[self.side].copy()
        ref = q + (2.0 if mode == "lag" else 0.0)
        tcp = _pose_for(self.side, q)
        sdata = SimpleNamespace(
            real_vs_simulation_mode=0,
            init_state_info=6,
            is_freedrive_mode=0,
            collision_detect_onoff=1,
            op_stat_collision_occur=0,
            op_stat_self_collision=0,
            op_stat_sos_flag=self.ctx.device_error[self.side],
            op_stat_ems_flag=0,
            op_stat_soft_estop_occur=0,
            default_speed=0.05,
            robot_state=self.ctx.robot_state[self.side],
            jnt_ang=q.tolist(),
            jnt_ref=ref.tolist(),
            tcp_pos=tcp.tolist(),
        )
        return SimpleNamespace(sdata=sdata)

    def close(self):
        self.closed = True


class FakeResult:
    def __init__(self, ok):
        self._ok = ok

    def type(self):
        return rb.ReturnType.Success if self._ok else rb.ReturnType.Error


class FakeBackend:
    """Stands in for Taeuk's RB5 wrapper. Every method records its call."""

    def __init__(self, side, ctx):
        self.side = side
        self.ctx = ctx
        self.robot = self
        self.rc = object()

    def enable_waiting_ack(self, rc):
        pass

    def task_stop(self, rc, timeout, return_on_error):
        self.ctx.stops.append(self.side)
        return FakeResult(self.ctx.stop_ack[self.side])

    def send_servo(self, xyz, rpy):
        self.ctx.commands.append((self.side, np.asarray(xyz).copy(), np.asarray(rpy).copy()))
        if self.ctx.follower_moves:
            self.ctx.joints[self.side] = _ik_for(self.side, self.ctx.joints[self.side], xyz)

    def check_errors(self):
        self.ctx.error_checks += 1

    def begin_streaming(self):
        self.ctx.begin_streams.append(self.side)

    def end_streaming(self, target, rpy, hold_s, period_s):
        self.ctx.end_streams.append(self.side)

    def emergency_stop(self):
        self.ctx.emergency_stops.append(self.side)

    def error_text(self):
        return ""

    def reports_simulation(self):
        return False

    def is_moving(self):
        return False

    def tcp_offset(self):
        return verified_offset(self.side), 0.0

    def fk_tcp(self, q):
        return _pose_for(self.side, q)


class FakeLeader:
    def __init__(self, ctx, frame_for):
        self.ctx = ctx
        self.frame_for = frame_for
        self.index = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.ctx.leader_closed = True
        return False

    def wait_first_frame(self, timeout_s):
        return True

    def latest(self):
        i = self.index
        self.index += 1
        self.ctx.leader_calls += 1
        if self.ctx.on_leader_call is not None:
            self.ctx.on_leader_call(self.ctx, i)
        return self.frame_for(i)


class FakeHardware:
    """The injection seam passed to phys.main(hardware=...)."""

    def __init__(self, ctx, frame_for):
        self.ctx = ctx
        self.frame_for = frame_for
        # Offline only. Left unset here, so the app uses its default timing policy.

    def make_channel(self, side, ip):
        self.ctx.channel_opens.append((side, ip))
        return FakeChannel(side, self.ctx)

    def startup_channel(self, side):
        self.ctx.channel_opens.append((side, IPS[side]))
        return FakeChannel(side, self.ctx)

    def make_backend(self, ip, servo_settings):
        side = next(s for s, v in IPS.items() if v == ip)
        self.ctx.created_backends.append(ip)
        return FakeBackend(side, self.ctx)

    def make_leader(self):
        return FakeLeader(self.ctx, self.frame_for)

    def confirm(self, prompt):
        return self.ctx.confirm_answer

    def event(self, kind, **fields):
        self.ctx.events.append((kind, fields))


def make_frame(index, raw_left=0, raw_right=0, left=None, right=None):
    """One leader frame. Angles in radians, 7 joints per arm, IPS order (left, right)."""
    base = np.zeros(LEADER_DOF)
    q = np.vstack([
        base if left is None else base + np.asarray(left, float),
        base if right is None else base + np.asarray(right, float),
    ])
    return SimpleNamespace(seq=index + 1, q=q, raw_left=int(raw_left), raw_right=int(raw_right))


class Script:
    """Leader script built from segments. Holds the last segment after the end.

    add(count, raw_left, raw_right, motion=None, action=None)
      motion(k) -> (left_offset, right_offset) in radians, k = index in the segment
      action: None, an exception instance to raise, or 'interrupt' for Ctrl+C
    """

    def __init__(self):
        self.segments = []

    def add(self, count, raw_left=0, raw_right=0, motion=None, action=None):
        self.segments.append((count, raw_left, raw_right, motion, action))
        return self

    def frame_for(self, i):
        start = 0
        for count, raw_l, raw_r, motion, action in self.segments:
            if i < start + count:
                k = i - start
                if action is not None:
                    if action == "interrupt":
                        raise KeyboardInterrupt
                    raise action
                left, right = (None, None) if motion is None else motion(k)
                return make_frame(i, raw_l, raw_r, left, right)
            start += count
        count, raw_l, raw_r, motion, action = self.segments[-1]
        if action is not None:
            raise (KeyboardInterrupt() if action == "interrupt" else action)
        left, right = (None, None) if motion is None else motion(count - 1)
        return make_frame(i, raw_l, raw_r, left, right)


def ramp_for(arm, step_rad, joint=0):
    """Leader moves one joint of `arm` ("left" or "right") by a small step per cycle."""

    def motion(k):
        offset = np.zeros(LEADER_DOF)
        offset[joint] = step_rad * k
        return (offset, None) if arm == "left" else (None, offset)

    return motion


def ramp(step_rad, joint=0):
    """Right-arm leader moves one joint by a small step per cycle."""

    def motion(k):
        offset = np.zeros(LEADER_DOF)
        offset[joint] = step_rad * k
        return None, offset

    return motion


@dataclass
class Outcome:
    error: BaseException | None
    ctx: Context

    def kinds(self):
        return [k for k, _ in self.ctx.events]

    def of(self, kind):
        return [f for k, f in self.ctx.events if k == kind]


class _Setter:
    """Stand-in for pytest's monkeypatch when a test does not pass one."""

    def __init__(self):
        self._saved = []

    def setattr(self, target, name, value):
        self._saved.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self):
        for target, name, value in reversed(self._saved):
            setattr(target, name, value)


def run_physical(script: Script, *, ctx: Context | None = None, transmit=False, monkeypatch=None,
                 arm=None, timing_policy=None):
    """Run the production physical main() against the mocks. Returns an Outcome.

    The transmission flag is applied for this run only (restored afterwards).
    """
    ctx = ctx or Context()
    setter = _Setter() if monkeypatch is None else None
    patcher = monkeypatch if monkeypatch is not None else setter
    patcher.setattr(phys, "TRANSMIT_ENABLED", transmit)
    if arm is not None:  # only an explicit arm changes the selection; other tests set their own
        patcher.setattr(phys, "ARM_MODE", arm)
        patcher.setattr(phys, "ACTIVE_ARMS", select_active_arms(arm))
    hw = FakeHardware(ctx, script.frame_for)
    if timing_policy is not None:
        hw.timing_policy = timing_policy
    error = None
    try:
        phys.main(hardware=hw)
    except BaseException as exc:  # the production loop re-raises unexpected errors
        error = exc
    finally:
        if setter is not None:
            setter.undo()
    return Outcome(error=error, ctx=ctx)

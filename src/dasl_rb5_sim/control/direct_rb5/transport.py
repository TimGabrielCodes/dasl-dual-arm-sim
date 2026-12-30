'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
import json
import queue
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import MAX_AGE, PERIOD, SIDES, selected_sides, vector
from dasl_rb5_sim.control.direct_rb5.profiles import ReferenceProfile


class RecordingBackend:
    """Memory only; deliberately has no socket, controller or RB5 object."""
    def __init__(self):
        self.counts = dict(begin=0, send=0, end=0, stop=0)
        self.last = None
        self.fail = set()  # regression fault injection only

    def _event(self, kind):
        self.counts[kind] += 1
        if kind in self.fail:
            raise RuntimeError(f"injected {kind} failure")

    def begin_streaming(self):
        self._event("begin")

    def send_servo(self, xyz, rpy):
        self._event("send")
        self.last = (vector(xyz, 3), vector(rpy, 3))

    def check_errors(self):
        if "check" in self.fail:
            raise RuntimeError("injected check failure")

    def end_streaming(self):
        # Record release: never resend a target after the operator releases.
        self._event("end")

    def emergency_stop(self):
        self._event("stop")


class CoordinatedStop:
    """Stream lifecycle shared by every cycle; accepts memory sinks only."""
    physical = False
    def __init__(self, backends=None, *, arm="both"):
        self.selected = selected_sides(arm)
        self.backends = backends or {s: RecordingBackend() for s in SIDES}
        if set(self.backends) != set(SIDES) or any(
            type(b) is not RecordingBackend for b in self.backends.values()
        ):
            raise ValueError("only two in-memory recording backends are supported")
        self.active = set()
        self.fault = None

    def begin(self, side):
        if side not in self.selected:
            raise RuntimeError(f"{side}: arm not selected")
        if self.fault:
            raise RuntimeError(f"latched fault: {self.fault}")
        if side not in self.active:
            self.backends[side].begin_streaming()
            self.active.add(side)

    def send(self, side, xyz, rpy):
        if side not in self.selected:
            raise RuntimeError(f"{side}: arm not selected")
        if self.fault or side not in self.active:
            raise RuntimeError("stream not active")
        self.backends[side].send_servo(xyz, rpy)
        self.backends[side].check_errors()

    def release(self, side):
        if side in self.active:
            self.backends[side].end_streaming()
            self.active.remove(side)

    def trip(self, reason):
        if self.fault is not None:
            return
        self.fault = str(reason)
        failures = []
        for side in SIDES:
            try:
                self.backends[side].emergency_stop()
            except BaseException as exc:
                failures.append(f"{side}: {exc}")
        self.active.clear()
        if failures:
            raise RuntimeError("RECORDED STOP FAILURE: " + "; ".join(failures))


class CommissionedEnvelope:
    """Lab-owned, prevalidated joint boxes and profile ceilings.

    The Cartesian product of the two boxes must be approved for the full
    cell, including tools, obstacles, asynchronous arm motion and stopping.
    This is an additional software check, not a safety-rated interlock.
    No built-in/default physical envelope is supplied.
    """
    def __init__(self, data, arm, profile, workspace="commissioning"):
        from dasl_rb5_sim.hardware.tcp_config import ARM_IPS
        if not isinstance(data, dict) or data.get("schema") != 1:
            raise ValueError("invalid commissioned envelope schema")
        self.approval_id = data.get("approval_id")
        if not isinstance(self.approval_id, str) or not self.approval_id.strip():
            raise ValueError("lab approval ID required")
        self.arm = arm
        caps = data.get("modes", {}).get(arm)
        if not isinstance(caps, dict):
            raise ValueError(f"lab envelope does not authorize mode {arm}")
        if workspace not in ("commissioning", "rectangular"):
            raise ValueError("unknown workspace")
        if caps.get("workspace", "commissioning") != workspace:
            raise ValueError(f"{arm}: lab envelope does not authorize the {workspace} workspace")
        self.workspace = workspace
        self.profile = profile
        self.bounds = {}
        if set(data.get("arms", {})) != set(SIDES):
            raise ValueError("both commissioned joint boxes required")
        for side in SIDES:
            spec = data["arms"][side]
            if spec.get("ip") != ARM_IPS[side]:
                raise ValueError(f"{side}: commissioned controller IP mismatch")
            lo, hi = vector(spec["q_min_deg"], 6), vector(spec["q_max_deg"], 6)
            if np.any(lo >= hi) or np.any(lo < -360.) or np.any(hi > 360.):
                raise ValueError(f"{side}: invalid commissioned joint bounds")
            self.bounds[side] = (lo, hi)
        if isinstance(profile, ReferenceProfile):
            tangent = profile.tangential_speed_mm_s
            joints = np.asarray(profile.joint_caps_deg_s)
        else:
            tangent = profile.speed_mm_s
            joints = np.repeat(profile.joint_speed_deg_s, 6)
        requested = dict(radial_mm_s=profile.speed_mm_s, tangential_mm_s=tangent,
                         accel_mm_s2=profile.accel_mm_s2, lead_mm=profile.lead_mm,
                         joint_travel_deg=profile.joint_travel_deg)
        if workspace == "commissioning":
            requested["travel_mm"] = profile.travel_mm
        for key, value in requested.items():
            cap = float(caps[key])
            if not np.isfinite(cap) or cap <= 0 or value > cap+1e-9:
                raise ValueError(f"{arm}: {key} outside lab-approved ceiling")
        joint_caps = vector(caps["joint_speed_deg_s"], 6)
        if np.any(joint_caps <= 0) or np.any(joints > joint_caps+1e-9):
            raise ValueError(f"{arm}: joint speeds outside lab-approved ceilings")
        self.speed_bar = float(caps["speed_bar_max"])
        if not np.isfinite(self.speed_bar) or not 0 < self.speed_bar <= 0.1:
            raise ValueError("invalid approved controller speed bar")

    @classmethod
    def load(cls, path, arm, profile, workspace="commissioning"):
        envelope = cls(json.loads(Path(path).read_text()), arm, profile, workspace)
        if envelope.approval_id == "MOCK TEST ONLY":
            raise ValueError("test envelope cannot authorize hardware")
        return envelope

    def check_q(self, side, q):
        lo, hi = self.bounds[side]
        q = vector(q, 6)
        if np.any(q < lo) or np.any(q > hi):
            raise RuntimeError(f"{side}: outside commissioned joint box")

    def check_observations(self, observations):
        for side in SIDES:
            obs = observations[side]
            self.check_q(side, obs.q)
            self.check_q(side, obs.q_ref)
            if not np.isfinite(obs.speed_bar) or not 0 < obs.speed_bar <= self.speed_bar+1e-9:
                raise RuntimeError(f"{side}: speed bar exceeds approved ceiling")


class PhysicalBackend:
    """Uses Taeuk's unmodified RB5 wrapper and its configured servo arguments.

    A successful SDK send is a submission, not an execution acknowledgement.
    Stop acknowledgement and fresh idle verification are separate.
    """
    def __init__(self, rb5, side):
        self.rb5, self.side = rb5, side
        self.counts = dict(begin=0, send=0, end=0, stop=0)
        self._ack_disabled_possible = False
        from dasl_rb5_sim.hardware.tcp_config import check_reconfirmed_offset
        offset, rotation = rb5.tcp_offset()
        check_reconfirmed_offset(side, offset, rotation)

    def _success(self, result, operation):
        if result is None or result.type() != self.rb5.rb.ReturnType.Success:
            raise RuntimeError(f"{self.side}: {operation} failed or unacknowledged")

    def begin_streaming(self):
        self.rb5.check_errors()
        # Include an uncertain failure while entering no-ACK streaming.
        self._ack_disabled_possible = True
        self.rb5.begin_streaming()
        self.counts["begin"] += 1

    def send_servo(self, xyz, rpy):
        b = self.rb5
        result = b.robot.move_servo_l(b.rc, np.r_[vector(xyz, 3), vector(rpy, 3)],
                                      *b.servo_args, timeout=PERIOD,
                                      return_on_error=True)
        self._success(result, "servo submission")
        self.counts["send"] += 1

    def check_errors(self):
        self.rb5.check_errors()

    def request_stop(self):
        b = self.rb5
        if self._ack_disabled_possible:
            # Same SDK stop command, submitted before ACK restoration.
            # eval checks the SDK socket-send result. No-ACK success is
            # NOT confirmation that the arm has stopped.
            result = b.robot.eval(b.rc, "task stop",
                                  timeout=0.5, return_on_error=True)
            self._success(result, "initial task_stop submission")

            # RBPodo 0.16.14 can block here. The lifecycle's existing stop
            # deadline remains fail-closed; do not mark the stop confirmed.
            if not b.robot.enable_waiting_ack(b.rc):
                raise RuntimeError(f"{self.side}: ACK restoration failed")
            self._ack_disabled_possible = False
        result = b.robot.task_stop(b.rc, timeout=0.5, return_on_error=True)
        self._success(result, "task_stop")
        self.counts["stop"] += 1


class PhysicalLifecycle:
    """Nonblocking per-arm release; faults dispatch stops to all selected arms.

    Only one thread ever uses an arm's backend at a time: stop starts after
    the main cycle has finished its last submission, and blocks new sends
    until acknowledged and fresh idle samples are observed.
    """
    physical = True
    def __init__(self, arm, backends, envelope=None, clock=time.monotonic,
                 clearance=None, joint_limits=None):
        self.selected = selected_sides(arm)

        if set(backends) != set(self.selected):
            raise ValueError("physical backends do not match selection")

        if envelope is not None and envelope.arm != arm:
            raise ValueError("physical envelope does not match selection")

        if envelope is None and clearance is None:
            raise ValueError("physical mode requires MuJoCo clearance")

        self.backends = backends
        self.envelope = envelope
        self.clearance = clearance
        self.joint_limits = (
            np.asarray(joint_limits, dtype=float)
            if joint_limits is not None else None
        )
        self.clock = clock
        self.active = set()
        self.stopping = {}
        self.stop_errors = {}
        self.fault = None
        self._channel_locks = {s: threading.Lock() for s in self.selected}
        self._pair_queues = {}

    def begin(self, side):
        if self.fault or side not in self.selected or side in self.stopping:
            raise RuntimeError(f"{side}: stream not permitted")
        if side not in self.active:
            self.active.add(side)  # Include uncertain begin failures in fault-stop.
            self.backends[side].begin_streaming()

    def send(self, side, xyz, rpy, *, before=None):
        with self._channel_locks[side]:
            if self.fault or side not in self.active or side in self.stopping:
                raise RuntimeError(f"{side}: stream not permitted")
            result = before() if before is not None else None
            self.backends[side].send_servo(xyz, rpy)
            self.backends[side].check_errors()
            return result

    def run_pair(self, submit, timeout):
        """Two persistent daemon workers, one command channel per arm."""
        from concurrent.futures import Future, wait, FIRST_EXCEPTION
        if self.fault or self.active != set(SIDES) or self.stopping:
            raise RuntimeError("paired stream not permitted")
        if not self._pair_queues:
            def worker(q):
                while True:
                    job = q.get()
                    if job is None:
                        return
                    future, fn = job
                    try:
                        future.set_result(fn())
                    except BaseException as exc:
                        future.set_exception(exc)
            for side in SIDES:
                q = self._pair_queues[side] = queue.Queue()
                threading.Thread(target=worker, args=(q,),
                                 name=f"{side}-paired-servo", daemon=True).start()
        ready, cancel = threading.Event(), threading.Event()
        futures = {s: Future() for s in SIDES}
        def job(side):
            ready.wait()
            if cancel.is_set():
                raise RuntimeError("paired submission cancelled")
            try:
                return submit(side, cancel)
            except BaseException:
                cancel.set()
                raise
        results, errors = {}, []
        try:
            for side in SIDES:
                self._pair_queues[side].put_nowait(
                    (futures[side], lambda side=side: job(side)))
            ready.set()
            _, incomplete = wait(futures.values(), timeout=timeout,
                                 return_when=FIRST_EXCEPTION)
        finally:
            # An undispatched job must not start after the caller leaves.
            cancel.set()
            ready.set()
        for side, future in futures.items():
            if future in incomplete:
                errors.append(f"{side}: paired submission incomplete at wait deadline")
            if future.done():
                try:
                    results[side] = future.result()
                except BaseException as exc:
                    errors.append(f"{side}: {exc}")
        return results, errors

    def _request_stop(self, side):
        if side in self.stopping:
            return
        from concurrent.futures import Future
        future = Future()
        self.active.discard(side)
        status = SimpleNamespace(future=future, deadline=self.clock()+3.0,
                                 last_idle_at=None, idle_count=0)
        self.stopping[side] = status
        def worker():
            try:
                # Never race a stop against an in-flight SDK call on the
                # same Cobot/ResponseCollector. A hung call remains unconfirmed.
                with self._channel_locks[side]:
                    self.backends[side].request_stop()
                future.set_result(self.clock())
            except BaseException as exc:
                future.set_exception(exc)
        threading.Thread(target=worker, name=f"{side}-task-stop", daemon=True).start()

    def release(self, side):
        if side in self.active:
            self._request_stop(side)

    def trip(self, reason):
        if self.fault is None:
            self.fault = str(reason)
            for side in self.selected:
                self._request_stop(side)
            for q in self._pair_queues.values():
                q.put_nowait(None)

    def _poll_stops(self, observations):
        now = self.clock()
        for side, st in list(self.stopping.items()):
            if now > st.deadline:
                obs = observations.get(side)
                ack = "pending"

                if st.future.done():
                    try:
                        st.future.result()
                        ack = "acknowledged"
                    except BaseException as exc:
                        ack = f"failed: {exc}"

                detail = "no observation"

                if obs is not None:
                    detail = (
                        f"state={obs.robot_state}, "
                        f"age={(now-obs.received)*1000:.1f} ms, "
                        f"tracking="
                        f"{obs.health.tracking_error_deg:.6f} deg, "
                        f"health={obs.health.ok}, "
                        f"reasons={obs.health.reasons}, "
                        f"collision_history="
                        f"{getattr(obs, 'collision_history', None)}"
                    )

                self.stop_errors[side] = (
                    f"stop/idle verification timeout; "
                    f"ack={ack}; "
                    f"idle_samples={st.idle_count}; "
                    f"{detail}"
                )
                continue
            if not st.future.done():
                continue
            try:
                acknowledged = st.future.result()
            except BaseException as exc:
                self.stop_errors[side] = str(exc)
                continue
            obs = observations.get(side)
            if obs is None or obs.received <= acknowledged:
                continue
            # Duplicate packets cannot count as two independent fresh samples.
            if (0 <= now-obs.received <= MAX_AGE and obs.robot_state == 1
                    and obs.health.ok and obs.health.tracking_error_deg <= .1):
                if st.last_idle_at != obs.received:
                    st.last_idle_at = obs.received
                    st.idle_count += 1
                if st.idle_count >= 2:
                    del self.stopping[side]
            else:
                st.idle_count = 0
                st.last_idle_at = None

    def observe(self, observations):
        self._poll_stops(observations)
        if self.stop_errors:
            raise RuntimeError(f"STOP NOT CONFIRMED: {self.stop_errors}")
        if self.envelope is not None:
            # Preserve legacy regression behavior.
            self.envelope.check_observations(observations)
        else:
            # Use the installed MuJoCo joint limits directly.
            # Convert CB06 angles to simulation coordinates.
            for side in SIDES:
                obs = observations[side]

                if (
                    not np.isfinite(obs.speed_bar)
                    or not 0 < obs.speed_bar <= 0.100001
                ):
                    raise RuntimeError(
                        f"{side}: controller speed bar exceeds 0.1"
                    )

                joint_ids = self.clearance.bridge.joint_ids[side]
                bounds = self.clearance.scene.model.jnt_range[joint_ids]

                for label, raw in (
                    ("measured", obs.q),
                    ("reference", obs.q_ref),
                ):
                    if raw is None:
                        raise RuntimeError(
                            f"{side}: missing {label} joint telemetry"
                        )

                    raw_q = vector(raw, 6)

                    # Preserve the controller's unwrapped joint values.
                    # Use Taeuk's configured limits, not a new envelope.
                    if self.joint_limits is None:
                        raise RuntimeError(
                            "Physical joint limits not configured"
                        )
                    if np.any(np.abs(raw_q) > self.joint_limits):
                        raise RuntimeError(
                            f"{side}: {label} joints outside Taeuk limits"
                        )

                    q = self.clearance.convert(raw_q)

                    if (
                        np.any(q < bounds[:, 0])
                        or np.any(q > bounds[:, 1])
                    ):
                        raise RuntimeError(
                            f"{side}: {label} joints outside MuJoCo limits"
                        )

        for side in SIDES:
            obs = observations[side]
            allowed = (1,3) if side in self.active or side in self.stopping else (1,)
            if obs.robot_state not in allowed:
                raise RuntimeError(f"{side}: unexpected robot state {obs.robot_state}")

    def shutdown(self, latest):
        self.trip("operator shutdown")
        deadline = self.clock()+3.1
        while self.stopping and self.clock() <= deadline:
            try:
                observations = latest()
            except Exception:
                observations = {}
            self._poll_stops(observations)
            if self.stop_errors:
                # Continue polling peer stop, even if one side failed.
                if set(self.stopping) <= set(self.stop_errors):
                    break
            time.sleep(.01)
        if self.stopping or self.stop_errors:
            raise RuntimeError(f"STOP NOT CONFIRMED; pending={list(self.stopping)}, "
                               f"errors={self.stop_errors}; use cell's physical stop system")

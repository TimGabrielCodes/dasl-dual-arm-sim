'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from dataclasses import dataclass, replace
import threading
import time
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import MAX_AGE, SIDES, TRACKING_ACTIVE_DEG, TRACKING_IDLE_DEG, vector


@dataclass(frozen=True)
class Observation:
    q: np.ndarray
    tcp: np.ndarray
    received: float
    health: object
    q_ref: np.ndarray | None = None
    robot_state: int = 1
    speed_bar: float = .1
    tcp_ref: np.ndarray | None = None
    collision_history: int = 0


def reviewed_history_view(obs, reviewed):
    """Treat only the specifically reviewed historical code as advisory."""
    if reviewed not in (1, 2, 3) or obs.collision_history != reviewed:
        return obs
    reason = f"previous out-collision state {reviewed}"
    if obs.health.reasons.count(reason) != 1:
        return obs
    remaining = tuple(r for r in obs.health.reasons if r != reason)
    return replace(obs, health=replace(obs.health, state_ok=not remaining,
                                       reasons=remaining))


def confirm_physical_startup(pair, review, *, ask=None):
    """Single operator confirmation before command channels open."""
    prompt = (
        "Confirm selected arms, startup poses, clear workspace "
        "and physical stop readiness"
    )

    if any(o.collision_history for o in review.values()):
        prompt += (
            "; confirm any displayed historical collision was investigated, "
            "resolved and controller alarm acknowledged"
        )

    prompt += ". Type ARM: "

    if (input if ask is None else ask)(prompt) != "ARM":
        return False

    pair.complete_collision_review(review, confirmed=True)

    return True


def reference_state(obs, *, required=False):
    # Taeuk's StateReader.latest(): plan from jnt_ref and tcp_ref.
    # Legacy synthetic recording fixtures have no reference packet.
    if obs.q_ref is None and obs.tcp_ref is None and not required:
        return vector(obs.q, 6), vector(obs.tcp, 6)
    if obs.q_ref is None or obs.tcp_ref is None:
        raise RuntimeError("missing controller reference telemetry")
    return vector(obs.q_ref, 6), vector(obs.tcp_ref, 6)


def check_observation(side, obs, now, *, active=False):
    if not 0 <= now - obs.received <= MAX_AGE:
        raise RuntimeError(f"{side}: stale controller telemetry")
    if not obs.health.ok:
        raise RuntimeError(f"{side}: controller fault {obs.health.reasons}; "
                           f"tracking={obs.health.tracking_error_deg:.3f} deg")
    limit = TRACKING_ACTIVE_DEG if active else TRACKING_IDLE_DEG
    if obs.health.tracking_error_deg > limit:
        error = obs.health.tracking_error_deg
        raise RuntimeError(f"{side}: tracking {error:.3f} deg > {limit:g} deg "
                           f"({'active' if active else 'idle'})")
    vector(obs.q, 6)
    vector(obs.tcp, 6)


class ReadOnlyPair:
    """One bounded data reader per arm so controller I/O does not serialize planning."""
    def __init__(self, factory, ips, *, physical=False):
        self.physical = physical
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.samples, self.errors = {}, {}
        self.reviewed_history = None
        self.history_acknowledged = False
        self.session_faults = {}
        self.threads = [
            threading.Thread(target=self._read, args=(s, factory, ips[s]), daemon=True)
            for s in SIDES
        ]

    def _read(self, side, factory, ip):
        from dasl_rb5_sim.hardware.cb06_health import assess_cb06, strict_int
        channel = None
        try:
            channel = factory(ip, 5001)
            while not self.stop.is_set():
                started = time.monotonic()
                packet = channel.request_data(MAX_AGE)
                received = time.monotonic()
                if packet is None or received - started > MAX_AGE:
                    raise RuntimeError("telemetry timeout")
                d = packet.sdata
                obs = Observation(vector(d.jnt_ang, 6), vector(d.tcp_pos, 6),
                                  received, assess_cb06(d, active=self.physical),
                                  vector(d.jnt_ref, 6), int(d.robot_state), float(d.default_speed),
                                  tcp_ref=vector(d.tcp_ref, 6),
                                  collision_history=(strict_int(
                                      d.op_stat_self_collision, "op_stat_self_collision") >> 2) & 3)
                if getattr(self, "positioning", False):
                    if d.init_error or d.task_state != 1:
                        raise RuntimeError(
                            f"init={d.init_error}, task={d.task_state}"
                        )

                    check_observation(
                        side,
                        obs,
                        received,
                        active=obs.robot_state == 3,
                    )

                self._store(side, obs)
                self.stop.wait(0.005)
        except Exception as exc:
            with self.lock:
                self.errors[side] = str(exc)
        finally:
            if channel is not None:
                channel.close()

    def _store(self, side, obs):
        with self.lock:
            if self.reviewed_history is not None:
                expected = self.reviewed_history[side]
                if obs.collision_history != expected:
                    self.session_faults.setdefault(
                        side, f"collision history changed {expected} -> {obs.collision_history}")
                checked = reviewed_history_view(obs, expected)
                if not checked.health.ok:
                    self.session_faults.setdefault(
                        side, f"controller fault {checked.health.reasons}")
            self.samples[side] = obs

    def _check_review_snapshot(self, samples, expected, baseline=None):
        now = time.monotonic()
        for side in SIDES:
            obs = samples[side]
            if obs.collision_history != expected[side]:
                raise RuntimeError(f"{side}: collision history changed")
            check_observation(side, reviewed_history_view(obs, expected[side]), now)
            if obs.robot_state != 1:
                raise RuntimeError(f"{side}: controller not idle")
            if baseline is not None and max(
                np.max(np.abs(obs.q-baseline[side].q)),
                np.max(np.abs(obs.q_ref-baseline[side].q_ref)),
            ) > .05:
                raise RuntimeError(f"{side}: pose changed during collision review")

    def begin_collision_review(self, *, recording_only=False):
        """Capture the exact codes and pose while monitoring all new faults."""
        with self.lock:
            if (self.physical == recording_only
                    or self.reviewed_history is not None or self.errors):
                raise RuntimeError("collision review unavailable")
            samples = dict(self.samples)
            expected = {s: samples[s].collision_history for s in SIDES}
            self._check_review_snapshot(samples, expected)
            self.reviewed_history = expected
            return samples

    def complete_collision_review(self, baseline, *, confirmed):
        with self.lock:
            if (not confirmed or self.reviewed_history is None
                    or self.history_acknowledged or self.session_faults or self.errors):
                raise RuntimeError("collision review not confirmed or feedback changed")
            self._check_review_snapshot(self.samples, self.reviewed_history, baseline)
            self.history_acknowledged = True

    def recording_history_snapshot(self):
        """Expose retained history as advisory in a non-command session only."""
        if self.physical:
            raise RuntimeError("recording history snapshot requires recording-only mode")
        baseline = self.begin_collision_review(recording_only=True)
        self.complete_collision_review(baseline, confirmed=True)
        return self.latest()

    def start(self):
        for t in self.threads:
            t.start()

    def latest(self, wait=False, *, for_shutdown=False):
        deadline = time.monotonic() + (2.0 if wait else 0.0)
        while True:
            with self.lock:
                if self.errors:
                    raise RuntimeError(f"CB06 read failure: {self.errors}")
                if self.session_faults and not for_shutdown:
                    raise RuntimeError(f"CB06 session fault: {self.session_faults}")
                if set(self.samples) == set(SIDES):
                    if self.history_acknowledged:
                        return {s: reviewed_history_view(o, self.reviewed_history[s])
                                for s, o in self.samples.items()}
                    return dict(self.samples)
            if time.monotonic() >= deadline:
                raise RuntimeError("no fresh paired feedback")
            time.sleep(0.005)

    def close(self):
        self.stop.set()
        for t in self.threads:
            if t.ident is not None:
                t.join(timeout=1.0)
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError("read-only telemetry thread did not exit")


def guard_unopened_bus(bus):
    """Keep the upstream bus and read-only guard; skip closing a nonexistent serial handle."""
    close = bus.close
    missing = object()
    def close_if_opened():
        port = getattr(bus, "port", None)
        if getattr(port, "ser", missing) is None:
            return
        return close()
    bus.close = close_if_opened
    return bus

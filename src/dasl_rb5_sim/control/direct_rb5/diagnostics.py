'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
import queue
import threading
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import SIDES


def diagnostic_lines(loop, observations, receipt, cycle_ms):
    """One line per arm. Never represent unvalidated clearance as accepted."""
    def array(a):
        return "n/a" if a is None else np.array2string(np.asarray(a),
                 precision=2, separator=",", max_line_width=1000)
    pressed = loop.last_pressed
    clutch = " ".join(
        f"{s}={'n/a' if pressed is None else 'PRESSED' if pressed[s] else 'released'}"
        for s in SIDES)
    active = "+".join(s for s in SIDES if s in loop.lifecycle.active) or "None"
    for side in SIDES:
        obs = observations.get(side)
        st = loop.state[side]
        p = loop.last_proposed.get(side)
        displacement = "n/a" if p is None else f"{np.linalg.norm(p-st.home):.3f} mm"
        tracking = "n/a" if obs is None else f"{obs.health.tracking_error_deg:.3f} deg"
        age = "n/a" if obs is None else f"{(receipt-obs.received)*1000:.1f} ms"
        gate = ("n/a" if p is None and loop.last_gate in ("ACCEPTED (planner only)", "ACCEPTED (geometry checked)", "SUBMITTED (joint limits and geometry checked)")
                else loop.last_gate)
        selection = "selected" if side in loop.selected else "monitor-only"
        if side not in loop.selected and not loop.lifecycle.fault:
            gate = "MONITOR_ONLY"
        physical = loop.lifecycle.physical
        physical_status = ("ENABLED (SDK submissions)" if physical else "DISABLED (recording only)")
        clearance = loop.clearance_status
        if physical:
            clearance += " | CONFIGURED JOINT LIMITS"
        phase = ("STOPPING" if physical and side in loop.lifecycle.stopping else
                 "WAIT_RELEASE" if loop.latches[side].latched else
                 "PREPARED" if side in loop.startup_anchors else
                 "STREAMING" if side in loop.lifecycle.active else "IDLE")
        backend = loop.lifecycle.backends.get(side)
        count = backend.counts["send"] if backend else 0
        gap = loop.last_gap.get(side)
        gap_text = "n/a" if gap is None else f"{gap*1000:.2f} ms"
        send_age = loop.last_send_pair_age.get(side)
        send_age_text = "n/a" if send_age is None else f"{send_age*1000:.1f} ms"
        timing = loop.last_motion_profile

        # Compare controller-reported and proposed in the same base frame.
        yield (f"[DIAG] arm={active} side={side} mode={loop.arm} selection={selection} clutch: {clutch} | "
               f"measured_tcp={array(None if obs is None else obs.tcp[:3])} "
               f"proposed_tcp={array(p)} | displacement_from_start={displacement} | "
               f"tracking={tracking} | gate={gate} | clearance={clearance} | "
               f"transmission={physical_status} | telemetry_age={age} "
               f"cycle={cycle_ms:.2f} ms | send_gap={gap_text} | "
               f"plan_ms={1000*timing['plan_s']:.2f} | "
               f"geom_ms={1000*timing['geom_s']:.2f} | "
               f"geom_calls={timing['geom_calls']} | "
               f"geom_max_dq={timing['geom_max_dq']:.3f} deg | "
               f"refresh_total_ms={1000*timing['refresh_s']:.2f} | "
               f"guarded={timing['guarded']} | "
               f"last_send_pair_age={send_age_text} | "
               f"dispatch={loop.last_dispatch_mode} | "
               f"late_cycles={loop.late_cycles} | records={count} | phase={phase} | "
               f"collision_history={obs.collision_history if obs is not None else 'n/a'}")


class DiagnosticOutput:
    """Bounded, nonblocking queue; terminal IO never runs in the planner."""
    def __init__(self):
        self.queue = queue.Queue(maxsize=64)
        self.dropped = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set() or not self.queue.empty():
            try:
                message = self.queue.get(timeout=.05)
            except queue.Empty:
                continue
            print(message, flush=True)

    def offer(self, message):
        try:
            self.queue.put_nowait(message)
        except queue.Full:
            self.dropped += 1

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1.0)


def stream_events(before, loop, before_sent=()):
    after = loop.lifecycle.active
    physical = loop.lifecycle.physical
    transport = "physical" if physical else "recording only"
    for side in SIDES:
        if physical:
            if side in loop.startup_anchors and side not in before:
                yield f"{side.upper()} STREAM PREPARED (no servo target sent)"
            if side in loop.last_send and side not in before_sent:
                yield f"{side.upper()} CARTESIAN STREAM START ({transport})"
        elif side in after and side not in before:
            yield f"{side.upper()} CARTESIAN STREAM START ({transport})"
        if side in before and side not in after:
            yield f"{side.upper()} HOLD ({transport}; stop requested)"

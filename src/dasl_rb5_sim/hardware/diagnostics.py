"""Operator diagnostics for the physical loop: rate-limited status, prompt events, a shutdown summary.

The servo loop never waits on output. Lines are queued with put_nowait and written by a
background thread; when the queue is full a status line is dropped and counted rather than
blocking the cycle. Periodic status is limited to a fixed rate (5 Hz by default). Events
(state transitions, rejections, faults) are queued at once, never rate-limited.

Nothing here sends a command, reads hardware, or changes a safety decision.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np


def _fmt_vec(v):
    if v is None:
        return "n/a"
    return "[" + " ".join(f"{x:8.2f}" for x in np.asarray(v, dtype=float).reshape(-1)) + "]"


def _fmt_num(v, unit="", digits=3):
    if v is None:
        return "n/a"
    return f"{v:.{digits}f}{unit}"


class Diagnostics:
    def __init__(self, write=None, rate_hz=5.0, clock=time.monotonic, max_queue=256):
        if rate_hz <= 0:
            raise ValueError("rate_hz must be positive")
        self.period_s = 1.0 / float(rate_hz)
        self.clock = clock
        self.next_status_at = 0.0
        self.counts = {"approved": 0, "rejected": 0, "transmitted": 0}
        self.dropped = 0
        self._write = write or (lambda line: print(line, flush=True))
        self._queue = queue.Queue(maxsize=max_queue)
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="diagnostics", daemon=True)
        self._thread.start()

    # ---- writer thread -------------------------------------------------------------------
    def _run(self):
        while True:
            line = self._queue.get()
            if line is None:
                return
            try:
                self._write(line)
            except Exception:  # output problems must never reach the control loop
                pass

    def _put(self, line):
        try:
            self._queue.put_nowait(line)
        except queue.Full:
            self.dropped += 1

    # ---- rate-limited status ---------------------------------------------------------------
    def due(self, now=None):
        now = self.clock() if now is None else now
        return now >= self.next_status_at

    def status(self, fields_fn, now=None):
        """Queue one status line if the 5 Hz slot is due. fields_fn is only called when due."""
        now = self.clock() if now is None else now
        if now < self.next_status_at:
            return False
        self.next_status_at = now + self.period_s
        self._put(format_status(fields_fn()))
        return True

    # ---- prompt output ---------------------------------------------------------------------
    def event(self, text):
        self._put(f"[DIAG] {text}")

    def approved(self, transmitted):
        self.counts["approved"] += 1
        if transmitted:
            self.counts["transmitted"] += 1

    def rejected(self):
        self.counts["rejected"] += 1

    # ---- shutdown ----------------------------------------------------------------------------
    def close(self, join_timeout_s=2.0):
        """Drain queued lines, stop the writer, and print the shutdown summary (once)."""
        if self._closed:
            return self.summary_line()
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=join_timeout_s)
        line = self.summary_line()
        try:
            self._write(line)
        except Exception:
            pass
        return line

    def summary_line(self):
        c = self.counts
        return (f"[DIAG] SHUTDOWN SUMMARY: approved={c['approved']} rejected={c['rejected']} "
                f"transmitted={c['transmitted']} dropped_status_lines={self.dropped}")


def format_status(f):
    """One status line. Keys are optional; a missing value prints as n/a."""
    clutch = " ".join(
        f"{side}={'PRESSED' if f.get('pressed', {}).get(side) else 'released'}"
        for side in ("left", "right")
    )
    return (
        f"[DIAG] arm={f.get('arm', 'none')} clutch: {clutch} | "
        f"measured_tcp={_fmt_vec(f.get('measured'))} proposed_tcp={_fmt_vec(f.get('proposed'))} | "
        f"displacement_from_start={_fmt_num(f.get('displacement'), ' mm')} | "
        f"tracking={_fmt_num(f.get('tracking'), ' deg')} | "
        f"gate={f.get('gate', 'n/a')} | transmission={f.get('transmit', 'n/a')} | "
        f"telemetry_age={_fmt_num(f.get('telemetry_age_ms'), ' ms', 1)} "
        f"cycle={_fmt_num(f.get('cycle_ms'), ' ms', 1)}"
    )

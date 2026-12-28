"""Per-follower workers for the dual-arm loop. Offline logic only: no hardware, no MuJoCo.

Architecture
  * One shared leader reader and one shared telemetry read, both done by the supervisor once per
    cycle. The supervisor publishes that snapshot to every worker.
  * Each follower has an ArmWorker thread. The worker owns that follower's clutch mapping, planner
    state and its view of its own stream. It never sends a command.
  * The supervisor (the main thread) collects one proposal per follower for the current cycle,
    within a deadline. It runs the joint collision check, the gates and the interlock, sends in a
    fixed order, and returns a verdict to each worker through its inbox.

Workers share read-only cycle inputs. The supervisor owns mutable simulation data.
Threads can overlap native work, but Python bytecode can contend for the GIL.

Stale and unvalidated commands
  A send needs a proposal keyed by the current cycle. A proposal for any other cycle is ignored and
  pruned. A proposal that misses the deadline is a coordinated hold, not a send.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


class WorkerTimeout(RuntimeError):
    """Not every follower's proposal for this cycle arrived within the deadline."""

    def __init__(self, cycle, missing):
        self.cycle = cycle
        self.missing = tuple(sorted(missing))
        super().__init__(f"worker proposal missing for cycle {cycle}: {list(self.missing)}")


@dataclass(frozen=True)
class Snapshot:
    """One synchronized read for both followers, published to every worker for one cycle."""

    cycle: int
    frame: object       # the shared leader frame read this cycle
    q: dict             # joints (deg) per arm, from the same telemetry read
    pressed: dict       # clutch state per arm
    measured: dict      # TCP (mm) per arm, computed from q
    hold_only: bool = False  # Process clutch and faults, skip new movement planning.


@dataclass(frozen=True)
class Proposal:
    side: str
    cycle: int
    engaged: bool = False     # clutch down, leader mapped and engaged
    far: bool = False         # goal at least 0.3 mm from the measured pose (start criterion)
    candidate: object = None  # planner result while streaming
    streaming: bool = False   # the worker's own view of its stream when it proposed
    reason: str | None = None # worker-side failure text, if any
    fatal: bool = False       # a failure that ends the run (not a hold)


class ProposalBoard:
    """Proposals keyed by (cycle, side). collect() accepts only the cycle it was asked for."""

    def __init__(self):
        self._cond = threading.Condition()
        self._items = {}
        self._fatal = None
        self._waiting = None

    def post(self, proposal):
        with self._cond:
            # Never lose a worker failure to pruning or a late peer.
            if proposal.fatal and self._fatal is None:
                self._fatal = proposal
            self._items[(proposal.cycle, proposal.side)] = (proposal, time.monotonic())
            if self._waiting is not None:
                cycle, sides = self._waiting
                if proposal.fatal or all((cycle, s) in self._items for s in sides):
                    self._cond.notify()

    def collect(self, cycle, sides, timeout_s):
        """Wait until every side has a proposal for `cycle`. Raises WorkerTimeout at the deadline."""
        sides = tuple(sides)
        end = time.monotonic() + timeout_s
        with self._cond:
            while True:
                got = {}
                for s in sides:
                    entry = self._items.get((cycle, s))
                    got[s] = entry[0] if entry is not None and entry[1] <= end else None
                if self._fatal is not None:
                    # A complete fatal result is handled by the supervisor as usual.
                    if not all(got.values()) or got.get(self._fatal.side) is not self._fatal:
                        raise RuntimeError(f"{self._fatal.side} worker failed: {self._fatal.reason}")
                if all(p is not None for p in got.values()):
                    self._prune(cycle)
                    return got
                left = end - time.monotonic()
                if left <= 0:
                    missing = [s for s, p in got.items() if p is None]
                    self._prune(cycle)
                    raise WorkerTimeout(cycle, missing)
                self._waiting = (cycle, sides)
                try:
                    self._cond.wait(left)
                finally:
                    self._waiting = None

    def _prune(self, cycle):
        """Drop proposals for this cycle and older: they can no longer be sent."""
        for key in [k for k in self._items if k[0] <= cycle]:
            del self._items[key]


class ArmWorker(threading.Thread):
    """Runs one follower's step once per published snapshot, in its own thread.

    step(side, snapshot, messages) -> Proposal. It runs here, so the step owns its arm's state.
    messages are the supervisor's commands since the previous step, applied before the step.
    """

    def __init__(self, side, step, board):
        super().__init__(name=f"arm-{side}", daemon=True)
        self.side = side
        self._step = step
        self._board = board
        self._cond = threading.Condition()
        self._snapshot = None
        self._inbox = []
        self._halt = False
        self.steps = 0
        self.ready = threading.Event()

    def publish(self, snapshot):
        with self._cond:
            self._snapshot = snapshot
            self._cond.notify_all()

    def send_message(self, message):
        with self._cond:
            self._inbox.append(message)

    def stop_worker(self):
        with self._cond:
            self._halt = True
            self._cond.notify_all()

    def run(self):
        last_cycle = None
        self.ready.set()
        while True:
            with self._cond:
                while not self._halt and (self._snapshot is None or self._snapshot.cycle == last_cycle):
                    self._cond.wait()
                if self._halt:
                    return
                snap = self._snapshot
                messages, self._inbox = self._inbox, []
            last_cycle = snap.cycle
            try:
                proposal = self._step(self.side, snap, messages)
            except Exception as exc:  # reported to the supervisor, which ends the run
                proposal = Proposal(
                    self.side, snap.cycle, reason=f"{type(exc).__name__}: {exc}", fatal=True,
                )
            self.steps += 1
            self._board.post(proposal)

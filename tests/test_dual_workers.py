"""Offline tests for the per-follower workers and proposal board. No hardware, no MuJoCo."""

import threading
import time

import pytest

from dasl_rb5_sim.control.dual_workers import (
    ArmWorker,
    Proposal,
    ProposalBoard,
    Snapshot,
    WorkerTimeout,
)


def _snap(cycle):
    return Snapshot(cycle=cycle, frame=None, q={}, pressed={}, measured={})


def test_board_returns_only_when_every_side_posted_for_the_cycle():
    board = ProposalBoard()
    board.post(Proposal("left", 1))
    board.post(Proposal("right", 1))
    got = board.collect(1, ("left", "right"), 0.1)
    assert set(got) == {"left", "right"}


def test_board_times_out_and_names_the_missing_side():
    board = ProposalBoard()
    board.post(Proposal("left", 1))
    with pytest.raises(WorkerTimeout) as info:
        board.collect(1, ("left", "right"), 0.02)
    assert info.value.missing == ("right",)


def test_stale_proposal_from_an_earlier_cycle_is_never_used():
    """A late proposal for cycle 1 must not satisfy the collection for cycle 2."""
    board = ProposalBoard()
    board.post(Proposal("left", 2))
    board.post(Proposal("right", 2))
    board.collect(2, ("left", "right"), 0.1)
    board.post(Proposal("left", 1))  # arrives late, after its cycle was collected
    with pytest.raises(WorkerTimeout):
        board.collect(3, ("left", "right"), 0.02)


def test_worker_step_runs_on_its_own_thread_once_per_snapshot():
    board = ProposalBoard()
    seen = []

    def step(side, snap, messages):
        seen.append((side, snap.cycle, threading.current_thread().name, tuple(messages)))
        return Proposal(side, snap.cycle, engaged=True)

    w = ArmWorker("left", step, board)
    w.start()
    try:
        for c in (1, 2, 3):
            w.publish(_snap(c))
            board.collect(c, ("left",), 1.0)
        w.publish(_snap(3))  # same cycle again: must not be processed twice
        time.sleep(0.05)
    finally:
        w.stop_worker()
        w.join(timeout=1.0)
    assert [c for _, c, _, _ in seen] == [1, 2, 3]
    assert all(name == "arm-left" for _, _, name, _ in seen)
    assert threading.current_thread().name != "arm-left"


def test_messages_are_delivered_before_the_next_step():
    board = ProposalBoard()
    seen = []

    def step(side, snap, messages):
        seen.append(tuple(messages))
        return Proposal(side, snap.cycle)

    w = ArmWorker("right", step, board)
    w.start()
    try:
        w.publish(_snap(1))
        board.collect(1, ("right",), 1.0)
        w.send_message(("verdict", True))
        w.send_message(("start",))
        w.publish(_snap(2))
        board.collect(2, ("right",), 1.0)
    finally:
        w.stop_worker()
        w.join(timeout=1.0)
    assert seen[0] == ()
    assert seen[1] == (("verdict", True), ("start",))


def test_worker_exception_becomes_a_fatal_proposal():
    board = ProposalBoard()

    def step(side, snap, messages):
        raise ValueError("leader out of range")

    w = ArmWorker("left", step, board)
    w.start()
    try:
        w.publish(_snap(1))
        got = board.collect(1, ("left",), 1.0)["left"]
    finally:
        w.stop_worker()
        w.join(timeout=1.0)
    assert got.fatal is True
    assert "leader out of range" in got.reason


def test_delayed_worker_is_reported_as_a_timeout_not_a_send():
    """A worker slower than the deadline produces no proposal for that cycle."""
    board = ProposalBoard()

    def slow(side, snap, messages):
        time.sleep(0.05)
        return Proposal(side, snap.cycle, engaged=True)

    w = ArmWorker("right", slow, board)
    w.start()
    try:
        w.publish(_snap(1))
        with pytest.raises(WorkerTimeout) as info:
            board.collect(1, ("right",), 0.01)
        assert info.value.missing == ("right",)
    finally:
        w.stop_worker()
        w.join(timeout=2.0)
    assert not w.is_alive()


def test_stop_worker_ends_an_idle_thread_promptly():
    board = ProposalBoard()
    w = ArmWorker("left", lambda s, snap, m: Proposal(s, snap.cycle), board)
    w.start()
    w.stop_worker()
    w.join(timeout=1.0)
    assert not w.is_alive()


def test_worker_fault_survives_a_missing_peer_and_stale_cycle():
    board = ProposalBoard()
    board.post(Proposal("left", 1, fatal=True, reason="bad leader"))
    with pytest.raises(RuntimeError, match="bad leader"):
        board.collect(1, ("left", "right"), 0.01)
    for side in ("left", "right"):
        board.post(Proposal(side, 2))
    with pytest.raises(RuntimeError, match="bad leader"):
        board.collect(2, ("left", "right"), 0.01)


def test_proposal_posted_after_deadline_cannot_win_wakeup_race(monkeypatch):
    from types import SimpleNamespace
    from dasl_rb5_sim.control import dual_workers
    board = ProposalBoard()
    clock = iter([0., 0., .011, .012])
    monkeypatch.setattr(dual_workers, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(board._cond, "wait", lambda timeout: board.post(Proposal("left", 1)))
    with pytest.raises(WorkerTimeout):
        board.collect(1, ("left",), .010)

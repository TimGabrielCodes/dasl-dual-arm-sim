"""Operator diagnostics: rate limiting, prompt events, non-blocking queue, shutdown summary."""

import threading

import physical_loop_harness as H
from dasl_rb5_sim.hardware.diagnostics import Diagnostics, format_status


def _collect():
    lines = []
    return lines, lines.append


def test_status_is_limited_to_5_hz_and_fields_are_lazy():
    lines, write = _collect()
    now = [0.0]
    d = Diagnostics(write=write, rate_hz=5.0, clock=lambda: now[0])
    calls = []

    def fields():
        calls.append(1)
        return {"arm": "right"}

    assert d.status(fields) is True           # due immediately
    for t in (0.05, 0.10, 0.199):             # inside the 200 ms slot
        now[0] = t
        assert d.status(fields) is False
    now[0] = 0.2
    assert d.status(fields) is True           # next slot
    d.close()
    status_lines = [l for l in lines if "arm=right" in l]
    assert len(status_lines) == 2
    assert len(calls) == 2                    # fields only built when a line is due


def test_events_are_never_rate_limited():
    lines, write = _collect()
    d = Diagnostics(write=write, rate_hz=5.0, clock=lambda: 0.0)
    for i in range(10):
        d.event(f"event {i}")
    d.close()
    assert [l for l in lines if l.startswith("[DIAG] event ")] == [f"[DIAG] event {i}" for i in range(10)]


def test_full_queue_drops_and_counts_without_blocking():
    gate = threading.Event()
    lines = []

    def slow_write(line):
        gate.wait(timeout=5)                  # writer stalls; the caller must not
        lines.append(line)

    d = Diagnostics(write=slow_write, rate_hz=5.0, clock=lambda: 0.0, max_queue=4)
    for i in range(50):
        d.event(f"e{i}")                      # must return immediately
    assert d.dropped > 0
    gate.set()
    d.close()
    assert d.dropped + len(lines) >= 50 - 1   # every line either written or counted as dropped
    assert "dropped_status_lines=" in d.summary_line()


def test_shutdown_summary_counts_and_single_print():
    lines, write = _collect()
    d = Diagnostics(write=write, clock=lambda: 0.0)
    d.approved(transmitted=False)
    d.approved(transmitted=True)
    d.approved(transmitted=True)
    d.rejected()
    d.close()
    d.close()                                 # idempotent: no second summary
    summaries = [l for l in lines if "SHUTDOWN SUMMARY" in l]
    assert summaries == [
        "[DIAG] SHUTDOWN SUMMARY: approved=3 rejected=1 transmitted=2 dropped_status_lines=0"
    ]


def test_format_status_tolerates_missing_fields():
    line = format_status({})
    assert line.startswith("[DIAG] arm=none")
    assert "gate=n/a" in line and "measured_tcp=n/a" in line


def test_end_to_end_summary_matches_run_events(monkeypatch, capsys):
    """Mocked physical run: the printed summary agrees with the approvals and rejections seen."""
    from test_physical_loop_mocked import _interrupt, _press_ramp, _release, _script

    out = H.run_physical(
        _script(dict(count=3), _press_ramp(40), _release(5), _interrupt()),
        monkeypatch=monkeypatch,
    )
    text = capsys.readouterr().out
    approvals = len(out.of("approved"))
    rejections = len(out.of("rejected"))
    assert approvals > 0
    assert f"approved={approvals} " in text
    assert f"rejected={rejections} " in text
    assert "transmitted=0 " in text           # transmission disabled: nothing transmitted
    assert "SHUTDOWN SUMMARY" in text

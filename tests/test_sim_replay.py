"""Requirement 11: recorded leader session replay is reproducible and matches its snapshot."""

import json
from pathlib import Path

import numpy as np
import pytest

from dasl_rb5_sim.validation import sessions as S
from dasl_rb5_sim.validation.dual_sim import DualSimTeleop, SimConfig

DATA = Path(__file__).resolve().parent / "data"


def run_session(cfg=SimConfig()):
    frames = S.load_session(DATA / "sim_session_bimanual.json")
    h = DualSimTeleop(cfg)
    ok, msg = h.arm_interlock()
    assert ok, msg
    records = S.replay(h, frames)
    return h, records


def test_replay_is_bit_for_bit_reproducible():
    h1, r1 = run_session()
    h2, r2 = run_session()
    assert [(r.selected, r.accepted, r.reasons) for r in r1] == [(r.selected, r.accepted, r.reasons) for r in r2]
    for a, b in zip(r1, r2):
        if a.requested is not None:
            np.testing.assert_array_equal(a.requested, b.requested)
    for s in ("left", "right"):
        np.testing.assert_array_equal(h1.measured_state()[s], h2.measured_state()[s])


def test_replay_matches_recorded_snapshot():
    h, records = run_session()
    expected = json.loads((DATA / "sim_session_expected.json").read_text())
    actual = S.summarize(h, records)
    assert actual["cycles"] == expected["cycles"]
    assert actual["accepted"] == expected["accepted"]
    assert actual["decision_counts"] == expected["decision_counts"]
    for s in ("left", "right"):
        np.testing.assert_allclose(actual["final_joints_deg"][s], expected["final_joints_deg"][s], atol=1e-7)
    assert actual["max_tracking_error_mm"] == pytest.approx(expected["max_tracking_error_mm"], abs=1e-7)


def test_replay_policy_matches_physical_policy():
    """The recorded bimanual session has both clutches pressed in its last phase: sequential policy rejects it."""
    _, records = run_session()
    assert any("One active arm" in r for rec in records for r in rec.reasons)


def test_session_file_is_the_expected_format():
    frames = S.load_session(DATA / "sim_session_bimanual.json")
    assert len(frames) > 100
    assert set(frames[0]) == {"t", "leader", "raw"}

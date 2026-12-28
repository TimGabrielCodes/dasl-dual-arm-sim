"""Offline tests for the planner replay harness. No hardware, nothing transmitted."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.validation import planner_replay as pr  # noqa: E402

Q0 = (0.0, 0.0, 90.0, 0.0, 90.0, 0.0)


def profile(travel):
    return dict(speed_mm_s=250.0, accel_mm_s2=2500.0, joint_speed_deg_s=60.0, lead_mm=10.0,
                travel_mm=travel)


def test_same_input_gives_same_sim_result_twice():
    tr = pr.synthetic_trace(seconds=4.0)
    a = pr.run_sim(tr, q0_deg=Q0)
    b = pr.run_sim(tr, q0_deg=Q0)
    assert np.allclose(np.asarray(a.target), np.asarray(b.target))


def test_no_motion_while_clutch_released():
    tr = pr.synthetic_trace(seconds=10.0)
    for run in (pr.run_sim(tr, q0_deg=Q0), pr.run_physical(tr, q0_deg=Q0, profile=profile(1000.0))):
        released = ~np.asarray(run.engaged)
        target = np.asarray(run.target)
        moved = np.linalg.norm(np.diff(target, axis=0), axis=1)[released[1:]]
        assert moved.size and moved.max() < 0.05, run.name  # re-anchoring to FK leaves a sub-0.05 mm drift


def test_small_workspace_sphere_causes_lag_that_large_one_does_not():
    tr = pr.synthetic_trace(seconds=10.0)
    small = pr.summarize(pr.run_physical(tr, q0_deg=Q0, profile=profile(150.0)), 0.02)
    large = pr.summarize(pr.run_physical(tr, q0_deg=Q0, profile=profile(1000.0)), 0.02)
    assert small["cartesian_lag_mm_max"] > 10 * large["cartesian_lag_mm_max"]


def test_matching_workspace_gives_matching_tracking():
    tr = pr.synthetic_trace(seconds=10.0)
    sim, phys = pr.compare(tr, q0_deg=Q0, profile=profile(1000.0))
    assert phys["cartesian_lag_mm_max"] == pytest.approx(sim["cartesian_lag_mm_max"], abs=0.5)
    assert phys["direction_cos_mean"] == pytest.approx(sim["direction_cos_mean"], abs=1e-3)


def test_joint_stop_is_reported_and_blocks_in_both_planners():
    tr = pr.synthetic_trace(seconds=10.0)
    tr.q[:, 3] += np.where(tr.t > 1, 1.5 * np.sin(0.5 * tr.t), 0.0)
    sim, phys = pr.compare(tr, q0_deg=Q0, profile=profile(1000.0))
    assert sim["stop_cycles"] > 0 and phys["stop_cycles"] > 0
    assert sim["stop_reasons"] and phys["stop_reasons"]


def test_physical_run_blocks_until_clutch_release_after_a_stop():
    tr = pr.synthetic_trace(seconds=10.0)
    tr.q[:, 3] += np.where(tr.t > 1, 1.5 * np.sin(0.5 * tr.t), 0.0)
    run = pr.run_physical(tr, q0_deg=Q0, profile=profile(1000.0))
    assert "blocked until clutch release" in set(run.stop)


def test_csv_loader_refuses_empty_recordings(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("time_s,seq,issue\n0.0,,timeout\n")
    with pytest.raises(ValueError):
        pr.trace_from_csv(p, "R")

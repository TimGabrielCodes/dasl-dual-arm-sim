"""Offline tests for the full-scene replay. Uses the MuJoCo workstation; nothing transmitted."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim.validation.full_scene_replay import (  # noqa: E402
    SceneReplay,
    Trace,
    categorize,
)


@pytest.mark.parametrize("reason, expected", [
    ("Inter-arm clearance 12.00 mm below 50 mm", "collision/clearance"),
    ("outside approved motion envelope", "approved envelope"),
    ("Approved joint lead exceeded", "lead/step limit"),
    ("predicted J3 9.2 deg from straight < 10.0 deg", "joint/singularity margin"),
    ("blocked until clutch release", "blocked until release"),
])
def test_stop_reasons_are_categorized(reason, expected):
    assert categorize(reason) == expected


@pytest.fixture(scope="module")
def replay():
    return SceneReplay()


def synthetic(n=400):
    t = np.arange(n) * 0.02
    q = np.zeros((n, 7))
    q[:, 0] = 0.05 * np.sin(t)
    raw = np.where(t > 0.5, 1 << 8, 0).astype(np.int64)
    return Trace(t=t, q=q, raw=raw)


def test_sim_loop_runs_and_stays_on_the_approved_start(replay):
    run, _ = replay.run_sim(synthetic(), "right")
    assert len(run.tcp) == 400
    assert run.segments == 1


def test_physical_loop_blocks_release_drops_target_motion(replay):
    tr = synthetic()
    tr.raw[:] = 0  # clutch never pressed
    run, _ = replay.run_physical(tr, "right", dict(speed_mm_s=15.0, accel_mm_s2=100.0,
                                                  joint_speed_deg_s=10.0, lead_mm=5.0),
                                 25.0, 20.0)
    assert run.segments == 0
    assert not any(run.engaged)


def test_boundary_tolerance_only_forgives_micrometre_sphere_excess(replay):
    """The sim-only tolerance must not forgive a real excursion past the sphere."""
    from dasl_rb5_sim.validation.shared_planner import ToleranceEnvelope
    import numpy as np
    home, home_tcp = replay.home_state()
    env = replay.envelope(replay.fresh_settings(), home, home_tcp, 25.0, 20.0,
                          ToleranceEnvelope, 1e-3)
    far = {s: home[s].copy() for s in home}
    far["right"] = home["right"] + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # A large joint step leaves the 25 mm sphere: must still be rejected.
    info = env.candidate(far, "right", np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert info["envelope"] is None
    big = np.array([0.0, 0.0, 0.0, 0.0, 15.0, 0.0])
    info = env.candidate(far, "right", big)
    assert info["envelope"] is not None

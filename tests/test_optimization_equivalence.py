"""Equivalence of the optimized per-cycle validation and planning with the pre-optimization reference.

The reference is the copy taken before the change, in tests/reference/. Every
comparison is exact (dict equality, bitwise array equality). Any difference is a failure, because
the optimization is only allowed to remove recomputation, never to change a decision.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "tests" / "reference"
for p in (ROOT / "examples", ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up by name while it executes
    spec.loader.exec_module(mod)
    return mod


ref_env = _load("ref_dual_envelope", ARCHIVE / "dual_envelope.py")
ref_cyc = _load("ref_dual_cycle", ARCHIVE / "dual_cycle.py")

from dasl_rb5_sim._teleop.kinematics import RB5Model  # noqa: E402
from dasl_rb5_sim._teleop.mapping import Limits  # noqa: E402
from dasl_rb5_sim._teleop.safety import Watch  # noqa: E402
from dasl_rb5_sim._teleop.settings import load_settings  # noqa: E402
from dasl_rb5_sim.control import dual_cycle as new_cyc  # noqa: E402
from dasl_rb5_sim.hardware.tcp_config import verified_offset  # noqa: E402
from dasl_rb5_sim.safety import dual_envelope as new_env  # noqa: E402
from dasl_rb5_sim.safety.rectangular_workspace import CombinedWorkspace  # noqa: E402

HOME = np.array((0.0, 0.0, 105.0, 0.0, 90.0, 0.0))
# Physical follower poses read by the operator (joint degrees, CB06 convention).
MEASURED = {
    "left": np.array([189.990, -79.564, -29.103, -5.319, -33.258, 243.560]),
    "right": np.array([151.695, 51.592, 109.636, -60.908, 155.745, 4.524]),
}
SIDES = ("left", "right")
RESULT_KEYS = ("measured_stop", "predicted_stop", "envelope", "clearance")


def _settings():
    s, _ = load_settings(str(ROOT / "external/rb5-lunchbox-packing/configs/real.yaml"), real=True)
    from dasl_rb5_sim.control.dual_cycle import apply_operating_profile
    apply_operating_profile(s, speed_mm_s=20.0, accel_mm_s2=100.0, joint_speed_deg_s=20.0, lead_mm=2.0)
    return s


@pytest.fixture(scope="module")
def world():
    from shared_planner_interactive import TEST_HOME_DEG, Session, resolve
    from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
    from dasl_rb5_sim.simulation import Simulation
    import test_shared_gate as T

    rig = DASLWorkstation()
    sim = Simulation(viewer=False, workstation=rig, workstation_clearance=0.020)
    home = {x: np.asarray(TEST_HOME_DEG, float) for x in SIDES}
    sess = Session(resolve("rectangular", profile="commissioning"), sim, rig, home, T.PROFILE,
                   25.0, 20.0, planner_sphere_mm=25.0, strict_envelope=True)
    bridge = sess.env.bridge
    settings = _settings()
    models = {s: RB5Model(verified_offset(s)) for s in SIDES}
    biases = {s: np.zeros(3) for s in SIDES}
    home_deg = {s: HOME.copy() for s in SIDES}
    home_tcp = {s: models[s].tcp(HOME)[0] + biases[s] for s in SIDES}
    watch = Watch(settings.safety)
    kwargs = dict(sim=sim, bridge=bridge, models=models, biases=biases, watch=watch,
                  home_deg=home_deg, home_tcp_mm=home_tcp, travel_mm=25.0, joint_travel_deg=20.0)
    return {
        "sim": sim, "bridge": bridge, "models": models, "watch": watch, "settings": settings,
        "new": new_env.DualEnvelope(**kwargs),
        "old": ref_env.DualEnvelope(**kwargs),
    }


def _pose_set(world, rng):
    """Named poses: home, measured, near limits, singularities, elbow straight, random samples."""
    poses = {
        "home": {s: HOME.copy() for s in SIDES},
        "measured": {s: MEASURED[s].copy() for s in SIDES},
        "near_limit": {"left": np.array([0, 178.5, 105, 0, 90, 0.0]),
                       "right": np.array([0, -178.5, 105, 0, 90, 0.0])},
        "j5_singular": {s: np.array([0, 0, 105, 0.3, 0.2, 0.0]) for s in SIDES},
        "elbow_straight": {s: np.array([0, 0, 0.5, 0, 90, 0.0]) for s in SIDES},
    }
    for i in range(60):
        poses[f"random{i}"] = {s: rng.uniform(-150, 150, 6) for s in SIDES}
    return poses


def _increments(rng):
    base = [np.zeros(6)]
    for j in range(6):
        d = np.zeros(6)
        d[j] = np.degrees(0.0005)  # one cycle of the teleop ramp
        base.append(d)
        big = np.zeros(6)
        big[j] = 0.2
        base.append(big)
    for _ in range(4):
        base.append(rng.uniform(-2.0, 2.0, 6))
    base.append(rng.uniform(-10.0, 10.0, 6))
    base.append(np.array([0, 5.0, 0, 0, 0, 0]))  # push joint 2 toward a limit
    base.append(np.array([0, 0, 0, 0, -15.0, 0]))  # push joint 5 toward a singularity
    return base


def test_candidate_and_state_match_reference_everywhere(world):
    rng = np.random.default_rng(7)
    new, old = world["new"], world["old"]
    seen = {k: 0 for k in RESULT_KEYS}
    accepted = 0
    checked = 0
    for name, q in _pose_set(world, rng).items():
        assert old.set_state(q) == new.set_state(q), name
        for side in SIDES:
            for dq in _increments(rng):
                ref = old.candidate(q, side, dq)
                got = new.candidate(q, side, dq)
                assert got == ref, (name, side, dq.round(4).tolist(), ref, got)
                checked += 1
                if all(got[k] is None for k in RESULT_KEYS):
                    accepted += 1
                for k in RESULT_KEYS:
                    if got[k] is not None:
                        seen[k] += 1
    # Coverage: the sample must include accepted and rejected candidates of each kind.
    assert accepted > 0
    assert all(seen[k] > 0 for k in ("predicted_stop", "envelope")), seen
    assert checked > 1000


def test_alternating_poses_do_not_reuse_stale_state(world):
    rng = np.random.default_rng(11)
    new, old = world["new"], world["old"]
    poses = list(_pose_set(world, rng).values())[:12]
    for i in range(40):
        q = poses[i % len(poses)]
        side = SIDES[i % 2]
        dq = rng.uniform(-1.0, 1.0, 6)
        assert new.candidate(q, side, dq) == old.candidate(q, side, dq)


def test_fraction_zero_reuse_only_when_joints_identical(world):
    new = world["new"]
    q = {s: MEASURED[s].copy() for s in SIDES}
    new.set_state(q)
    cached = new._stop_cache["right"]
    assert cached[0] == q["right"].tobytes()
    # A one-ulp change in the joints must not match the cache.
    q2 = dict(q)
    q2["right"] = np.nextafter(q["right"], np.inf)
    assert q2["right"].tobytes() != cached[0]


def test_flange_derived_values_are_bitwise_identical(world):
    rng = np.random.default_rng(3)
    for s in SIDES:
        model = world["models"][s]
        for _ in range(300):
            q = rng.uniform(-170, 170, 6)
            t = model.flange(q)
            assert new_env._shoulder_from_flange(t) == model.shoulder_margin(q)
            assert np.array_equal(t[:3, 3] + t[:3, :3] @ model.offset, model.tcp(q)[0])


def test_jacobian_cache_is_bitwise_and_per_call(world):
    rng = np.random.default_rng(5)
    model = world["models"]["right"]
    cm = new_cyc.CycleKinematics(model)
    for _ in range(50):
        q = rng.uniform(-150, 150, 6)
        assert np.array_equal(cm.jacobian(q), model.jacobian(q))
        assert np.array_equal(cm.jacobian(q), model.jacobian(q))  # hit returns the same matrix
        dp = rng.uniform(-3, 3, 3)
        assert np.array_equal(cm.predict(q, dp), model.predict(q, dp))
    # A changed joint vector is a miss, never a stale hit.
    q = rng.uniform(-150, 150, 6)
    cm.jacobian(q)
    q2 = q.copy()
    q2[0] = np.nextafter(q[0], np.inf)
    misses = cm.misses
    assert np.array_equal(cm.jacobian(q2), model.jacobian(q2))
    assert cm.misses == misses + 1


def test_plan_candidate_one_cache_per_call_and_identical_output(world, monkeypatch):
    settings = world["settings"]
    limits = Limits(settings)
    watch = world["watch"]
    made = []
    real = new_cyc.CycleKinematics

    class Recording(real):
        def __init__(self, model):
            super().__init__(model)
            made.append(self)

    monkeypatch.setattr(new_cyc, "CycleKinematics", Recording)
    goals_offsets = [np.array([15.0, 0, 0]), np.array([0, -20.0, 0]), np.array([0, 0, 30.0]),
                     np.array([0.1, 0, 0])]
    for side in SIDES:
        model = world["models"][side]
        ws_ref = None
        for goal_off in goals_offsets:
            q = {s: MEASURED[s].copy() for s in SIDES}[side]
            p0, _ = model.tcp(q)
            goal = p0 + goal_off
            workspace = CombinedWorkspace(p0, np.eye(3), 25.0)
            target = p0.copy()
            prev = np.zeros(3)
            for cycle in range(25):
                before = len(made)
                new_c = new_cyc.plan_candidate(target, goal, p0, q, model, workspace, limits, watch, prev, 2.0)
                assert len(made) == before + 1  # exactly one cache per call
                assert made[-1].misses <= 1  # the cache never serves a different joint vector
                ref_ws = CombinedWorkspace(p0, np.eye(3), 25.0)
                old_c = ref_cyc.plan_candidate(target, goal, p0, q, model, ref_ws, limits, watch, prev, 2.0)
                assert new_c.reason == old_c.reason, (side, goal_off, cycle)
                if old_c.reason is None:
                    assert np.array_equal(new_c.target, old_c.target)
                    assert np.array_equal(new_c.dq, old_c.dq)
                assert new_c.plan.stop == old_c.plan.stop
                assert tuple(new_c.plan.margins) == tuple(old_c.plan.margins)
                assert new_c.plan.max_dq == old_c.plan.max_dq
                if new_c.reason is not None:
                    break
                prev = np.asarray(new_c.target, float) - np.asarray(target, float)
                target = new_c.target
                q = q + new_c.dq  # follow the accepted increment, as the loop does

"""Offline regression tests for examples/shared_planner_interactive.py.

Headless simulation only. Startup poses and leader frames are test fixtures;
no CB06 or RB-Y1 hardware is contacted.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import shared_planner_interactive as spi  # noqa: E402

from dasl_rb5_sim.safety.dual_envelope import DualEnvelope  # noqa: E402
from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation  # noqa: E402
from dasl_rb5_sim.simulation import Simulation  # noqa: E402
from dasl_rb5_sim.validation.shared_planner import ToleranceEnvelope  # noqa: E402

PROFILE = {"speed": 15.0, "accel": 100.0, "joint_speed": 10.0, "lead": 2.0}
HOME = {s: np.asarray(spi.TEST_HOME_DEG, dtype=float) for s in spi.SIDES}


@pytest.fixture
def make_session():
    sims = []

    def build(config, startup=HOME, profile=PROFILE, travel=25.0, joint_travel=20.0,
              workspace=None, profile_name=None):
        choice = spi.resolve(config, workspace=workspace, profile=profile_name)
        if choice["profile"] == "original":
            profile = None
        rig = DASLWorkstation()
        sim = Simulation(viewer=False, workstation=rig, workstation_clearance=0.020)
        sims.append((sim, rig))
        return spi.Session(choice, sim, rig, startup, profile, travel, joint_travel)

    yield build
    for sim, _rig in sims:
        if hasattr(sim, "close"):
            sim.close()


def frame(left=None, right=None, raw_left=0, raw_right=0):
    q = np.zeros((2, 7))
    if left is not None:
        q[0] = left
    if right is not None:
        q[1] = right
    return SimpleNamespace(q=q, raw_left=raw_left, raw_right=raw_right, seq=0)


def test_config_defaults_are_unchanged():
    physical = spi.resolve("physical")
    shared = spi.resolve("shared")
    assert physical["envelope"] is DualEnvelope and physical["workspace"] == "sphere"
    assert shared["envelope"] is ToleranceEnvelope and shared["boundary_tol_mm"] == spi.SHARED_BOUNDARY_TOL_MM
    assert physical["profile"] == shared["profile"] == "commissioning"


def test_rectangular_config_and_overrides_are_independent():
    rect = spi.resolve("rectangular")
    assert rect["workspace"] == "rectangular" and rect["profile"] == "commissioning"
    original = spi.resolve("rectangular", profile="original")
    assert original["workspace"] == "rectangular" and original["profile"] == "original"
    sphere_on_rect = spi.resolve("rectangular", workspace="sphere")
    assert sphere_on_rect["envelope"] is DualEnvelope
    rect_on_physical = spi.resolve("physical", workspace="rectangular")
    assert rect_on_physical["envelope"] is spi.RectangularEnvelope


def test_unknown_choices_refused():
    with pytest.raises(ValueError):
        spi.resolve("baseline")
    with pytest.raises(ValueError):
        spi.resolve("physical", workspace="cube")
    with pytest.raises(ValueError):
        spi.resolve("physical", profile="fast")


def test_profile_cannot_raise_upstream_caps(make_session):
    too_fast = dict(PROFILE, speed=10_000.0)
    with pytest.raises(ValueError):
        make_session("physical", profile=too_fast)


def test_startup_refuses_non_finite_pose(make_session):
    bad = {"left": np.array([0.0, np.nan, 105.0, 0.0, 90.0, 0.0]), "right": HOME["right"]}
    with pytest.raises(RuntimeError, match="non-finite"):
        make_session("physical", startup=bad)


def test_original_profile_uses_unmodified_upstream_limits(make_session):
    session = make_session("rectangular", profile_name="original")
    upstream = spi.load_sim_settings()
    assert session.limits.max_step_mm == pytest.approx(upstream.mapping.speed_mm_s * upstream.servo.period_s)
    assert session.lead_mm == pytest.approx(session.limits.max_lead_mm)


def test_commissioning_profile_applies_approved_caps(make_session):
    session = make_session("rectangular")
    assert session.limits.max_step_mm == pytest.approx(PROFILE["speed"] * session.settings.servo.period_s)


def test_rectangular_box_uses_workstation_axes_and_mounting():
    rig = DASLWorkstation()
    R = rig.rotation("left")
    home = np.array([460.0, -110.0, 370.0])
    box = spi.RectangularRange(home, R)
    # Workstation +X is "left" by the leader mapping: 151 mm along it is outside.
    p_left = home + R.T @ np.array([151.0, 0.0, 0.0])
    assert box.violations(p_left)[0].startswith("workspace rectangular X axis (left)")
    assert np.allclose(box.world_offset(box.clamp(p_left)), [150.0, 0.0, 0.0], atol=1e-9)
    # Workstation -Y is "forward".
    p_fwd = home + R.T @ np.array([0.0, -160.0, 0.0])
    assert box.violations(p_fwd)[0].startswith("workspace rectangular Y axis (forward)")
    # Z is +/-50 mm, not 150.
    p_up = home + R.T @ np.array([0.0, 0.0, 60.0])
    assert box.violations(p_up)[0].startswith("workspace rectangular Z axis (up)")
    assert box.violations(home + R.T @ np.array([0.0, 0.0, 49.0])) == []


def test_rectangular_clamp_is_identity_inside_and_bounded_outside():
    rig = DASLWorkstation()
    home = np.array([460.0, -110.0, 370.0])
    box = spi.RectangularRange(home, rig.rotation("right"))
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = home + rng.uniform(-400, 400, 3)
        clamped = box.clamp(p)
        assert np.all(np.abs(box.world_offset(clamped)) <= np.asarray(spi.RECT_HALF_MM) + 1e-9)
        if not box.violations(p):
            np.testing.assert_allclose(clamped, p, atol=1e-9)


def test_session_mounting_matches_rig(make_session):
    session = make_session("rectangular")
    rig = DASLWorkstation()
    for s in spi.SIDES:
        np.testing.assert_allclose(session.ranges[s].R, rig.rotation(s))


def test_rectangular_envelope_rejects_box_excess(make_session):
    session = make_session("rectangular", joint_travel=90.0)
    dq = np.array([30.0, 0, 0, 0, 0, 0])
    info = session.env.candidate(session.q, "left", dq)
    assert info["envelope"] is not None
    assert "workspace rectangular" in info["envelope"]


def test_rectangular_envelope_has_no_sphere(make_session):
    # A ~40 mm move is outside the 25 mm sphere but inside the box: must pass.
    session = make_session("rectangular", travel=25.0, joint_travel=20.0)
    info = session.env.candidate(session.q, "left", np.array([5.0, 0, 0, 0, 0, 0]))
    assert info["envelope"] is None


def test_restriction_notes_name_the_constraint():
    flags = {"speed": True, "range": True, "accel": False}
    notes = spi.restriction_notes(None, np.zeros(3), flags)
    assert "position speed cap" in notes and "workspace clamp" in notes
    assert all("acceleration" not in n for n in notes)
    rig = DASLWorkstation()
    home = np.array([460.0, -110.0, 370.0])
    box = spi.RectangularRange(home, rig.rotation("left"))
    goal = home + rig.rotation("left").T @ np.array([0.0, 0.0, 80.0])
    notes = spi.restriction_notes(box, goal, {"range": True})
    assert any("workspace rectangular Z axis (up)" in n for n in notes)


@pytest.mark.parametrize("config", ["physical", "shared", "rectangular"])
def test_released_clutches_leave_followers_unchanged(make_session, config):
    session = make_session(config)
    before = {s: session.q[s].copy() for s in spi.SIDES}
    status = session.tick(frame())
    assert status == {"left": "RELEASED", "right": "RELEASED"}
    for s in spi.SIDES:
        np.testing.assert_array_equal(session.q[s], before[s])


@pytest.mark.parametrize("config", ["physical", "shared", "rectangular"])
def test_pressed_clutch_only_moves_within_limits(make_session, config):
    session = make_session(config)
    for _ in range(20):
        status = session.tick(frame(left=np.zeros(7), raw_left=1 << 8))
        assert status["left"].startswith(("FOLLOW", "BLOCKED", "HOLD", "PRESSED"))
        assert np.isfinite(session.q["left"]).all()
        assert np.linalg.norm(session.prev_step["left"]) <= session.lead_mm + 1e-6
    np.testing.assert_array_equal(session.q["right"], HOME["right"])


def test_blocked_arm_stays_blocked_until_release(make_session):
    session = make_session("physical")
    session.gates["left"].wait_release = False  # leader gate: clear the entry rule
    session.blocked["left"] = True
    assert session.tick(frame(left=np.zeros(7), raw_left=1 << 8))["left"].startswith("BLOCKED")
    assert session.tick(frame(left=np.zeros(7), raw_left=0))["left"] == "RELEASED"
    assert session.blocked["left"] is False


def test_startup_read_refuses_unready_controller(monkeypatch):
    class FakeChannel:
        def __init__(self, ip, port):
            assert port == 5001  # read-only telemetry port only

        def request_data(self, timeout):
            return SimpleNamespace(sdata=SimpleNamespace())

        def close(self):
            pass

    monkeypatch.setattr(spi, "CompleteChannel", FakeChannel)
    with pytest.raises(RuntimeError, match="not ready"):
        spi.read_cb06_startup("left", "10.0.2.6")


def test_startup_read_refuses_missing_frame(monkeypatch):
    class Empty:
        def __init__(self, ip, port):
            pass

        def request_data(self, timeout):
            return None

        def close(self):
            pass

    monkeypatch.setattr(spi, "CompleteChannel", Empty)
    with pytest.raises(RuntimeError, match="no valid frame"):
        spi.read_cb06_startup("right", "10.0.2.7")


def test_module_never_opens_command_channel():
    source = (ROOT / "examples/shared_planner_interactive.py").read_text()
    assert "Cobot(" not in source
    assert "5000" not in source
    assert "send_command" not in source

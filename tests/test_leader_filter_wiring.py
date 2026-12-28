"""Taeuk's LeaderFilter (deadband + low-pass on the wrist centre and J6) in the production loops.

Both the single-arm and the dual-arm loops give each leader its own filter with Taeuk's parameters.
DASL_LEADER_FILTER=0 turns it off for comparison. The custom lead-cap taper is not used by production.
Mocked hardware only; nothing here connects to a controller or transmits.
"""

import re
from pathlib import Path

import numpy as np
import pytest

import physical_loop_harness as H
from dasl_rb5_sim._teleop.leader import LeaderFilter
from dasl_rb5_sim._teleop.settings import load_settings
from dasl_rb5_sim.control.dry_run import leader_filter_from_env
from dasl_rb5_sim.inputs import virtual_leader
from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm, update_leader_filter, wrist_model
from dasl_rb5_sim.paths import REPO

phys = H.phys
APP = Path(__file__).resolve().parents[1] / "examples" / "dual_cb06_cartesian_async.py"


@pytest.fixture(scope="module")
def settings():
    s, _ = load_settings(REPO / "configs/real.yaml", real=True)
    return s


class CountingFilter(LeaderFilter):
    def __init__(self, *args):
        super().__init__(*args)
        self.calls = 0

    def update(self, p_mm, j6_deg):
        self.calls += 1
        return super().update(p_mm, j6_deg)


def _record_filters(monkeypatch):
    made = []

    def factory(settings):
        f = CountingFilter(settings.mapping.leader_deadband_mm, settings.yaw.leader_deadband_deg,
                           settings.mapping.leader_filter_tau_s, settings.servo.period_s)
        made.append(f)
        return f

    monkeypatch.setattr(phys, "new_leader_filter", factory)
    monkeypatch.setattr(phys, "LEADER_FILTER_ENABLED", True)
    return made


# ---- switch --------------------------------------------------------------------------------
@pytest.mark.parametrize("env, expected", [({}, True), ({"DASL_LEADER_FILTER": ""}, True),
                                           ({"DASL_LEADER_FILTER": "1"}, True),
                                           ({"DASL_LEADER_FILTER": " 0 "}, False)])
def test_leader_filter_switch_values(env, expected):
    assert leader_filter_from_env(env) is expected


@pytest.mark.parametrize("bad", ["on", "off", "true", "2", "yes"])
def test_leader_filter_switch_refuses_other_values(bad):
    with pytest.raises(ValueError):
        leader_filter_from_env({"DASL_LEADER_FILTER": bad})


# ---- unit: the hand and the released-frame helper ------------------------------------------
def test_unfiltered_hand_is_unchanged_by_default(settings):
    plain = VirtualRBY1Arm("left", settings, np.array([400.0, -100.0, 300.0]))
    assert plain.leader_filter is None


def test_hand_and_released_frame_both_reach_the_filter_once(settings):
    lf = CountingFilter(settings.mapping.leader_deadband_mm, settings.yaw.leader_deadband_deg,
                        settings.mapping.leader_filter_tau_s, settings.servo.period_s)
    hand = VirtualRBY1Arm("left", settings, np.array([400.0, -100.0, 300.0]), leader_filter=lf)
    q = np.zeros(7)
    q[0], q[3] = 0.05, -0.2
    hand.update(q, 0)
    assert lf.calls == 1
    update_leader_filter(lf, wrist_model("left"), q)
    assert lf.calls == 2
    update_leader_filter(None, wrist_model("left"), q)  # off: no-op, no error


def test_deadband_holds_a_sub_threshold_wrist_change():
    lf = LeaderFilter(0.3, 0.15, 0.0, 0.02)  # tau 0: only the deadband acts
    p0 = np.array([100.0, 200.0, 300.0])
    lf.update(p0, 10.0)
    held, _ = lf.update(p0 + np.array([0.1, 0.0, 0.0]), 10.0)
    assert np.allclose(held, p0)
    moved, _ = lf.update(p0 + np.array([1.0, 0.0, 0.0]), 10.0)
    assert np.allclose(moved, p0 + np.array([1.0, 0.0, 0.0]))


# ---- production loops ----------------------------------------------------------------------
def _press_script(release_at=None, left=True):
    """Both clutches pressed (or only the right one when left=False, for the single-arm loop)."""
    pl = 256 if left else 0
    s = H.Script()
    s.add(count=3, raw_left=0, raw_right=0)
    s.add(count=60, raw_left=pl, raw_right=256, motion=_both_motion())
    if release_at is not None:
        s.add(count=12, raw_left=0, raw_right=0)
        s.add(count=60, raw_left=pl, raw_right=256, motion=_both_motion(start=72))
    s.add(count=1, action="interrupt")
    return s


def _both_motion(start=0):
    def motion(k):
        left, right = np.zeros(H.LEADER_DOF), np.zeros(H.LEADER_DOF)
        left[0] = right[0] = 0.0002 * (k + start)
        return left, right
    return motion


def test_dual_loop_gives_each_leader_its_own_filter_and_uses_it(monkeypatch):
    made = _record_filters(monkeypatch)
    out = H.run_physical(_press_script(release_at=True), transmit=False, arm="both", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    used = [f for f in made if f.calls > 0]                   # the filters the loop actually fed
    assert len(used) == 2 and used[0] is not used[1]          # independent per leader
    assert out.of("rejected") == []
    assert out.of("rejected") == []


def test_single_loop_uses_the_filter_too(monkeypatch):
    made = _record_filters(monkeypatch)
    out = H.run_physical(_press_script(left=False), transmit=False, arm="right", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    assert any(f.calls > 0 for f in made)


def test_switch_off_runs_without_a_filter(monkeypatch):
    monkeypatch.setattr(phys, "LEADER_FILTER_ENABLED", False)
    assert phys.new_leader_filter(load_settings(REPO / "configs/real.yaml", real=True)[0]) is None
    out = H.run_physical(_press_script(), transmit=False, arm="both", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    assert {f["side"] for f in out.of("approved")} == {"left", "right"}


def test_filter_state_survives_release_and_reengage(monkeypatch):
    """Released cycles are fed to the filter (Taeuk's loop does this every cycle), so its state is
    current at re-press. Counted through the released-frame helper, which only runs while released."""
    made = _record_filters(monkeypatch)
    released_calls = []
    original = phys.update_leader_filter

    def counting(leader_filter, model, q):
        if leader_filter is not None:
            released_calls.append(id(leader_filter))
        return original(leader_filter, model, q)

    monkeypatch.setattr(phys, "update_leader_filter", counting)
    out = H.run_physical(_press_script(release_at=True), transmit=False, arm="both", monkeypatch=monkeypatch)
    assert out.error is None, out.error
    used = [f for f in made if f.calls > 0]
    assert len(used) == 2
    # Each leader was fed during the 12-read release window (about six cycles), not only while pressed.
    for f in used:
        assert released_calls.count(id(f)) >= 4
    assert out.of("rejected") == []


def test_dual_app_has_no_taper_in_production():
    text = APP.read_text()
    assert "smooth_lead" not in text
    assert "plan_candidate_smooth" not in text
    assert re.search(r"def new_leader_filter\(settings\)", text)
    assert "leader_filter=st[\"filter\"]" in text


def test_mujoco_sim_filter_is_opt_in():
    from dasl_rb5_sim.validation.dual_sim import DualSimTeleop, SimConfig

    off = DualSimTeleop(SimConfig())
    try:
        assert all(off.leader_filters[s] is None for s in ("left", "right"))
    finally:
        off.close()
    on = DualSimTeleop(SimConfig(leader_filter=True))
    try:
        assert all(on.leader_filters[s] is not None for s in ("left", "right"))
        assert on.leader_filters["left"] is not on.leader_filters["right"]
    finally:
        on.close()

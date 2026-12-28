"""Offline tests for the read-only TCP telemetry check. No controller is contacted."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "verify_cb06_tcp_telemetry.py"
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim._teleop.kinematics import RB5Model, rot_zyx  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("verify_cb06_tcp_telemetry", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = _load()
RNG = np.random.default_rng(7)
TRUE_OFFSET = np.array([12.0, -30.0, 55.0])


def controller_pose(q, offset, tool_rot_deg=(0.0, 0.0, 0.0)):
    """What a controller reporting TCP = flange + R_flange @ offset would send."""
    t = RB5Model(np.zeros(3)).flange(np.asarray(q, float))
    rot = t[:3, :3] @ rot_zyx(*tool_rot_deg)
    xyz = t[:3, 3] + t[:3, :3] @ offset
    from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
    return np.r_[xyz, zyx_from_rot(rot)]


def random_q(n=6):
    return [RNG.uniform(-120, 120, 6) for _ in range(n)]


# --- residual and fit maths -----------------------------------------------------

def test_true_offset_gives_zero_translation_residual():
    s = V.sample_from_packet(random_q(1)[0], controller_pose(random_q(1)[0], TRUE_OFFSET))
    q = random_q(1)[0]
    s = V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET))
    t_res, r_res = V.residuals(s, TRUE_OFFSET)
    assert t_res < 1e-6 and r_res < 1e-6


def test_flange_candidate_residual_equals_offset_length_when_offset_is_true():
    q = random_q(1)[0]
    s = V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET))
    t_res, _ = V.residuals(s, np.zeros(3))
    assert t_res == pytest.approx(np.linalg.norm(TRUE_OFFSET), rel=1e-6)


def test_fit_recovers_offset_from_varied_poses():
    samples = []
    for q in random_q(6):
        samples.append(V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET)))
    offset, sv = V.fit_offset(samples)
    np.testing.assert_allclose(offset, TRUE_OFFSET, atol=1e-6)
    assert sv.min() > 0.3


def test_orientation_residual_is_reported_separately_from_translation():
    q = random_q(1)[0]
    s = V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET, tool_rot_deg=(0, 0, 10)))
    t_res, r_res = V.residuals(s, TRUE_OFFSET)
    assert t_res < 1e-6                      # translation consistent
    assert r_res == pytest.approx(10.0, abs=1e-3)  # rotation offset shows up here only


def test_single_static_pose_is_flagged_as_ill_conditioned():
    q = random_q(1)[0]
    samples = [V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET)) for _ in range(5)]
    report = V.analyze(samples)
    assert report["fit"]["well_conditioned"] is False


def test_analyze_reports_both_candidates():
    samples = [V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET)) for q in random_q(4)]
    report = V.analyze(samples)
    assert set(report["candidates"]) == set(V.CANDIDATES)
    assert report["candidates"]["flange (zero offset)"]["translation_mm_max"] > 1.0


def test_non_finite_sample_rejected():
    q = random_q(1)[0]
    bad = controller_pose(q, TRUE_OFFSET)
    bad[0] = np.nan
    with pytest.raises(ValueError):
        V.sample_from_packet(q, bad)


def test_wrong_shape_rejected():
    with pytest.raises(ValueError):
        V.sample_from_packet(np.zeros(5), np.zeros(6))


# --- end-to-end with a fake CobotData channel ----------------------------------

class FakeCobotData:
    """Data channel stand-in. Only request_data exists, as on the real CobotData."""

    def __init__(self, poses, joints, mode=0):
        self._poses, self._joints = list(poses), list(joints)
        self.requests = 0
        self.mode = mode

    def request_data(self, timeout):
        self.requests += 1
        i = min(self.requests - 1, len(self._joints) - 1)
        sd = SimpleNamespace(
            init_state_info=6,
            real_vs_simulation_mode=self.mode,
            time=float(self.requests),
            jnt_ang=np.asarray(self._joints[i], float),
            tcp_pos=np.asarray(self._poses[i], float),
        )
        return SimpleNamespace(sdata=sd)


def test_read_arm_uses_only_cobotdata_on_port_5001(monkeypatch):
    monkeypatch.setattr(V, "SAMPLES_PER_ARM", 3)
    monkeypatch.setattr(V, "INTERVAL_S", 0.0)
    qs = random_q(3)
    fake = FakeCobotData([controller_pose(q, TRUE_OFFSET) for q in qs], qs)
    with mock.patch("rbpodo.CobotData", return_value=fake) as cd, \
         mock.patch("rbpodo.Cobot", side_effect=AssertionError("Cobot must not be built")) as cob:
        samples, mode = V.read_arm("left", "10.0.2.6")
    cd.assert_called_once_with("10.0.2.6", 5001)
    cob.assert_not_called()
    assert fake.requests == 3
    assert mode == "real"
    assert len(samples) == 3
    np.testing.assert_allclose(V.fit_offset(samples)[0], TRUE_OFFSET, atol=1e-6)


def test_read_arm_pairs_joints_and_tcp_from_the_same_packet(monkeypatch):
    monkeypatch.setattr(V, "SAMPLES_PER_ARM", 2)
    monkeypatch.setattr(V, "INTERVAL_S", 0.0)
    q1, q2 = random_q(2)
    fake = FakeCobotData([controller_pose(q1, TRUE_OFFSET), controller_pose(q2, TRUE_OFFSET)], [q1, q2])
    with mock.patch("rbpodo.CobotData", return_value=fake):
        samples, _ = V.read_arm("right", "10.0.2.7")
    for s, q in zip(samples, [q1, q2]):
        np.testing.assert_allclose(s["q"], q, atol=1e-9)
        assert V.residuals(s, TRUE_OFFSET)[0] < 1e-6


def test_read_arm_rejects_uninitialised_controller(monkeypatch):
    monkeypatch.setattr(V, "SAMPLES_PER_ARM", 1)
    monkeypatch.setattr(V, "INTERVAL_S", 0.0)
    q = random_q(1)[0]
    fake = FakeCobotData([controller_pose(q, TRUE_OFFSET)], [q])
    fake.request_data_orig = fake.request_data

    def bad(timeout):
        pkt = fake.request_data_orig(timeout)
        pkt.sdata.init_state_info = 3
        return pkt

    fake.request_data = bad
    with mock.patch("rbpodo.CobotData", return_value=fake):
        with pytest.raises(ValueError, match="initialization"):
            V.read_arm("left", "10.0.2.6")


# --- static guarantees about the script text ----------------------------------

def _tree():
    return ast.parse(SCRIPT.read_text())


def test_script_never_names_the_command_channel():
    tree = _tree()
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "Cobot" not in names and "Cobot" not in attrs
    consts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
    assert 5000 not in consts


def test_script_calls_no_motion_or_setting_methods():
    tree = _tree()
    called = {
        n.func.attr for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    } | {
        n.func.id for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    banned_prefixes = ("move", "set_", "task_", "eval", "enable", "disable", "end_streaming",
                       "emergency", "send", "flush", "shutdown", "activate", "gripper")
    bad = {c for c in called if c.startswith(banned_prefixes)}
    assert not bad, bad
    # Only the data-channel read is used on the controller.
    assert "request_data" in called
    assert "get_tcp_info" not in called and "get_tfc_info" not in called
    assert "calc_fk_tcp" not in called


def test_script_has_no_transmission_path():
    text = SCRIPT.read_text()
    assert "TRANSMIT" not in text
    assert "send_servo" not in text and "move_servo" not in text


def test_one_pose_fit_is_exact_but_not_evidence():
    q = random_q(1)[0]
    samples = [V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET)) for _ in range(5)]
    report = V.analyze(samples)
    assert report["fit"]["translation_mm_max"] < 1e-6      # always exact for one pose
    assert report["fit"]["distinct_orientations"] == 1
    assert report["fit"]["well_conditioned"] is False


def test_varied_poses_are_counted_as_distinct():
    samples = [V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET)) for q in random_q(5)]
    assert V.distinct_orientations(samples) >= 3


# --- reporting fields -------------------------------------------------------------

def test_describe_mode_follows_rbpodo_stub():
    assert V.describe_mode(0).startswith("Real")
    assert V.describe_mode(1).startswith("Simulation")
    assert V.describe_mode(2).startswith("UNKNOWN")


def test_read_arm_keeps_raw_mode_value_per_sample(monkeypatch):
    monkeypatch.setattr(V, "SAMPLES_PER_ARM", 2)
    monkeypatch.setattr(V, "INTERVAL_S", 0.0)
    qs = random_q(2)
    fake = FakeCobotData([controller_pose(q, TRUE_OFFSET) for q in qs], qs, mode=1)
    with mock.patch("rbpodo.CobotData", return_value=fake):
        samples, _ = V.read_arm("left", "10.0.2.6")
    assert [s["raw_mode"] for s in samples] == [1, 1]


def test_candidate_predictions_match_residual_function():
    q = random_q(1)[0]
    s = V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET))
    preds = V.candidate_predictions(s)
    assert set(preds) == set(V.CANDIDATES)
    for name, offset in V.CANDIDATES.items():
        t_res, r_res = V.residuals(s, offset)
        assert preds[name]["translation_residual_mm"] == pytest.approx(t_res)
        assert preds[name]["orientation_residual_deg"] == pytest.approx(r_res)
        np.testing.assert_allclose(
            preds[name]["pred_xyz"], s["flange_xyz"] + s["flange_rot"] @ offset, atol=1e-9)


def test_printed_report_shows_all_requested_fields(monkeypatch, capsys):
    monkeypatch.setattr(V, "SAMPLES_PER_ARM", 2)
    monkeypatch.setattr(V, "INTERVAL_S", 0.0)
    qs = random_q(2)
    fake = FakeCobotData([controller_pose(q, TRUE_OFFSET) for q in qs], qs, mode=1)
    with mock.patch("rbpodo.CobotData", return_value=fake):
        samples, _ = V.read_arm("left", "10.0.2.6")
    V.print_report("left", "10.0.2.6", samples, V.analyze(samples))
    out = capsys.readouterr().out
    assert "raw real_vs_simulation_mode: [1] -> Simulation" in out
    assert out.count("measured jnt_ang") == 2
    assert out.count("controller tcp_pos xyz") == 2
    assert out.count("controller tcp_pos rxryrz") == 2
    assert out.count("flange-model TCP xyz") == 2
    assert out.count("flange-model TCP zyx") == 2
    for name in V.CANDIDATES:
        assert out.count(f"candidate {name}:") == 2
    assert "exploratory only" in out
    assert "NOT read (no port 5000)" in out


def test_candidate_comparison_field_names_are_stable():
    q = random_q(1)[0]
    s = V.sample_from_packet(q, controller_pose(q, TRUE_OFFSET))
    c = V.candidate_predictions(s)["provisional (0,-187,-40)"]
    assert {"offset_mm", "pred_xyz", "pred_euler",
            "translation_residual_mm", "orientation_residual_deg"} <= set(c)

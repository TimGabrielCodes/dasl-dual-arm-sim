"""Offline tests for the Stage 1 read-only readiness check. No controller is contacted."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "stage1_cb06_readiness.py"
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim._teleop.kinematics import RB5Model, rot_zyx, zyx_from_rot  # noqa: E402
from dasl_rb5_sim._teleop.settings import load_settings  # noqa: E402
from dasl_rb5_sim.hardware.cb06_health import CB06Health  # noqa: E402
from dasl_rb5_sim.paths import REPO  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("stage1_cb06_readiness", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S1 = _load()
SETTINGS, _ = load_settings(REPO / "configs/real.yaml", real=True)
OFFSET = S1.CONFIGURED_OFFSET_MM["left"]
Q = np.array([20.0, -40.0, 60.0, 10.0, 30.0, -70.0])


def good_sample(q=Q, offset=OFFSET, stamp=1.0, mode=0, latency=0.01, health=None, ref=None):
    model = RB5Model(offset)
    p, R = model.tcp(q)
    pose = np.r_[p, zyx_from_rot(R)]
    return {
        "ok": True,
        "latency_s": latency,
        "raw_mode": mode,
        "stamp": stamp,
        "q_meas": np.asarray(q, float),
        "q_ref": np.asarray(q if ref is None else ref, float),
        "tcp_pos": pose,
        "tcp_ref": pose,
        "health": health or CB06Health(state_ok=True, real_mode=mode == 0, tracking_error_deg=0.0),
    }


def stream(n=10, **kw):
    return [good_sample(stamp=float(i + 1), **kw) for i in range(n)]


def checks(rep):
    return {c.name: c for c in rep.checks}


def failed(rep):
    return {c.name for c in rep.checks if not c.passed}


# --- evaluation -----------------------------------------------------------------

def test_clean_samples_pass_every_gate():
    rep = S1.evaluate_arm("left", stream(), OFFSET, SETTINGS)
    assert rep.go, failed(rep)


def test_simulation_mode_fails_the_real_mode_gate():
    rep = S1.evaluate_arm("left", stream(mode=1), OFFSET, SETTINGS)
    assert "controller mode is Real (raw 0)" in failed(rep)


def test_controller_fault_reason_fails_state_gate():
    health = CB06Health(state_ok=False, real_mode=True, tracking_error_deg=0.0, reasons=("collision detection is off",))
    rep = S1.evaluate_arm("left", stream(health=health), OFFSET, SETTINGS)
    assert any("collision detection is off" in c.evidence for c in rep.checks)
    assert not rep.go


def test_stale_repeated_stamps_fail_the_clock_gate():
    samples = stream(n=8)
    for s in samples[1:6]:
        s["stamp"] = samples[0]["stamp"]        # run of 6 repeats; limit is 3
    rep = S1.evaluate_arm("left", samples, OFFSET, SETTINGS)
    assert "controller clock advances; no stale run" in failed(rep)


def test_all_identical_stamps_fail_the_clock_gate():
    samples = stream(n=5)
    for s in samples:
        s["stamp"] = 7.0
    rep = S1.evaluate_arm("left", samples, OFFSET, SETTINGS)
    assert "controller clock advances; no stale run" in failed(rep)


def test_tracking_error_above_limit_fails():
    samples = stream(n=3, ref=Q + np.array([0.0, 0.0, 0.8, 0.0, 0.0, 0.0]))
    rep = S1.evaluate_arm("left", samples, OFFSET, SETTINGS)
    assert "tracking: max |measured - reference| under limit" in failed(rep)


def test_lost_packet_fails_communication_gate():
    samples = stream(n=4) + [{"ok": False, "latency_s": 0.05}]
    rep = S1.evaluate_arm("left", samples, OFFSET, SETTINGS)
    assert "communication: no lost packets" in failed(rep)


def test_slow_response_fails_latency_gate():
    samples = stream(n=3, latency=0.06)
    rep = S1.evaluate_arm("left", samples, OFFSET, SETTINGS)
    assert "communication: latency under limit" in failed(rep)


def test_wrong_offset_fails_kinematics_gate():
    # Controller reports the provisional offset; checking with zero offset must fail.
    samples = stream(offset=OFFSET)
    rep = S1.evaluate_arm("left", samples, np.zeros(3), SETTINGS)
    assert "kinematics: controller TCP vs model FK, translation" in failed(rep)


def test_correct_offset_passes_kinematics_gate():
    rep = S1.evaluate_arm("left", stream(offset=OFFSET), OFFSET, SETTINGS)
    assert "kinematics: controller TCP vs model FK, translation" not in failed(rep)
    assert "kinematics: controller TCP vs model FK, orientation" not in failed(rep)


def test_small_joint_margin_fails_the_stop_threshold_gate():
    q = Q.copy()
    q[4] = 2.0   # J5 near 0 deg singularity; stop threshold is 10 deg
    rep = S1.evaluate_arm("left", stream(q=q), OFFSET, SETTINGS)
    assert "joint, singularity and shoulder margins above stop thresholds" in failed(rep)


def test_no_valid_packets_is_no_go():
    rep = S1.evaluate_arm("left", [{"ok": False, "latency_s": 0.05}], OFFSET, SETTINGS)
    assert not rep.go


def test_stationary_arm_check_detects_motion():
    samples = stream(n=3)
    samples[2]["q_meas"] = samples[2]["q_meas"] + np.array([3.0, 0, 0, 0, 0, 0])
    rep = S1.evaluate_arm("left", samples, OFFSET, SETTINGS)
    assert "arm stationary during read" in failed(rep)


def test_repeat_run_helper():
    assert S1.longest_repeat_run([1, 1, 1, 2, 2, 3]) == 3
    assert S1.longest_repeat_run([]) == 0
    assert S1.longest_repeat_run([5]) == 1


# --- read path ------------------------------------------------------------------

class FakeCobotData:
    def __init__(self, packets):
        self._packets = list(packets)
        self.requests = 0

    def request_data(self, timeout):
        self.requests += 1
        return self._packets.pop(0) if self._packets else None


def _packet(q, stamp=1.0, mode=0):
    sd = SimpleNamespace(
        real_vs_simulation_mode=mode, time=stamp,
        jnt_ang=np.asarray(q, float), jnt_ref=np.asarray(q, float),
        tcp_pos=np.zeros(6), tcp_ref=np.zeros(6),
        init_state_info=6, is_freedrive_mode=0, collision_detect_onoff=1,
        op_stat_collision_occur=0, op_stat_self_collision=0, op_stat_sos_flag=0,
        op_stat_ems_flag=0, op_stat_soft_estop_occur=0, default_speed=0.1, robot_state=1,
    )
    return SimpleNamespace(sdata=sd)


def test_read_samples_uses_only_cobotdata_on_port_5001():
    fake = FakeCobotData([_packet(Q, 1.0), _packet(Q, 2.0), None])
    with mock.patch("rbpodo.CobotData", return_value=fake) as cd, \
         mock.patch("rbpodo.Cobot", side_effect=AssertionError("Cobot must not be built")) as cob:
        out = S1.read_samples("10.0.2.7", 3)
    cd.assert_called_once_with("10.0.2.7", 5001)
    cob.assert_not_called()
    assert fake.requests == 3
    assert [s["ok"] for s in out] == [True, True, False]
    assert out[0]["health"].state_ok


def test_read_samples_reports_simulation_mode_without_raising():
    fake = FakeCobotData([_packet(Q, 1.0, mode=1)])
    with mock.patch("rbpodo.CobotData", return_value=fake):
        out = S1.read_samples("10.0.2.6", 1)
    assert out[0]["raw_mode"] == 1
    assert not out[0]["health"].state_ok


# --- simulated clearance (MuJoCo only) ------------------------------------------

def test_clearance_runs_in_simulation_and_returns_reasons_or_none():
    models = {s: RB5Model(S1.CONFIGURED_OFFSET_MM[s]) for s in ("left", "right")}
    samples = {s: stream(n=2) for s in ("left", "right")}
    stops, clearance = S1.run_clearance(samples, SETTINGS, models)
    assert isinstance(stops, dict)
    assert set(clearance) == {"left", "right"}
    assert all(v is None or isinstance(v, str) for v in clearance.values())


# --- static guarantees about the script ----------------------------------------

def test_script_never_names_the_command_channel_or_motion():
    tree = ast.parse(SCRIPT.read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "Cobot" not in names and "Cobot" not in attrs
    consts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
    assert 5000 not in consts
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    banned = ("move", "set_", "task_", "eval", "enable", "disable", "end_streaming",
              "emergency", "send", "flush", "shutdown", "activate", "get_tcp_info", "get_tfc_info", "calc_fk_tcp")
    # set_state writes MuJoCo qpos only (DualEnvelope.set_state); it is not a controller call.
    assert not {c for c in called if c.startswith(banned) and c != "set_state"}

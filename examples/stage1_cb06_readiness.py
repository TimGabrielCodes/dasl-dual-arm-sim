"""Stage 1 read-only readiness check for both CB06 controllers.

Reads ONLY the data channel (rbpodo.CobotData, port 5001). It never constructs
Cobot, never opens port 5000, and sends no command. The simulated clearance
check runs in MuJoCo only; it never touches a controller.

Prints every prerequisite with its evidence and a GO/NO-GO verdict. Any
prerequisite that fails, or cannot be established, makes the verdict NO-GO.

Run from the repository root:
    .venv/bin/python examples/stage1_cb06_readiness.py
"""

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim._teleop.kinematics import RB5Model, rot_zyx, zyx_from_rot  # noqa: E402
from dasl_rb5_sim._teleop.safety import Watch  # noqa: E402
from dasl_rb5_sim._teleop.settings import load_settings  # noqa: E402
from dasl_rb5_sim.hardware.cb06_health import assess_cb06  # noqa: E402
from dasl_rb5_sim.hardware.tcp_config import VERIFIED_OFFSET_MM  # noqa: E402
from dasl_rb5_sim.paths import REPO  # noqa: E402

DATA_PORT = 5001
ARMS = {"right": "10.0.2.7", "left": "10.0.2.6"}
# Verified per-arm TCP configuration: single source in hardware/tcp_config.py.
CONFIGURED_OFFSET_MM = dict(VERIFIED_OFFSET_MM)
SAMPLES_PER_ARM = 200
TRACKING_TOL_DEG = 0.5          # same limit as the working physical script
LATENCY_LIMIT_S = 0.05          # same limit as telemetry.adapter
ORIENTATION_LIMIT = 0.025       # same criterion as the working physical script


@dataclass
class Check:
    name: str
    passed: bool
    evidence: str


@dataclass
class ArmReport:
    arm: str
    checks: list = field(default_factory=list)

    def add(self, name, passed, evidence):
        self.checks.append(Check(name, bool(passed), evidence))

    @property
    def go(self):
        return all(c.passed for c in self.checks)


def read_samples(ip, n):
    """Read n packets from the data channel. Read-only; port 5001 only."""
    import rbpodo

    data = rbpodo.CobotData(ip, DATA_PORT)
    out = []
    for _ in range(n):
        start = time.monotonic()
        packet = data.request_data(0.05)
        latency = time.monotonic() - start
        if packet is None:
            out.append({"ok": False, "latency_s": latency})
            continue
        sd = packet.sdata
        out.append({
            "ok": True,
            "latency_s": latency,
            "raw_mode": int(sd.real_vs_simulation_mode),
            "stamp": float(sd.time),
            "q_meas": np.asarray(sd.jnt_ang, dtype=float).reshape(-1),
            "q_ref": np.asarray(sd.jnt_ref, dtype=float).reshape(-1),
            "tcp_pos": np.asarray(sd.tcp_pos, dtype=float).reshape(-1),
            "tcp_ref": np.asarray(sd.tcp_ref, dtype=float).reshape(-1),
            "health": assess_cb06(sd, active=False),
        })
    return out


def longest_repeat_run(stamps):
    """Longest run of consecutive identical controller timestamps."""
    best = run = 1
    for a, b in zip(stamps, stamps[1:]):
        run = run + 1 if b == a else 1
        best = max(best, run)
    return best if stamps else 0


def evaluate_arm(arm, samples, offset_mm, settings):
    """Pure evaluation of one arm's samples against the prerequisites."""
    rep = ArmReport(arm)
    good = [s for s in samples if s.get("ok")]
    n = len(samples)

    # Communication health
    lost = n - len(good)
    lat = np.array([s["latency_s"] for s in samples])
    rep.add("communication: no lost packets", lost == 0, f"{lost} of {n} requests returned no packet")
    max_lat = float(lat.max())
    rep.add(
        "communication: latency under limit",
        max_lat <= LATENCY_LIMIT_S,
        f"median {np.median(lat)*1000:.2f} ms, p95 {np.percentile(lat,95)*1000:.2f} ms, "
        f"max {max_lat*1000:.2f} ms (limit {LATENCY_LIMIT_S*1000:.0f} ms)",
    )
    if not good:
        rep.add("controller packets", False, "no valid packets")
        return rep

    # Controller mode and state
    modes = sorted({s["raw_mode"] for s in good})
    rep.add("controller mode is Real (raw 0)", modes == [0], f"raw real_vs_simulation_mode values seen: {modes}")
    reasons = sorted({r for s in good for r in s["health"].reasons})
    rep.add(
        "controller state: init, freedrive, collision detect, faults, speed bar, idle",
        not reasons,
        "no reasons reported" if not reasons else "; ".join(reasons),
    )

    # Controller clock (stale-data guard)
    stamps = [s["stamp"] for s in good]
    run = longest_repeat_run(stamps)
    distinct = len(set(stamps))
    rep.add(
        "controller clock advances; no stale run",
        distinct >= 2 and run <= settings.safety.max_stale_cycles,
        f"{distinct} distinct stamps; longest repeated run {run} (limit {settings.safety.max_stale_cycles})",
    )

    # Measured against reference
    track = max(float(np.max(np.abs(s["q_meas"] - s["q_ref"]))) for s in good)
    rep.add(
        "tracking: max |measured - reference| under limit",
        track <= TRACKING_TOL_DEG,
        f"max {track:.3f} deg (limit {TRACKING_TOL_DEG})",
    )

    q0 = good[0]["q_meas"]
    drift = max(float(np.max(np.abs(s["q_meas"] - q0))) for s in good)
    rep.add("arm stationary during read", drift < 0.5, f"max joint change over reads {drift:.3f} deg")

    # Kinematics and margins
    model = RB5Model(offset_mm)
    watch = Watch(settings.safety)
    fk_pos = []
    fk_rot = []
    stop_reasons = []
    for s in good:
        q = s["q_meas"]
        p, R = model.tcp(q)
        fk_pos.append(float(np.linalg.norm(s["tcp_pos"][:3] - p)))
        fk_rot.append(float(np.linalg.norm(rot_zyx(*s["tcp_pos"][3:]) - R)))
        m = watch.margins(q, model)
        reason = watch.stop_reason(m)
        if reason:
            stop_reasons.append(str(reason))
    fk_pos_max = max(fk_pos)
    fk_rot_max = max(fk_rot)
    rep.add(
        "kinematics: controller TCP vs model FK, translation",
        fk_pos_max <= settings.safety.max_fk_error_mm,
        f"max {fk_pos_max:.3f} mm with offset {np.round(offset_mm, 1).tolist()} (limit {settings.safety.max_fk_error_mm} mm)",
    )
    rep.add(
        "kinematics: controller TCP vs model FK, orientation",
        fk_rot_max <= ORIENTATION_LIMIT,
        f"max rotation-matrix difference {fk_rot_max:.4f} (limit {ORIENTATION_LIMIT})",
    )
    rep.add(
        "joint, singularity and shoulder margins above stop thresholds",
        not stop_reasons,
        "all samples clear" if not stop_reasons else "; ".join(sorted(set(stop_reasons))),
    )
    q_last = good[-1]["q_meas"]
    m_last = watch.margins(q_last, model)
    rep.add(
        "margins at last sample (J5 deg, shoulder mm, J3 deg, joint limit deg)",
        True,
        f"{np.round([float(m_last[0]), float(m_last[1]), float(m_last[2]), float(m_last[3])], 2).tolist()} (informational)",
    )
    return rep


def clearance_reasons(sim, bridge, q_by_side, models, biases, watch):
    """Inter-arm and workstation clearance at the given measured states, in MuJoCo only."""
    from dasl_rb5_sim.safety.dual_envelope import DualEnvelope

    env = DualEnvelope(
        sim=sim, bridge=bridge, models=models, biases=biases, watch=watch,
        home_deg=q_by_side, home_tcp_mm={s: models[s].tcp(q_by_side[s])[0] for s in q_by_side},
        travel_mm=0.0, joint_travel_deg=0.0,  # travel limits are not used by the state checks
    )
    state = env.set_state(q_by_side)
    stops = {s: r for s, r in state.items() if r}
    clearance = {}
    for s in q_by_side:
        try:
            env.gate.validate(s, np.zeros(6))
            clearance[s] = None
        except RuntimeError as exc:
            clearance[s] = str(exc)
    return stops, clearance


def run_clearance(samples_by_arm, settings, models):
    from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
    from dasl_rb5_sim.simulation import Simulation
    from dasl_rb5_sim.hardware.telemetry_bridge import RB5TelemetryBridge

    watch = Watch(settings.safety)
    rig = DASLWorkstation()
    sim = Simulation(workstation=rig, workstation_clearance=0.020)
    bridge = RB5TelemetryBridge(sim)
    q_by_side = {s: samples_by_arm[s][-1]["q_meas"] for s in ("left", "right")}
    biases = {s: np.zeros(3) for s in ("left", "right")}
    return clearance_reasons(sim, bridge, q_by_side, models, biases, watch)


def main():
    settings, _ = load_settings(REPO / "configs/real.yaml", real=True)
    samples = {}
    reports = {}
    for arm in ("right", "left"):
        samples[arm] = read_samples(ARMS[arm], SAMPLES_PER_ARM)
        reports[arm] = evaluate_arm(arm, samples[arm], CONFIGURED_OFFSET_MM[arm], settings)

    models = {s: RB5Model(CONFIGURED_OFFSET_MM[s]) for s in ("left", "right")}
    stops, clearance = run_clearance(samples, settings, models)
    shared = ArmReport("both arms")
    shared.add("simulated stop margins at measured states", not stops,
               "clear" if not stops else "; ".join(f"{k}: {v}" for k, v in stops.items()))
    shared.add("inter-arm and workstation clearance (MuJoCo, measured states)",
               all(v is None for v in clearance.values()),
               "; ".join(f"{k}: {'clear' if v is None else v}" for k, v in clearance.items()))

    for arm in ("right", "left"):
        r = reports[arm]
        print(f"\n=== {arm} arm ({ARMS[arm]}) ===")
        for c in r.checks:
            print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.evidence}")
    print("\n=== shared (simulated only, not physical clearance) ===")
    for c in shared.checks:
        print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.evidence}")

    all_go = all(r.go for r in reports.values()) and shared.go
    print("\nVERDICT:", "GO (Stage 1 telemetry prerequisites only; see Stage 2 and 3)" if all_go else "NO-GO")


if __name__ == "__main__":
    main()

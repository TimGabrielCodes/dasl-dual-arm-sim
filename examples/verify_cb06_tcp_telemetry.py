"""Read-only TCP consistency check for both CB06 controllers.

Uses ONLY the data channel (CobotData, port 5001). It never constructs Cobot,
never opens port 5000, and sends no command of any kind. It reads measured
joint angles through the existing RBPodoTelemetry adapter and the controller's
reported TCP pose (SystemState.tcp_pos) from the same packet.

It compares, for each sample:
  * controller tcp_pos translation with flange FK + R_flange @ candidate offset
  * controller tcp_pos orientation with the flange orientation (rotation offset
    assumed identity; reported separately, never folded into translation)

It also fits a single flange-frame offset to all samples. That fit is an
INFERENCE from telemetry. It does not read the controller's configured TCP and
does not verify it. Controller TCP configuration needs get_tcp_info on port
5000, which this script deliberately does not use.

Run from the repository root:
    .venv/bin/python examples/verify_cb06_tcp_telemetry.py
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dasl_rb5_sim._teleop.kinematics import RB5Model, rot_zyx, zyx_from_rot  # noqa: E402
from dasl_rb5_sim.hardware.rbpodo_telemetry import RBPodoTelemetry  # noqa: E402

ARMS = {"left": "10.0.2.6", "right": "10.0.2.7"}
DATA_PORT = 5001
SAMPLES_PER_ARM = 5
INTERVAL_S = 0.5
# Translation tolerance used for DH-vs-controller agreement in Taeuk's test_core.py.
TRANSLATION_REFERENCE_MM = 2.5
PROVISIONAL_OFFSET_MM = np.array([0.0, -187.0, -40.0])  # Taeuk real.yaml, PROVISIONAL
CANDIDATES = {"flange (zero offset)": np.zeros(3), "provisional (0,-187,-40)": PROVISIONAL_OFFSET_MM}


# rbpodo stub: real_vs_simulation_mode "Simulation mode=1 / Real Robot mode=0".
MODE_LABELS = {0: "Real (rbpodo: Real Robot mode=0)", 1: "Simulation (rbpodo: Simulation mode=1)"}
# Taeuk's docs/decisions.md: in Simulation, jnt_ang stays at the physical arm's pose
# (not independently verified here).


def describe_mode(raw):
    """Human label for a raw real_vs_simulation_mode value."""
    return MODE_LABELS.get(int(raw), f"UNKNOWN raw value {raw}")


class RecordingChannel:
    """Forwards request_data to a CobotData channel and keeps the last packet.

    Lets the telemetry adapter validate a packet while this script reads the
    tcp_pos fields of that same packet.
    """

    def __init__(self, channel):
        self.channel = channel
        self.last = None

    def request_data(self, timeout):
        self.last = self.channel.request_data(timeout)
        return self.last


def open_data_channel(ip):
    """The only controller connection in this script: CobotData on port 5001."""
    import rbpodo

    return rbpodo.CobotData(ip, DATA_PORT)


def rotation_angle_deg(ra, rb):
    """Geodesic angle between two rotation matrices [deg]."""
    cos = np.clip((np.trace(ra.T @ rb) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def sample_from_packet(q_deg, tcp_pos):
    """One paired sample: joint angles [deg] and the controller's TCP pose."""
    q = np.asarray(q_deg, dtype=float).reshape(6)
    pose = np.asarray(tcp_pos, dtype=float).reshape(6)
    if not np.isfinite(q).all() or not np.isfinite(pose).all():
        raise ValueError("non-finite sample")
    model = RB5Model(np.zeros(3))
    t = model.flange(q)
    return {
        "q": q,
        "ctrl_xyz": pose[:3],
        "ctrl_euler": pose[3:].copy(),
        "ctrl_rot": rot_zyx(*pose[3:]),
        "flange_xyz": t[:3, 3].copy(),
        "flange_rot": t[:3, :3].copy(),
    }


def candidate_predictions(sample):
    """Per-candidate predicted TCP position [mm] and orientation (Euler, deg).

    The predicted orientation assumes no rotation offset, i.e. the flange orientation.
    """
    out = {}
    for name, offset in CANDIDATES.items():
        pred_xyz = sample["flange_xyz"] + sample["flange_rot"] @ np.asarray(offset, dtype=float)
        t_res, r_res = residuals(sample, offset)
        out[name] = {
            "offset_mm": np.asarray(offset, dtype=float),
            "pred_xyz": pred_xyz,
            "pred_euler": zyx_from_rot(sample["flange_rot"]),
            "translation_residual_mm": t_res,
            "orientation_residual_deg": r_res,
        }
    return out


def residuals(sample, offset):
    """Translation [mm] and orientation [deg] residuals for one candidate offset."""
    predicted = sample["flange_xyz"] + sample["flange_rot"] @ np.asarray(offset, dtype=float)
    return (
        float(np.linalg.norm(sample["ctrl_xyz"] - predicted)),
        rotation_angle_deg(sample["flange_rot"], sample["ctrl_rot"]),
    )


def fit_offset(samples):
    """Least-squares flange-frame offset: R_i o = ctrl_i - flange_i, stacked over samples.

    Returns (offset_mm, singular_values). Few distinct poses leave the offset
    poorly determined; the singular values show how well it is determined.
    """
    a = np.vstack([s["flange_rot"] for s in samples])
    b = np.concatenate([s["ctrl_xyz"] - s["flange_xyz"] for s in samples])
    offset, *_ = np.linalg.lstsq(a, b, rcond=None)
    return offset, np.linalg.svd(a, compute_uv=False)


def distinct_orientations(samples, min_separation_deg=5.0):
    """Count flange orientations that differ by at least min_separation_deg.

    One pose always fits exactly (3 unknowns, 3 equations), so a fit is only
    evidence when the samples span several orientations.
    """
    kept = []
    for s in samples:
        if all(rotation_angle_deg(s["flange_rot"], k) >= min_separation_deg for k in kept):
            kept.append(s["flange_rot"])
    return len(kept)


def analyze(samples):
    """Summarise residuals per candidate and the inferred fit. Pure function."""
    report = {"candidates": {}}
    for name, offset in CANDIDATES.items():
        pairs = [residuals(s, offset) for s in samples]
        trans = np.array([p[0] for p in pairs])
        rot = np.array([p[1] for p in pairs])
        report["candidates"][name] = {
            "translation_mm_max": float(trans.max()),
            "translation_mm_mean": float(trans.mean()),
            "orientation_deg_max": float(rot.max()),
            "orientation_deg_mean": float(rot.mean()),
        }
    offset, sv = fit_offset(samples)
    fit_residuals = [residuals(s, offset)[0] for s in samples]
    distinct = distinct_orientations(samples)
    report["fit"] = {
        "offset_mm": offset,
        "translation_mm_max": float(max(fit_residuals)),
        "singular_values": sv,
        "distinct_orientations": distinct,
        "well_conditioned": bool(distinct >= 3 and sv.min() > 0.3),
    }
    return report


def read_arm(arm, ip):
    """Read SAMPLES_PER_ARM paired samples for one arm. Read-only."""
    channel = RecordingChannel(open_data_channel(ip))
    telemetry = RBPodoTelemetry(channel, arm=arm)
    samples = []
    for _ in range(SAMPLES_PER_ARM):
        telemetry.read()
        packet = channel.last
        if packet is None:
            raise TimeoutError(f"{arm}: no packet")
        sample = sample_from_packet(telemetry.measured_deg, packet.sdata.tcp_pos)
        sample["raw_mode"] = int(packet.sdata.real_vs_simulation_mode)
        samples.append(sample)
        time.sleep(INTERVAL_S)
    return samples, telemetry.controller_mode


def _fmt(v):
    return "[" + " ".join(f"{x:9.3f}" for x in np.asarray(v, dtype=float).reshape(-1)) + "]"


def print_sample(index, count, sample):
    print(f"  sample {index}/{count}")
    print(f"    measured jnt_ang [deg]        {_fmt(sample['q'])}")
    print(f"    controller tcp_pos xyz [mm]   {_fmt(sample['ctrl_xyz'])}")
    print(f"    controller tcp_pos rxryrz[deg]{_fmt(sample['ctrl_euler'])}")
    print(f"    flange-model TCP xyz [mm]     {_fmt(sample['flange_xyz'])}")
    print(f"    flange-model TCP zyx [deg]    {_fmt(zyx_from_rot(sample['flange_rot']))}")
    for name, c in candidate_predictions(sample).items():
        print(f"    candidate {name}:")
        print(f"      predicted xyz [mm]          {_fmt(c['pred_xyz'])}")
        print(f"      translation residual [mm]   {c['translation_residual_mm']:9.3f}")
        print(f"      orientation residual [deg]  {c['orientation_residual_deg']:9.3f}")


def print_report(arm, ip, samples, report):
    modes = sorted({s["raw_mode"] for s in samples})
    print(f"\n=== {arm} arm ({ip}) ===")
    print(f"  raw real_vs_simulation_mode: {modes} -> {', '.join(describe_mode(m) for m in modes)}")
    print("  INFERRED from telemetry only. Controller TCP configuration NOT read (no port 5000).")
    for i, sample in enumerate(samples, 1):
        print_sample(i, len(samples), sample)
    print("  summary (max over samples):")
    for name, c in report["candidates"].items():
        print(
            f"    {name:28s} translation max {c['translation_mm_max']:8.3f} mm"
            f" (mean {c['translation_mm_mean']:8.3f})"
            f" | orientation max {c['orientation_deg_max']:8.3f} deg"
        )
    fit = report["fit"]
    print(
        f"    fitted offset {np.round(fit['offset_mm'], 2)} mm (exploratory only)"
        f" | fit translation max {fit['translation_mm_max']:.3f} mm"
        f" | singular values {np.round(fit['singular_values'], 3)}"
    )
    print(f"    distinct flange orientations: {fit['distinct_orientations']}")
    if not fit["well_conditioned"]:
        print("    WARNING: fewer than 3 distinct orientations; the fit is not evidence of the offset.")
    within = report["candidates"]["flange (zero offset)"]["translation_mm_max"] <= TRANSLATION_REFERENCE_MM
    print(f"    zero-offset agreement within {TRANSLATION_REFERENCE_MM} mm: {within}")


def main():
    for arm, ip in ARMS.items():
        samples, _ = read_arm(arm, ip)
        print_report(arm, ip, samples, analyze(samples))


if __name__ == "__main__":
    main()

"""Leader sessions: generation, saving, loading and replay.

A session is a list of frames. Each frame holds seven leader joint angles
(radians) and one raw handle word per side, plus the simulated time.
Replaying a saved session through DualSimTeleop must give the same decisions
every time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
PRESSED = 256  # clutch bit in the raw handle word (teleop/leader.py)


def _frame(t, angles, raw):
    return {
        "t": round(float(t), 4),
        "leader": {
            s: None if angles[s] is None else [round(float(v), 9) for v in angles[s]]
            for s in SIDES
        },
        "raw": {s: int(raw[s]) for s in SIDES},
    }


def synthetic_session(home_rad, dt=0.02):
    """Deterministic bimanual session around the leader home pose.

    Phases (seconds): 0.0-0.4 both released; 0.4-1.6 left presses and moves
    joint 4 by a bounded sine; 1.6-2.0 both released; 2.0-3.2 right presses and
    moves joint 4; 3.2-3.6 released; 3.6-4.4 both pressed (policy test).
    """
    frames = []
    steps = int(round(4.4 / dt))
    for k in range(steps + 1):
        t = k * dt
        angles = {s: np.asarray(home_rad[s], dtype=float).copy() for s in SIDES}
        raw = {s: 0 for s in SIDES}

        if 0.4 <= t < 1.6:
            phase = (t - 0.4) / 1.2
            angles["left"][3] += np.deg2rad(4.0) * np.sin(np.pi * phase)
            raw["left"] = PRESSED
        if 2.0 <= t < 3.2:
            phase = (t - 2.0) / 1.2
            angles["right"][3] -= np.deg2rad(4.0) * np.sin(np.pi * phase)
            raw["right"] = PRESSED
        if 3.6 <= t < 4.4:
            raw["left"] = PRESSED
            raw["right"] = PRESSED
            angles["left"][3] += np.deg2rad(1.0) * np.sin(np.pi * (t - 3.6) / 0.8)
            angles["right"][3] -= np.deg2rad(1.0) * np.sin(np.pi * (t - 3.6) / 0.8)

        frames.append(_frame(t, angles, raw))
    return frames


def save_session(frames, path, *, meta=None):
    payload = {"format": "dasl-leader-session-v1", "meta": meta or {}, "frames": frames}
    Path(path).write_text(json.dumps(payload, indent=1) + "\n")


def load_session(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("format") != "dasl-leader-session-v1":
        raise ValueError("unknown session format")
    return payload["frames"]


def replay(harness, frames):
    """Feed frames through a DualSimTeleop. Returns the list of CycleRecords."""
    records = []
    for f in frames:
        leader = {
            s: None if f["leader"][s] is None else np.asarray(f["leader"][s], dtype=float)
            for s in SIDES
        }
        raw = {s: f["raw"][s] for s in SIDES}
        records.append(harness.step(leader, raw))
    return records


def summarize(harness, records):
    """Compact, exactly comparable summary of a replay (used as a regression snapshot)."""
    counts = {}
    for r in records:
        key = f"{r.selected}|{r.accepted}|{r.reasons[0] if r.reasons else ''}"
        counts[key] = counts.get(key, 0) + 1
    accepted = [r for r in records if r.accepted]
    final = harness.measured_state()
    return {
        "cycles": len(records),
        "accepted": len(accepted),
        "decision_counts": dict(sorted(counts.items())),
        "final_joints_deg": {s: [round(float(v), 9) for v in final[s]] for s in SIDES},
        "final_requested_mm": {
            s: [round(float(v), 6) for v in next(r.requested for r in reversed(accepted) if r.selected == s)]
            if any(r.selected == s and r.accepted for r in accepted) else None
            for s in SIDES
        } if accepted else {},
        "max_tracking_error_mm": round(max((r.tracking_error_mm for r in accepted), default=0.0), 9),
    }

"""Offline kinematic playback of Taeuk Sun's RB5 lunchbox demonstrations.
Source: https://huggingface.co/datasets/sunuk000/rb5-lunchbox-packing
CC BY 4.0. Extract measured states and commands without camera streams.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = "sunuk000/rb5-lunchbox-packing"
OUT = Path(__file__).resolve().parents[1] / "outputs"


def load_episode(root, episode):
    """Collect every matching row, including episodes crossing file boundaries."""
    import pyarrow.dataset as ds

    info = json.loads((root / "meta/info.json").read_text())
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid recording rate")
    table = (
        ds.dataset(str(root / "data"), format="parquet")
        .to_table(
            columns=["frame_index", "observation.state", "action"],
            filter=ds.field("episode_index") == episode,
        )
        .sort_by([("frame_index", "ascending")])
    )
    frames = np.asarray(table["frame_index"].to_pylist())
    state = np.asarray(table["observation.state"].to_pylist(), dtype=float)
    action = np.asarray(table["action"].to_pylist(), dtype=float)
    validate(frames, state, action)
    return state, action, fps


def validate(frames, state, action):
    """Reject missing frames, duplicate indices and malformed recordings."""
    n = len(frames)
    if n < 2 or not np.array_equal(frames, np.arange(n)):
        raise ValueError("Episode missing, too short, or frame indices discontinuous")
    if state.shape != (n, 7) or action.shape != (n, 4):
        raise ValueError(f"Unexpected shapes {state.shape}, {action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Nonfinite recording values")


def replay(state, fps):
    """Display encoder angles on one RB5, with no device or controller connection."""
    import mujoco as mj
    import mujoco.viewer
    from rb5_model import load_rb5

    model, data = load_rb5()
    names = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")
    joints = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name) for name in names]
    if min(joints) < 0:
        raise ValueError("Missing RB5 joints")
    ids = model.jnt_qposadr[joints]
    q = np.deg2rad(state[:, :6])
    for col, joint in enumerate(joints):
        low, high = model.jnt_range[joint]
        bad = np.flatnonzero((q[:, col] < low) | (q[:, col] > high))
        if model.jnt_limited[joint] and bad.size:
            raise ValueError(f"{names[col]} outside model limits at frame {bad[0]}")

    data.qpos[ids] = q[0]
    mj.mj_forward(model, data)
    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=True, show_right_ui=True
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, -0.24, 0.36]
            viewer.cam.distance = 1.55
            viewer.cam.azimuth = 155
            viewer.cam.elevation = -18

        # Play once and hold the last pose. Never jump back to frame zero.
        start = time.monotonic()
        for i, pose in enumerate(q):
            if not viewer.is_running():
                return
            with viewer.lock():
                data.qpos[ids] = pose
                data.time = i / fps
                mj.mj_forward(model, data)
            viewer.sync()
            time.sleep(max(0, start + (i + 1) / fps - time.monotonic()))
        print("Replay complete. Close the viewer to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=65)
    parser.add_argument("--root", type=Path, help="Local LeRobot dataset directory")
    parser.add_argument("--inspect", action="store_true", help="Skip viewer")
    args = parser.parse_args()
    root = args.root
    if root is None:
        from huggingface_hub import snapshot_download

        # Only fetch metadata and tabular data. Avoid the three video streams.
        root = Path(
            snapshot_download(
                repo_id=REPO,
                repo_type="dataset",
                allow_patterns=[
                    "meta/info.json",
                    "data/*.parquet",
                    "data/**/*.parquet",
                ],
            )
        )
    state, action, fps = load_episode(root, args.episode)
    OUT.mkdir(exist_ok=True)
    output = OUT / f"taeuk_episode_{args.episode:03d}.npz"
    np.savez_compressed(
        output,
        joints_deg=state[:, :6],
        gripper=state[:, 6],
        action=action,
        fps=fps,
        episode=args.episode,
        source=str(root),
    )
    print(f"Episode {args.episode} | {len(state)} frames | {fps:g} Hz")
    print("Joint travel ranges (deg)", np.ptp(state[:, :6], axis=0).round(2))
    print("Gripper range", state[:, 6].min(), state[:, 6].max())
    print("Saved", output)
    print("Hardware commands NONE")
    if not args.inspect:
        replay(state, fps)


if __name__ == "__main__":
    main()

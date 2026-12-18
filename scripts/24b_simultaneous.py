"""DASL 24B | 1 m side-by-side, simultaneous start.  Two independent single-arm recordings in one MuJoCo scene.

Taeuk Sun, RB5 lunchbox packing, CC BY 4.0
https://huggingface.co/datasets/sunuk000/rb5-lunchbox-packing
Encoder replay only. No network, robot controller or physics stepping.
"""

import argparse
import csv
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml
from rb5_model import MODEL_PATH

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CONFIG = ROOT.parent / "rb5-lunchbox-packing/configs/sim.yaml"
NAMES = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")
FPS = 30
THRESHOLD = 50.0


def scene(mm, axis):
    """Attach each complete model, including its fixed mounting geometry."""
    spec = mj.MjSpec.from_string("""
    <mujoco model="DASL | RB5 episodes 65 and 66">
      <visual><global offwidth="1280" offheight="720"/>
        <quality offsamples="2" shadowsize="2048"/></visual>
      <asset>
        <texture name="tiles" type="2d" builtin="checker" width="256" height="256"
                 rgb1=".74 .78 .81" rgb2=".86 .88 .90"/>
        <material name="mat" texture="tiles" texrepeat="2 2" texuniform="true"
                  reflectance="0"/>
      </asset>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 -.002" size="0 0 .05"
              material="mat" contype="0" conaffinity="0"/>
        <light pos="1 -1 3" dir="-.3 .3 -1" diffuse=".35 .35 .35"/>
      </worldbody>
    </mujoco>""")
    children = []
    for side, sign in (("left", -1), ("right", 1)):
        child = mj.MjSpec.from_file(str(MODEL_PATH))
        children.append(child)
        # Give the originally unnamed base an unambiguous label before attachment.
        if len(child.worldbody.geoms) != 1:
            raise ValueError("Expected one fixed mounting geom per RB5")
        child.worldbody.geoms[0].name = "mount"
        # Keep the original orientation. Only translate the mounting points.
        pos = [0.0, 0.0, 0.0]
        pos["xy".index(axis)] = sign * mm / 2000
        frame = spec.worldbody.add_frame(pos=pos)
        spec.attach(child, prefix=side + "_", suffix="", frame=frame)
    model = spec.compile()
    if (model.njnt, model.nq, model.ngeom) != (12, 12, 15):
        raise ValueError("Unexpected scene structure")
    model.vis.headlight.ambient[:] = 0.46
    model.vis.headlight.diffuse[:] = 0.55
    parts = []
    labels = {}
    for side in ("left", "right"):
        mount = side + "_mount"
        group = [model.geom(mount).id]
        labels[group[0]] = mount
        for i in range(1, 7):
            name = f"{side}_link{i}"
            (g,) = np.flatnonzero(model.geom_bodyid == model.body(name).id)
            group.append(int(g))
            labels[g] = name
        # Match Script 23C by link number, independent of scene geom ordering.
        for i, g in enumerate(group):
            model.geom_rgba[g, :3] = (
                [0.18, 0.66, 0.74] if i in (0, 1, 4, 6) else [0.84, 0.89, 0.94]
            )
        parts.append(group)
    return model, parts, labels


def recording(model, side, ep):
    """Validate both limit sources and retain the continuous encoder values."""
    with np.load(OUT / f"taeuk_episode_{ep:03d}.npz", allow_pickle=False) as z:
        q = z["joints_deg"].astype(float)
        if z["episode"].item() != ep or z["fps"].item() != FPS:
            raise ValueError("Wrong episode or rate")
    if q.shape != ({65: 1714, 66: 1965}[ep], 6) or not np.isfinite(q).all():
        raise ValueError(f"Invalid episode {ep}")
    limits = np.array(yaml.safe_load(CONFIG.read_text())["safety"]["joint_limit_deg"])
    if limits.shape != (6,) or not np.all(np.abs(q) <= limits):
        raise ValueError("Outside Taeuk's configured ranges")
    joints = [model.joint(side + "_" + n).id for n in NAMES]
    rad = np.deg2rad(q)
    for k, j in enumerate(joints):
        lo, hi = model.jnt_range[j]
        bad = np.flatnonzero((rad[:, k] < lo) | (rad[:, k] > hi))
        if model.jnt_limited[j] and len(bad):
            # Preserve only the previously audited offline exception.
            if not (
                ep == 65
                and k == 5
                and np.array_equal(bad, np.arange(152, 371))
                and q[:, k].min() >= -180.156
                and rad[:, k].max() <= hi
                and np.abs(np.diff(q[:, k])).max() < 0.22
            ):
                raise ValueError(f"Unexpected {side} {NAMES[k]} limit at {bad[0]}")
            print("WARNING: Episode 65 wrist3 outside MJCF at frames 152-370.")
    print(f"{side}: episode {ep}, {len(q)} frames, {len(q) / FPS:.2f} seconds")
    return model.jnt_qposadr[joints], rad


def prepare(mm, delay, axis="y"):
    """Hold the first pose before each start and the last pose after each end."""
    m, parts, labels = scene(mm, axis)
    a, left = recording(m, "left", 65)
    b, right = recording(m, "right", 66)
    ticks = np.arange(max(len(left), delay + len(right)))
    li = ticks.clip(max=len(left) - 1)
    ri = (ticks - delay).clip(0, len(right) - 1)
    poses = np.empty((len(ticks), m.nq))
    poses[:, a], poses[:, b] = left[li], right[ri]
    L, R = parts
    pairs = [(x, y) for x in L[1:] for y in R[1:]]
    pairs += [(L[0], y) for y in R[1:]] + [(x, R[0]) for x in L[1:]]
    report = OUT / f"clearance_{axis}_{mm}mm_delay{delay}.csv"
    d = mj.MjData(m)
    worst = [float("inf")] * 2
    count = 0
    with report.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "time_s",
                "left_frame",
                "right_frame",
                "arm_mm",
                "arm_pair",
                "opposite_base_mm",
                "base_pair",
                "below_50mm",
            ]
        )
        for i, q in enumerate(poses):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            dist = (
                np.array([mj.mj_geomDistance(m, d, x, y, 10.0, None) for x, y in pairs])
                * 1000
            )
            if not np.isfinite(dist).all():
                raise ValueError(f"Invalid distance at {i}")
            row = [i, i / FPS, li[i], ri[i]]
            for k, idx in enumerate((dist[:36].argmin(), 36 + dist[36:].argmin())):
                x, y = pairs[idx]
                row.extend([dist[idx], labels[x] + "/" + labels[y]])
                if dist[idx] < worst[k]:
                    worst[k] = dist[idx]
                    if k == 0:
                        arm = (i, row[-1])
                    else:
                        base = (i, row[-1])
            failed = bool(dist.min() < THRESHOLD)
            count += failed
            writer.writerow(row + [int(failed)])
    print(f"{mm} mm | {len(poses)} samples | {count} below {THRESHOLD:g} mm")
    for label, value, (frame, pair) in zip(
        ("Arm", "Opposite base"), worst, (arm, base)
    ):
        print(f"{label}: {value:.3f} mm at frame {frame} ({frame / FPS:.2f}s), {pair}")
    print("Report", report)
    if count:
        raise SystemExit("Sampled clearance failed. Viewer withheld.")
    return m, poses


def camera(cam):
    cam.lookat[:] = [0, -0.26, 0.29]
    cam.distance = 1.94
    cam.azimuth = 198
    cam.elevation = -26


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=["x", "y"], default="x", help="Mounting axis")
    parser.add_argument("--spacing", type=int, default=1000, help="Base spacing in mm")
    parser.add_argument(
        "--delay", type=int, default=0, help="Right start delay in frames"
    )
    parser.add_argument("--check", action="store_true", help="Report only")
    args = parser.parse_args()
    if args.spacing <= 0 or not 0 <= args.delay <= 3000:
        parser.error("Use positive spacing and a delay of 0 to 3000 frames")
    print("Offline kinematic replay | Hardware commands NONE")
    model, poses = prepare(args.spacing, args.delay, args.axis)
    if args.check:
        return
    import mujoco.viewer

    data = mj.MjData(model)
    data.qpos[:] = poses[0]
    mj.mj_forward(model, data)
    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=True, show_right_ui=True
    ) as viewer:
        with viewer.lock():
            camera(viewer.cam)
            if args.axis == "x":
                viewer.cam.azimuth = 90
                viewer.cam.distance = 2.25
        viewer.sync()
        start = time.monotonic() + 1
        for i, q in enumerate(poses):
            time.sleep(max(0, start + i / FPS - time.monotonic()))
            if not viewer.is_running():
                return
            with viewer.lock():
                data.time = i / FPS
                data.qpos[:] = q
                mj.mj_forward(model, data)
            viewer.sync()
        print("Replay complete. Close the window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)


if __name__ == "__main__":
    main()

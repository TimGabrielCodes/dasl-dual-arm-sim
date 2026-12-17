"""DASL checkerboard lab viewer.

Reuses Script 03's validated dual-RB5 model.
Adds 3D visual floor tiles to the MuJoCo viewer.
Left J1 oscillates. No hardware commands.
"""

import importlib.util
import sys
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

spec = importlib.util.spec_from_file_location(
    "scene03",
    ROOT / "scripts/03_dual_arm_replay.py",
)
scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene)

model, data = scene.create_scene()

# Move both arms and their original mounting bases.
left_root = mj.mj_name2id(
    model, mj.mjtObj.mjOBJ_BODY, "left_link1"
)
right_root = mj.mj_name2id(
    model, mj.mjtObj.mjOBJ_BODY, "right_link1"
)

assert left_root >= 0 and right_root >= 0
assert model.ngeom == 14

for root, base_geom, target_y in (
    (left_root, 0, -0.350),
    (right_root, 1, 0.350),
):
    shift = target_y - float(model.body_pos[root, 1])
    model.body_pos[root, 1] += shift
    model.geom_pos[base_geom, 1] += shift

left_ids = scene.get_joint_indices(model, "left_")
right_ids = scene.get_joint_indices(model, "right_")

ready = np.deg2rad(
    [84.898, 1.808, -116.764, 24.718, -90.463, -175.743]
)

data.qpos[:] = model.qpos0
data.qpos[left_ids] = ready
data.qpos[right_ids] = ready

mj.mj_forward(model, data)


def add_checkerboard(viewer):
    """Create visual-only floor tiles in the viewer scene."""

    tiles_per_side = 12
    tile_size = 0.25
    count = tiles_per_side ** 2

    if count > viewer.user_scn.maxgeom:
        raise RuntimeError(
            "Not enough viewer geometry slots for the floor."
        )

    viewer.user_scn.ngeom = count

    for ix in range(tiles_per_side):
        for iy in range(tiles_per_side):
            index = ix * tiles_per_side + iy

            x = (ix - tiles_per_side / 2 + 0.5) * tile_size
            y = (iy - tiles_per_side / 2 + 0.5) * tile_size

            light = (ix + iy) % 2 == 0

            color = np.array(
                [0.75, 0.79, 0.84, 1.0]
                if light else
                [0.43, 0.49, 0.56, 1.0],
                dtype=np.float32,
            )

            mj.mjv_initGeom(
                viewer.user_scn.geoms[index],
                mj.mjtGeom.mjGEOM_BOX,
                np.array([
                    tile_size / 2,
                    tile_size / 2,
                    0.01,
                ]),
                np.array([x, y, -0.04]),
                np.eye(3).reshape(-1),
                color,
            )

    print(f"Checkerboard floor: {count} tiles")


print("\n===== DASL LAB VIEWER =====")
print("700 mm mounting separation")
print("Left J1 oscillation: +/-30 degrees")
print("Right arm: stationary")
print("Visual checkerboard floor enabled")
print("Hardware commands: NONE\n")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.opt.flags[
        mj.mjtVisFlag.mjVIS_CONTACTPOINT
    ] = False

    viewer.opt.flags[
        mj.mjtVisFlag.mjVIS_CONTACTFORCE
    ] = False

    viewer.cam.lookat[:] = [0.0, 0.0, 0.4]
    viewer.cam.distance = 2.2
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -30

    add_checkerboard(viewer)

    start = time.monotonic()

    while viewer.is_running():
        elapsed = time.monotonic() - start

        angle = np.deg2rad(30) * np.sin(
            2 * np.pi * elapsed / 6.0
        )

        data.qpos[left_ids[0]] = ready[0] + angle

        mj.mj_forward(model, data)
        viewer.sync()

        time.sleep(0.02)

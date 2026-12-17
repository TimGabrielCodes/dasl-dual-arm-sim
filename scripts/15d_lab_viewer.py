"""DASL dual-RB5 visual diagnostic with checkerboard floor.

Left J1 oscillates; right arm stays stationary.
Visual-only floor. No hardware commands.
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
    "scene03", ROOT / "scripts/03_dual_arm_replay.py"
)
scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene)

model, data = scene.create_scene()

# Position the arms and their mounting bases at 700 mm.
left_root = mj.mj_name2id(
    model, mj.mjtObj.mjOBJ_BODY, "left_link1"
)
right_root = mj.mj_name2id(
    model, mj.mjtObj.mjOBJ_BODY, "right_link1"
)

assert left_root >= 0 and right_root >= 0
assert model.ngeom == 14
assert int(model.geom_bodyid[0]) == 0
assert int(model.geom_bodyid[1]) == 0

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

# Visual-only checkerboard floor rendered by the viewer.
# It is NOT part of the collision model.
floor_texture = mj.MjvTexture if False else None

print("\n===== DASL VISIBLE MOTION TEST =====")
print("Left J1: +/-30 degrees, 6-second cycle")
print("Right arm: stationary")
print("Floor: viewer visualization")
print("Hardware commands: NONE")
print("Close the viewer to exit.\n")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = False

    viewer.cam.lookat[:] = [0.0, 0.0, 0.45]
    viewer.cam.distance = 2.5
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -25

    # Brighter viewer background and floor grid.
    viewer.opt.flags[mj.mjtVisFlag.mjVIS_STATIC] = True

    # Camera settings.
    viewer.cam.lookat[:] = [0.0, 0.0, 0.45]
    viewer.cam.distance = 1.8
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -25

    start = time.monotonic()

    while viewer.is_running():
        elapsed = time.monotonic() - start

        angle = np.deg2rad(30.0) * np.sin(
            2.0 * np.pi * elapsed / 6.0
        )

        data.qpos[left_ids[0]] = ready[0] + angle

        mj.mj_forward(model, data)
        viewer.sync()
        time.sleep(0.02)

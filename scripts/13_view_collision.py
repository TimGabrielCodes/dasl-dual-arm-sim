"""Visualize dual RB5 collision geometry at 700 mm spacing."""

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

# Experimental 700 mm mounting separation.
left_root = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "left_link1")
right_root = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_link1")

# Move each robot and its world-mounted base together.
# Preserve the original 1.6 mm base-to-arm Y offset.
left_shift = -0.35 - model.body_pos[left_root, 1]
right_shift = 0.35 - model.body_pos[right_root, 1]

model.body_pos[left_root, 1] += left_shift
model.body_pos[right_root, 1] += right_shift

# World geoms 0 and 1 are the mounting bases.
model.geom_pos[0, 1] += left_shift
model.geom_pos[1, 1] += right_shift

# Taeuk's ready pose.
ready = np.deg2rad(
    [
        84.898,
        1.808,
        -116.764,
        24.718,
        -90.463,
        -175.743,
    ]
)

left_ids = scene.get_joint_indices(model, "left_")
right_ids = scene.get_joint_indices(model, "right_")

data.qpos[:] = model.qpos0
data.qpos[left_ids] = ready
data.qpos[right_ids] = ready

mj.mj_forward(model, data)

print("\n===== DASL COLLISION VIEWER =====")
print("Mounting separation: 700 mm")
print("Pose: Taeuk's ready pose")
print("Press ESC or close the viewer to exit.")
print("================================\n")

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Display collision/contact information.
    viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    viewer.opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = False

    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)

print("MuJoCo viewer closed.")

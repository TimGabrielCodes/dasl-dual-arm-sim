"""DASL: Test dual RB5 mounting at 700 mm separation.

Simulation only. Does not modify the original MJCF.
"""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load_script(filename, name):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scene = load_script("03_dual_arm_replay.py", "scene03")
collision = load_script("09_collision_monitor.py", "collision09")

model, data = scene.create_scene()

# Original mounting separation: 1200 mm
# Experimental mounting separation: 700 mm
#
# The RB5 root body already includes a local Z offset.
# Preserve that offset while moving the arms along Y.

left_root = mj.mj_name2id(
    model, mj.mjtObj.mjOBJ_BODY, "left_link1"
)
right_root = mj.mj_name2id(
    model, mj.mjtObj.mjOBJ_BODY, "right_link1"
)

assert left_root >= 0 and right_root >= 0

original_left = model.body_pos[left_root].copy()
original_right = model.body_pos[right_root].copy()

model.body_pos[left_root, 1] = -0.350
model.body_pos[right_root, 1] = +0.350

# Start with Taeuk's validated ready pose.
ready_deg = np.array(
    [84.898, 1.808, -116.764, 24.718, -90.463, -175.743]
)
ready_rad = np.deg2rad(ready_deg)

left_ids = scene.get_joint_indices(model, "left_")
right_ids = scene.get_joint_indices(model, "right_")

data.qpos[:] = model.qpos0
data.qpos[left_ids] = ready_rad
data.qpos[right_ids] = ready_rad

mj.mj_forward(model, data)

contacts, distances = collision.check_collisions(model, data)

print("\n===== DASL 700 MM SPACING TEST =====")
print("Original left position:", original_left)
print("Original right position:", original_right)

print("\nExperimental root positions:")
print("Left:", model.body_pos[left_root])
print("Right:", model.body_pos[right_root])

print("\nCenter separation (mm):", abs(
    model.body_pos[right_root, 1]
    - model.body_pos[left_root, 1]
) * 1000)

print("Inter-arm contacts:", len(contacts))

if distances:
    distance, a, b = distances[0]
    print("Minimum clearance (mm):", round(distance * 1000, 3))
    print("Closest pair:", a, "/", b)

print("\nHardware commands: NONE")
print("==================================\n")

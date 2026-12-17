"""DASL RB5 kinematic replay using Taeuk's teleoperation code."""

from pathlib import Path
import sys
import time

import mujoco as mj
import mujoco.viewer
import numpy as np


DEV = Path(__file__).resolve().parents[2]
REPO = DEV / "rb5-lunchbox-packing"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from test_loop import ARM, OFFSET, run
from teleop.settings import load_settings
from teleop.kinematics import RB5Model, D6


# Load Taeuk's existing simulation settings.
settings, _ = load_settings(REPO / "configs/sim.yaml")

# Generate a scripted 100 mm vertical leader movement.
steps = ARM + [(1, [0, 0, z], 0) for z in range(1, 101)]

steps += [steps[-1]] * 20

# Execute Taeuk's original teleoperation loop.
loop, _, _, column, stop = run(
    steps,
    s=settings,
    q0=settings.ready_pose.joints_deg,
)

if stop != "script end" or len(loop.rows) != len(steps):
    raise RuntimeError(stop)

# Extract the six joint trajectories.
trajectory = np.column_stack([column(f"jnt_ref_{i}") for i in range(6)])

# Save the generated joint trajectory for reusable validation -Tim
output = Path(__file__).resolve().parents[1] / "outputs"
output.mkdir(exist_ok=True)

np.save(output / "rb5_trajectory.npy", trajectory)

print(f"Trajectory saved: {output / 'rb5_trajectory.npy'}")

reference = RB5Model(OFFSET)

# Load Rainbow Robotics' official MuJoCo model.
folder = (
    DEV / "rbpodo_ros2" / "rbpodo_description" / "meshes" / "rb5_850e" / "collision"
)

spec = mj.MjSpec.from_file(str(folder / "rb5_850e.xml"))

# Display the tool center point.
spec.body("link6").add_site(
    name="tip",
    size=[0.016, 0, 0],
    pos=(np.array(OFFSET) - [0, D6, 0]) / 1000,
    rgba=[1, 0.6, 0.1, 1],
)

model = spec.compile()
data = mj.MjData(model)

# Visualization colors.
model.geom_rgba[:, :3] = [0.84, 0.89, 0.94]

model.geom_rgba[[0, 1, 4, 6], :3] = [0.18, 0.66, 0.74]

model.vis.headlight.ambient[:] = 0.52


def show_pose(angles):
    """Display joint angles and return TCP position in mm."""

    data.qpos[:] = np.radians(angles)

    mj.mj_forward(model, data)

    return data.site("tip").xpos.copy() * 1000


# Compare MuJoCo against Taeuk's implementation.
xyz = np.array([show_pose(angles) for angles in trajectory])

expected = np.array([reference.tcp(angles)[0] for angles in trajectory])

np.testing.assert_allclose(
    xyz,
    expected,
    atol=1e-6,
    rtol=0,
)

np.testing.assert_allclose(
    xyz[-1] - xyz[0],
    [0, 0, 100],
    atol=0.05,
)

print("===== DASL RB5 REPLAY =====")
print("Frames:", len(trajectory))
print("Initial TCP:", xyz[0].round(3))
print("Final TCP:", xyz[-1].round(3))
print(f"Lift: {xyz[-1, 2] - xyz[0, 2]:.3f} mm")
print("Kinematics: PASSED")
print("Opening MuJoCo viewer...")
print("===========================")

show_pose(trajectory[0])

# Replay the trajectory continuously.
with mujoco.viewer.launch_passive(
    model,
    data,
    show_left_ui=False,
    show_right_ui=False,
) as viewer:
    with viewer.lock():
        viewer.cam.lookat[:] = [0, -0.24, 0.36]
        viewer.cam.distance = 1.24
        viewer.cam.azimuth = 155
        viewer.cam.elevation = -18

    playback = np.vstack(
        (
            trajectory,
            trajectory[::-1],
        )
    )

    while viewer.is_running():
        for angles in playback:
            if not viewer.is_running():
                break

            with viewer.lock():
                show_pose(angles)

            viewer.sync()

            time.sleep(settings.servo.period_s)

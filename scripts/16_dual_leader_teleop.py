"""DASL Script 16: Offline dual-leader teleoperation in MuJoCo.

Two virtual leaders, two independent RB5 followers.
Reuses Taeuk's Mapper and TargetFollower.
Collision-monitored, visual-only floor. No hardware commands.
"""

import importlib.util
import sys
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TAEUK = ROOT.parent / "rb5-lunchbox-packing"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TAEUK))

from teleop.mapping import Mapper


FRAMES = 240
DT = 0.02
CLEARANCE_MM = 50.0


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / filename
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add_floor(viewer):
    """Visual-only checkerboard, independent of collision model."""
    n = 12
    tile = 0.25
    count = n * n

    if count > viewer.user_scn.maxgeom:
        raise RuntimeError("Insufficient floor geometry slots")

    viewer.user_scn.ngeom = count

    for ix in range(n):
        for iy in range(n):
            index = ix * n + iy
            x = (ix - n / 2 + 0.5) * tile
            y = (iy - n / 2 + 0.5) * tile
            color = np.array(
                [0.75, 0.79, 0.84, 1]
                if (ix + iy) % 2 == 0
                else [0.43, 0.49, 0.56, 1],
                dtype=np.float32,
            )
            mj.mjv_initGeom(
                viewer.user_scn.geoms[index],
                mj.mjtGeom.mjGEOM_BOX,
                np.array([tile / 2, tile / 2, 0.01]),
                np.array([x, y, -0.04]),
                np.eye(3).reshape(-1),
                color,
            )


class Leader:
    def __init__(self, settings, target):
        self.mapper = Mapper(settings, target.copy())
        self.position = np.zeros(3)
        self.j6 = 0.0
        self.engaged = False
        self.target = target.copy()
        self.yaw = 0.0

    def clutch(self, pressed):
        if pressed and not self.engaged:
            self.mapper.target = self.target.copy()
            self.mapper.yaw = self.yaw
            self.mapper.engage(self.position, self.j6)
        self.engaged = pressed

    def move_to(self, position):
        self.position = np.asarray(position, dtype=float)
        if self.engaged:
            target, yaw = self.mapper.desired(
                self.position, self.j6
            )
            self.target = np.asarray(target, dtype=float)
            self.yaw = float(yaw)


def main():
    script08 = load_script(
        "08_dual_cartesian_control.py", "dasl_script08"
    )
    script09 = load_script(
        "09_collision_monitor.py", "dasl_script09"
    )

    settings = script08.load_config()
    scene = script08.load_scene()
    model, data = scene.create_scene()

    assert model.ngeom == 14

    left_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "left_link1"
    )
    right_root = mj.mj_name2id(
        model, mj.mjtObj.mjOBJ_BODY, "right_link1"
    )

    for root, base, y in (
        (left_root, 0, -0.350),
        (right_root, 1, 0.350),
    ):
        shift = y - float(model.body_pos[root, 1])
        model.body_pos[root, 1] += shift
        model.geom_pos[base, 1] += shift

    left_ids = scene.get_joint_indices(model, "left_")
    right_ids = scene.get_joint_indices(model, "right_")

    q0 = np.asarray(
        settings.ready_pose.joints_deg, dtype=float
    )

    left_arm = script08.SimulatedArm(
        "LEFT", left_ids, q0, settings
    )
    right_arm = script08.SimulatedArm(
        "RIGHT", right_ids, q0, settings
    )

    left_leader = Leader(settings, left_arm.start)
    right_leader = Leader(settings, right_arm.start)

    data.qpos[:] = model.qpos0
    left_arm.write_to_mujoco(data)
    right_arm.write_to_mujoco(data)
    mj.mj_forward(model, data)

    print("\n===== DASL SCRIPT 16 =====")
    print("Independent virtual leaders: 2")
    print("Independent RB5 followers: 2")
    print("Mounting separation: 700 mm")
    print("Clearance threshold: 50 mm")
    print("Hardware commands: NONE")
    print("==========================\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[
            mj.mjtVisFlag.mjVIS_CONTACTPOINT
        ] = False
        viewer.opt.flags[
            mj.mjtVisFlag.mjVIS_CONTACTFORCE
        ] = False

        viewer.cam.lookat[:] = [0, 0, 0.4]
        viewer.cam.distance = 2.2
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30

        add_floor(viewer)

        minimum_arm = float("inf")
        minimum_base = float("inf")
        completed = 0

        # Two seconds to inspect the initial pose.
        for _ in range(100):
            if not viewer.is_running():
                return
            viewer.sync()
            time.sleep(DT)

        for frame in range(FRAMES):
            if not viewer.is_running():
                return

            # Left leader: move +30 mm Z, release clutch,
            # reposition, then re-engage and move +10 mm.
            if frame == 0:
                left_leader.clutch(True)
                right_leader.clutch(True)
            if frame == 100:
                left_leader.clutch(False)
            if frame == 145:
                left_leader.clutch(True)

            left_z = (
                30.0 * min(frame / 80.0, 1.0)
                if frame < 100
                else (
                    50.0
                    if frame < 145
                    else 50.0 + 10.0 * min(
                        (frame - 145) / 50.0, 1.0
                    )
                )
            )

            right_z = 20.0 * min(
                max(frame - 50, 0) / 80.0, 1.0
            )

            left_leader.move_to([0, 0, left_z])
            right_leader.move_to([0, 0, right_z])

            left_arm.update(left_leader.target, settings)
            right_arm.update(right_leader.target, settings)

            left_arm.write_to_mujoco(data)
            right_arm.write_to_mujoco(data)

            contacts, distances = script09.check_collisions(
                model, data
            )

            if not distances:
                raise RuntimeError("No inter-arm geometry pairs")

            arm_clearance = distances[0][0] * 1000.0
            minimum_arm = min(minimum_arm, arm_clearance)

            opposite_base = float("inf")

            for geom_id in range(model.ngeom):
                name = model.body(
                    int(model.geom_bodyid[geom_id])
                ).name

                if name.startswith("left_"):
                    base_id = 1
                elif name.startswith("right_"):
                    base_id = 0
                else:
                    continue

                distance = float(
                    mj.mj_geomDistance(
                        model, data, base_id, geom_id,
                        10.0, np.zeros(6)
                    )
                ) * 1000.0
                opposite_base = min(opposite_base, distance)

            minimum_base = min(minimum_base, opposite_base)

            if (
                contacts
                or arm_clearance < CLEARANCE_MM
                or opposite_base < CLEARANCE_MM
            ):
                raise RuntimeError(
                    f"COLLISION STOP at frame {frame}: "
                    f"arm={arm_clearance:.3f} mm, "
                    f"base={opposite_base:.3f} mm"
                )

            completed += 1
            viewer.sync()
            time.sleep(DT)

            if frame % 40 == 0:
                print(
                    f"Frame {frame:3d} | "
                    f"L clutch={left_leader.engaged} | "
                    f"arm={arm_clearance:.1f} mm | "
                    f"base={opposite_base:.1f} mm"
                )

        print("\n===== SCRIPT 16 RESULTS =====")
        print("Frames completed:", completed)
        print("Minimum arm clearance:", round(minimum_arm, 3), "mm")
        print("Minimum opposite-base clearance:", round(minimum_base, 3), "mm")

        for arm in (left_arm, right_arm):
            final, _ = arm.robot.tcp(arm.q)
            print(
                f"{arm.name} displacement (mm):",
                np.round(final - arm.start, 3)
            )

        print("Offline dual-leader teleoperation: PASSED")
        print("Hardware commands: NONE")

        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()

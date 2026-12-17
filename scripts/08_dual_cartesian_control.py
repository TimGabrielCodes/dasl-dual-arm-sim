"""DASL Script 08: Independent Cartesian-controlled RB5 arms.

Uses Taeuk's motion planner and DH kinematics.
Offline MuJoCo kinematic simulation only.
No robot communication, motors, or hardware commands.
"""

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import mujoco.viewer
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TAEUK = ROOT.parent / "rb5-lunchbox-packing"
CONFIG = TAEUK / "configs" / "sim.yaml"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TAEUK))

from teleop.follow import TargetFollower
from teleop.kinematics import RB5Model, zyx_from_rot


def namespace(value):
    """Convert YAML dictionaries to attribute-based settings."""
    if isinstance(value, dict):
        return SimpleNamespace(
            **{k: namespace(v) for k, v in value.items()}
        )
    if isinstance(value, list):
        return [namespace(v) for v in value]
    return value


def load_config():
    if not CONFIG.is_file():
        raise FileNotFoundError(CONFIG)

    with CONFIG.open(encoding="utf-8") as f:
        settings = namespace(yaml.safe_load(f))

    if settings.mode != "sim":
        raise RuntimeError("Simulation configuration required.")

    if settings.yaw.mode != "follow_base":
        raise RuntimeError("Expected follow_base yaw mode.")

    return settings


def load_scene():
    path = SCRIPTS / "03_dual_arm_replay.py"
    spec = importlib.util.spec_from_file_location("scene03", path)
    scene = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scene)
    return scene


class SimulatedArm:
    """One independent planned RB5 follower."""

    def __init__(self, name, indices, q0, settings):
        self.name = name
        self.indices = indices

        # DH flange origin, not a physical gripper TCP.
        self.robot = RB5Model(np.zeros(3))
        self.q = np.array(q0, dtype=float)

        p, rotation = self.robot.tcp(self.q)
        self.start = p.copy()

        tcp = np.r_[p, zyx_from_rot(rotation)]
        self.follower = TargetFollower(
            settings, self.robot, tcp
        )

        problems = self.follower.watch.start_problems(
            self.q, self.robot
        )
        if problems:
            raise RuntimeError(
                f"{name} unsafe starting pose: {problems}"
            )

        self.max_error = 0.0
        self.max_joint_step = 0.0

    def update(self, desired, settings):
        """Plan, predict, validate, and commit one cycle."""

        p, rotation = self.robot.tcp(self.q)
        tcp = np.r_[p, zyx_from_rot(rotation)]

        plan = self.follower.plan(
            desired, tcp, self.q
        )

        if plan.stop:
            raise RuntimeError(
                f"{self.name} safety stop: {plan.stop}"
            )

        # Predict joint motion toward the planned target.
        dp = np.asarray(plan.target) - p

        # Follow-base yaw correction, as in Taeuk's planner.
        from teleop.kinematics import wrap_deg

        current_yaw = wrap_deg(
            tcp[5] - self.follower.rpy0[2]
        )
        dyaw = wrap_deg(plan.yaw - current_yaw)

        dq = self.robot.predict(
            self.q, dp, dyaw_deg=dyaw
        )

        if not np.isfinite(dq).all():
            raise RuntimeError(
                f"{self.name}: nonfinite joint update"
            )

        # Conservative offline per-cycle joint speed check.
        caps = np.asarray(
            settings.safety.joint_speed_deg_per_cycle,
            dtype=float,
        )

        if np.any(np.abs(dq) > caps + 1e-6):
            raise RuntimeError(
                f"{self.name}: joint step exceeds cap: "
                f"{np.round(dq, 4)}"
            )

        candidate = self.q + dq

        # Validate predicted joint-limit and singularity margins.
        margins = self.follower.watch.margins(
            candidate, self.robot
        )
        reason = self.follower.watch.stop_reason(margins)

        if reason:
            raise RuntimeError(
                f"{self.name}: {reason}"
            )

        # Check actual FK after the Jacobian prediction.
        predicted, _ = self.robot.tcp(candidate)
        error = float(
            np.linalg.norm(predicted - plan.target)
        )

        if error > settings.safety.max_fk_error_mm:
            raise RuntimeError(
                f"{self.name}: FK error {error:.3f} mm"
            )

        self.max_error = max(self.max_error, error)
        self.max_joint_step = max(
            self.max_joint_step,
            float(np.max(np.abs(dq))),
        )

        # Commit only after all checks pass.
        self.q = candidate
        self.follower.apply(plan)

    def write_to_mujoco(self, data):
        data.qpos[self.indices] = np.deg2rad(self.q)


def main():
    settings = load_config()
    scene = load_scene()

    model, data = scene.create_scene()
    scene.configure_visuals(model)

    left_ids = scene.get_joint_indices(model, "left_")
    right_ids = scene.get_joint_indices(model, "right_")

    q0 = np.asarray(
        settings.ready_pose.joints_deg,
        dtype=float,
    )

    left = SimulatedArm(
        "LEFT", left_ids, q0, settings
    )
    right = SimulatedArm(
        "RIGHT", right_ids, q0, settings
    )

    dt = settings.servo.period_s
    frames = 200

    print("\n===== DASL SCRIPT 08 =====")
    print("Mode: Offline Cartesian control")
    print("Arms: 2")
    print("Control frequency:", round(1 / dt), "Hz")
    print("Starting TCP left:", left.start.round(3))
    print("Starting TCP right:", right.start.round(3))
    print("Hardware commands: NONE")
    print("==========================\n")

    data.qpos[:] = model.qpos0
    left.write_to_mujoco(data)
    right.write_to_mujoco(data)
    mj.mj_forward(model, data)

    # Kinematic visualization: not a dynamics simulation.
    with mujoco.viewer.launch_passive(model, data) as viewer:
        for frame in range(frames):
            if not viewer.is_running():
                break

            # Independent virtual-leader trajectories.
            # Left moves first; right starts later.
            left_height = (
                20.0 * min(frame / 60.0, 1.0)
            )

            right_height = (
                15.0 * min(
                    max(frame - 70, 0) / 60.0,
                    1.0,
                )
            )

            left_desired = left.start + np.array(
                [0.0, 0.0, left_height]
            )
            right_desired = right.start + np.array(
                [0.0, 0.0, right_height]
            )

            left.update(left_desired, settings)
            right.update(right_desired, settings)

            left.write_to_mujoco(data)
            right.write_to_mujoco(data)

            mj.mj_forward(model, data)
            viewer.sync()
            time.sleep(dt)

    print("\n===== SCRIPT 08 RESULTS =====")

    for arm in (left, right):
        final, _ = arm.robot.tcp(arm.q)

        print(f"\n{arm.name}")
        print("Final TCP (mm):", final.round(3))
        print(
            "Displacement (mm):",
            (final - arm.start).round(3),
        )
        print(
            "Max FK error (mm):",
            round(arm.max_error, 4),
        )
        print(
            "Max joint step (deg):",
            round(arm.max_joint_step, 4),
        )

    print("\nOffline planning completed.")
    print("Inter-arm collision safety: NOT VALIDATED")
    print("Hardware commands: NONE")


if __name__ == "__main__":
    main()

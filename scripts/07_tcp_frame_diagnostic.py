"""DASL Script 07A: Compare Taeuk's DH model with MuJoCo frames.

Read-only diagnostic. No hardware commands or physics stepping.
"""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TAEUK = ROOT.parent / "rb5-lunchbox-packing"

if not (TAEUK / "teleop" / "kinematics.py").is_file():
    raise FileNotFoundError(f"Missing Taeuk repository: {TAEUK}")

sys.path.insert(0, str(TAEUK))

from teleop.kinematics import RB5Model  # noqa: E402


# Reuse our validated dual-arm MuJoCo scene.
scene_file = ROOT / "scripts" / "03_dual_arm_replay.py"

spec = importlib.util.spec_from_file_location(
    "dasl_scene03", scene_file
)
scene03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene03)


def main():
    model, data = scene03.create_scene()

    indices = scene03.get_joint_indices(model, "left_")
    trajectory = scene03.load_trajectory()

    # Zero offset means DH flange origin, not calibrated gripper TCP.
    dh = RB5Model(np.zeros(3))

    print("\n===== DASL SCRIPT 07A: FK FRAME DIAGNOSTIC =====")
    print("Model: DASL Dual RB5")
    print("Joints:", model.njnt)
    print("Left mount: [0, -0.6, 0] meters")

    mount_mm = np.array([0.0, -600.0, 0.0])

    # Compare two different joint configurations.
    for label, q_deg in [
        ("first", trajectory[0]),
        ("last", trajectory[-1]),
    ]:
        data.qpos[:] = model.qpos0
        data.qpos[indices] = np.deg2rad(q_deg)

        mj.mj_forward(model, data)

        flange_mm, flange_rot = dh.tcp(q_deg)

        candidates = []

        # Inspect all named left-arm bodies and sites.
        frames = [
            (
                mj.mjtObj.mjOBJ_BODY,
                model.nbody,
                data.xpos,
                data.xmat,
                "body",
            ),
            (
                mj.mjtObj.mjOBJ_SITE,
                model.nsite,
                data.site_xpos,
                data.site_xmat,
                "site",
            ),
        ]

        for objtype, count, xpos, xmat, kind in frames:
            for i in range(count):
                name = mj.mj_id2name(model, objtype, i) or ""

                if not name.startswith("left_"):
                    continue

                # Convert MuJoCo world position to left-arm base frame.
                p_mm = xpos[i] * 1000.0 - mount_mm

                delta = p_mm - flange_mm
                error = np.linalg.norm(delta)

                rotation = xmat[i].reshape(3, 3)

                cosine = np.clip(
                    (np.trace(rotation @ flange_rot.T) - 1) / 2,
                    -1,
                    1,
                )

                angle = np.degrees(np.arccos(cosine))

                candidates.append(
                    (error, kind, name, delta, angle)
                )

        print(f"\nPose: {label}")
        print("Joints (degrees):", np.round(q_deg, 3))
        print("DH flange (mm):", np.round(flange_mm, 3))

        print("\nClosest MuJoCo frames:")

        for error, kind, name, delta, angle in sorted(
            candidates, key=lambda item: item[0]
        )[:8]:
            print(
                f"{kind:4} {name:35} "
                f"| position error: {error:8.2f} mm "
                f"| delta: {np.round(delta, 2)} mm "
                f"| rotation difference: {angle:6.1f} deg"
            )

        if not candidates:
            raise RuntimeError(
                "No left-arm frames found in MuJoCo model."
            )

    print("\nDiagnostic complete.")
    print("No calibration or inverse kinematics performed.")
    print("Hardware commands: NONE")
    print("============================================\n")


if __name__ == "__main__":
    main()

"""DASL Script 09: Dual RB5 collision and clearance diagnostic.

Read-only MuJoCo kinematic test.
No physics stepping and no hardware commands.
"""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

spec = importlib.util.spec_from_file_location(
    "scene03",
    ROOT / "scripts/03_dual_arm_replay.py",
)
scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene)


def side(model, geom_id):
    """Identify which RB5 owns a collision geom."""
    body_id = int(model.geom_bodyid[geom_id])
    name = model.body(body_id).name

    if name.startswith("left_"):
        return "left"
    if name.startswith("right_"):
        return "right"
    return None


def check_collisions(model, data):
    """Inspect contacts and distances between the two arms."""

    mj.mj_forward(model, data)

    contacts = []

    for i in range(data.ncon):
        contact = data.contact[i]

        a = int(contact.geom1)
        b = int(contact.geom2)

        sa = side(model, a)
        sb = side(model, b)

        if {sa, sb} == {"left", "right"}:
            contacts.append(
                (
                    model.body(int(model.geom_bodyid[a])).name,
                    model.body(int(model.geom_bodyid[b])).name,
                    float(contact.dist),
                )
            )

    # Query exact collision-geom distances using MuJoCo.
    distances = []

    left_geoms = [
        i for i in range(model.ngeom)
        if side(model, i) == "left"
    ]

    right_geoms = [
        i for i in range(model.ngeom)
        if side(model, i) == "right"
    ]

    for a in left_geoms:
        for b in right_geoms:
            fromto = np.zeros(6)

            distance = mj.mj_geomDistance(
                model, data, a, b, 10.0, fromto
            )

            distances.append(
                (
                    float(distance),
                    model.body(int(model.geom_bodyid[a])).name,
                    model.body(int(model.geom_bodyid[b])).name,
                )
            )

    distances.sort(key=lambda item: item[0])

    return contacts, distances


def main():
    model, data = scene.create_scene()

    left_ids = scene.get_joint_indices(model, "left_")
    right_ids = scene.get_joint_indices(model, "right_")

    q = np.deg2rad(
        [84.898, 1.808, -116.764, 24.718, -90.463, -175.743]
    )

    data.qpos[:] = model.qpos0
    data.qpos[left_ids] = q
    data.qpos[right_ids] = q

    contacts, distances = check_collisions(model, data)

    print("\n===== DASL SCRIPT 09 =====")
    print("Pose: Taeuk's ready pose")
    print("Inter-arm contacts:", len(contacts))

    for name_a, name_b, distance in contacts:
        print(
            f"CONTACT {name_a} / {name_b}: "
            f"{distance * 1000:.3f} mm"
        )

    if distances:
        nearest = distances[0]

        print("\nMinimum inter-arm distance:")
        print(f"{nearest[0] * 1000:.3f} mm")
        print("Between:", nearest[1], "and", nearest[2])

        print("\nFive closest pairs:")

        for distance, a, b in distances[:5]:
            print(
                f"{a} / {b}: {distance * 1000:.3f} mm"
            )

    print("\nNegative distance means penetration.")
    print("Zero distance means touching.")
    print("Positive distance means separation.")
    print("No hardware commands.")
    print("==========================\n")


if __name__ == "__main__":
    main()

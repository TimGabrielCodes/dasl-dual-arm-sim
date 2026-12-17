"""Identify MuJoCo contact geometries and penetration depths."""

from pathlib import Path

import mujoco as mj
import numpy as np

from rb5_model import load_rb5


ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = ROOT / "outputs" / "rb5_trajectory.npy"


def main():
    model, data = load_rb5()
    trajectory = np.load(TRAJECTORY, allow_pickle=False)

    print("\n===== RB5 GEOMETRY INSPECTION =====")

    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])

        geom_name = (
            mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, geom_id) or f"geom_{geom_id}"
        )

        body_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, body_id)

        print(
            f"{geom_id}: {geom_name} | "
            f"Body: {body_name} | "
            f"contype={model.geom_contype[geom_id]} | "
            f"conaffinity={model.geom_conaffinity[geom_id]}"
        )

    print("\n===== CONTACT DETAILS =====")

    frames = [0, len(trajectory) // 2, len(trajectory) - 1]

    for frame in frames:
        data.qpos[:] = np.radians(trajectory[frame])
        mj.mj_forward(model, data)

        print(f"\nFrame {frame}: {data.ncon} contacts")

        for i in range(data.ncon):
            contact = data.contact[i]

            g1 = int(contact.geom1)
            g2 = int(contact.geom2)

            b1 = int(model.geom_bodyid[g1])
            b2 = int(model.geom_bodyid[g2])

            name1 = model.body(b1).name
            name2 = model.body(b2).name

            print(f"  {name1} <-> {name2} | distance={contact.dist * 1000:.3f} mm")


if __name__ == "__main__":
    main()

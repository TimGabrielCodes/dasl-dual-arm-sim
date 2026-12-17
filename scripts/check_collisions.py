"""Inspect MuJoCo contacts along the saved RB5 trajectory."""

from pathlib import Path

import mujoco as mj
import numpy as np

from rb5_model import load_rb5


ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY_PATH = ROOT / "outputs" / "rb5_trajectory.npy"


def main():
    model, data = load_rb5()
    trajectory = np.load(TRAJECTORY_PATH, allow_pickle=False)

    if trajectory.ndim != 2 or trajectory.shape[1] != model.nq:
        raise ValueError(f"Expected (frames, {model.nq}), got {trajectory.shape}")

    if not np.isfinite(trajectory).all():
        raise ValueError("Trajectory contains invalid values.")

    print("\n===== RB5 COLLISION INSPECTION =====")
    print(f"Frames: {len(trajectory)}")
    print(f"Geometries: {model.ngeom}")

    contact_frames = 0
    total_contacts = 0
    contact_pairs = set()

    for frame, angles in enumerate(trajectory):
        data.qpos[:] = np.radians(angles)

        mj.mj_forward(model, data)

        if data.ncon > 0:
            contact_frames += 1
            total_contacts += data.ncon

            for i in range(data.ncon):
                contact = data.contact[i]

                geom1 = mj.mj_id2name(
                    model,
                    mj.mjtObj.mjOBJ_GEOM,
                    int(contact.geom1),
                )
                geom2 = mj.mj_id2name(
                    model,
                    mj.mjtObj.mjOBJ_GEOM,
                    int(contact.geom2),
                )

                pair = tuple(
                    sorted(
                        (
                            geom1 or f"geom_{contact.geom1}",
                            geom2 or f"geom_{contact.geom2}",
                        )
                    )
                )

                contact_pairs.add(pair)

    print(f"Frames with contacts: {contact_frames}")
    print(f"Total contact records: {total_contacts}")

    if contact_pairs:
        print("\nContact pairs:")
        for geom1, geom2 in sorted(contact_pairs):
            print(f"  {geom1} <-> {geom2}")

    print(
        "\nResult:",
        "NO CONTACTS DETECTED" if contact_frames == 0 else "CONTACTS DETECTED",
    )


if __name__ == "__main__":
    main()

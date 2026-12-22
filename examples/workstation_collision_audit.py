"""Measure RB5 link distances from workstation geometry.

This diagnostic does not modify the simulation engine.
All measurements are performed in simulation.
"""

from dasl_rb5_sim.core.run import run_cli

import mujoco as mj
import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide


def main():
    with Simulation(
        viewer=False,
        workstation=SideBySide(),
    ) as sim:

        model = sim.model
        data = sim.data

        print("\n===== DASL WORKSTATION COLLISION AUDIT =====")
        print("MuJoCo version:", mj.__version__)
        print("Total geometries:", model.ngeom)
        print("Hardware commands: NONE")

        # Identify all workstation geometry.
        workstation_id = model.body("dasl_workstation").id

        workstation_geoms = np.flatnonzero(
            model.geom_bodyid == workstation_id
        )

        if len(workstation_geoms) == 0:
            raise RuntimeError("No workstation geometry found.")

        print("\n===== WORKSTATION GEOMETRY =====")

        for geom_id in workstation_geoms:
            geom = model.geom(int(geom_id))
            print(f"{int(geom_id):3d}  {geom.name}")

        print(
            "\nWorkstation geometry count:",
            len(workstation_geoms),
        )

        results = []

        # Monitor each moving RB5 link independently.
        for side in ("left", "right"):

            print(f"\n===== {side.upper()} RB5 =====")

            for link in range(1, 7):

                body_name = f"{side}_link{link}"
                body_id = model.body(body_name).id

                link_geoms = np.flatnonzero(
                    model.geom_bodyid == body_id
                )

                if len(link_geoms) == 0:
                    raise RuntimeError(
                        f"No geometry found for {body_name}"
                    )

                measurements = []

                for robot_geom in link_geoms:
                    for obstacle_geom in workstation_geoms:

                        distance = mj.mj_geomDistance(
                            model,
                            data,
                            int(robot_geom),
                            int(obstacle_geom),
                            10.0,
                            None,
                        )

                        distance_mm = distance * 1000

                        if not np.isfinite(distance_mm):
                            raise RuntimeError(
                                "Invalid distance measurement."
                            )

                        obstacle = model.geom(
                            int(obstacle_geom)
                        ).name

                        record = (
                            distance_mm,
                            body_name,
                            obstacle,
                        )

                        measurements.append(record)
                        results.append(record)

                nearest = min(measurements)

                print(
                    f"{body_name:16s} "
                    f"{nearest[0]:10.3f} mm  "
                    f"{nearest[2]}"
                )

        results.sort()

        print("\n===== TEN CLOSEST GEOMETRY PAIRS =====")

        for distance, robot, obstacle in results[:10]:
            print(
                f"{robot:16s} "
                f"{obstacle:28s} "
                f"{distance:10.3f} mm"
            )

        print("\n===== AUDIT SUMMARY =====")
        print("Total geometry pairs:", len(results))

        print(
            f"Minimum workstation distance: "
            f"{results[0][0]:.3f} mm"
        )

        print(
            "Penetrating pairs:",
            sum(d < 0 for d, _, _ in results),
        )

        print(
            "Pairs below 10 mm:",
            sum(d < 10 for d, _, _ in results),
        )

        print(
            "Pairs below 20 mm:",
            sum(d < 20 for d, _, _ in results),
        )

        print(
            "Pairs below 50 mm:",
            sum(d < 50 for d, _, _ in results),
        )

        print("\nCollision audit complete.")


if __name__ == "__main__":
    run_cli(main)

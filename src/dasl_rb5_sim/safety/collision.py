"""Sampled clearance monitoring for DASL workstations."""

import mujoco as mj
import numpy as np


class WorkstationMonitor:
    """Monitor moving RB5 links against workstation geometry."""

    def __init__(self, model, limit=0.020):
        self.model = model
        self.limit = float(limit)

        if not 0 < self.limit < 10:
            raise ValueError(
                "Expected a positive clearance below 10 m."
            )

        def geoms(body):
            """Find all geometries belonging to a body."""

            ids = np.flatnonzero(
                model.geom_bodyid == model.body(body).id
            )

            if not ids.size:
                raise ValueError(f"No geometry for {body}")

            return ids.tolist()

        obstacles = geoms("dasl_workstation")

        # Resolve geometry IDs once during initialization.
        self.pairs = []

        for side in ("left", "right"):
            for i in range(1, 7):
                link = f"{side}_link{i}"

                for a in geoms(link):
                    for b in obstacles:
                        self.pairs.append(
                            (a, b, link, model.geom(b).name)
                        )

    def nearest(self, data):
        """Return minimum distance and the closest geometry pair.

        Distance is expressed in meters.
        """

        best = (float("inf"), "", "")

        for a, b, link, obstacle in self.pairs:
            distance = mj.mj_geomDistance(
                self.model,
                data,
                a,
                b,
                10.0,
                None,
            )

            if not np.isfinite(distance):
                raise RuntimeError(
                    f"Invalid distance for {link} / {obstacle}"
                )

            if distance < best[0]:
                best = (
                    float(distance),
                    link,
                    obstacle,
                )

        return best

    def violation(self, data):
        """Return a diagnostic message when clearance is violated."""

        distance, link, obstacle = self.nearest(data)

        if distance < self.limit:
            return (
                f"Workstation clearance: {link} / {obstacle} "
                f"{distance * 1000:.2f} mm below "
                f"{self.limit * 1000:.2f} mm"
            )

        return None

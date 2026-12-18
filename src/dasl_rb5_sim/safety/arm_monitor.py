"""Sampled RB5 self-collision and optional extra clearance rules."""

import mujoco as mj
import numpy as np


class ArmMonitor:
    """Monitor nonadjacent RB5 geometries."""

    def __init__(self, model, extra=None):

        if extra is not None and not callable(extra):
            raise TypeError("collision_monitor must be callable")

        self.model = model
        self.extra = extra

        self.ids = {}
        self.pairs = []

        # Resolve all geometry IDs once during initialization.
        for side in ("left", "right"):

            mount = f"{side}_mount"

            self.ids[mount] = model.geom(mount).id

            names = [mount]

            for i in range(1, 7):

                name = f"{side}_link{i}"

                (geom,) = np.flatnonzero(
                    model.geom_bodyid == model.body(name).id
                )

                self.ids[name] = int(geom)

                names.append(name)

            # Adjacent links share mechanical joints.
            # Include the fixed mounting base.
            for i, name in enumerate(names):

                self.pairs.extend(
                    (name, other)
                    for other in names[i + 2:]
                )

    def violation(self, data):
        """Return a rejection reason or None."""

        def distance(a, b):
            """Signed separation in meters, capped at 10 m."""

            d = mj.mj_geomDistance(
                self.model,
                data,
                self.ids[a],
                self.ids[b],
                10.0,
                None,
            )

            if not np.isfinite(d):
                raise RuntimeError(
                    f"Invalid distance for {a} / {b}"
                )

            return d

        # Always enforce the built-in self-collision checks.
        for a, b in self.pairs:

            d = distance(a, b)

            if d <= 0:
                return (
                    f"RB5 self-contact: {a} / {b} "
                    f"({1000*d:.2f} mm)"
                )

        # Researchers can introduce additional clearance rules.
        if self.extra is not None:

            reason = self.extra(distance)

            if reason is not None and (
                not isinstance(reason, str)
                or not reason.strip()
            ):
                raise TypeError(
                    "Return None or a nonempty rejection message"
                )

            return reason

        return None

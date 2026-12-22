"""Side-by-side RB-Y1 leader and RB5 follower environment."""

from dataclasses import dataclass

import numpy as np

from dasl_rb5_sim.scenes.workstation import Workstation


@dataclass(frozen=True)
class SideBySide(Workstation):
    """Configure the leader station in world coordinates."""

    leader_x: float = -1.65
    leader_y: float = 0.0
    leader_height: float = 1.20

    def build(self, world):
        """Build both the follower and leader workstations."""

        # Reuse the existing RB5 workstation.
        super().build(world)

        pos = (
            self.leader_x,
            self.leader_y,
            self.leader_height,
        )

        if not np.isfinite(pos).all() or self.leader_height <= 0.03:
            raise ValueError("Invalid leader stand coordinates.")

        # Locate the existing RB-Y1 support assembly.
        stand = world.find("body[@name='leader']")

        if stand is None:
            raise ValueError("Leader body missing from scene.")

        # Move the entire assembly while preserving joint frames.
        stand.set("pos", " ".join(map(str, pos)))

        foot = stand.find("geom[@type='box']")
        post = stand.find("geom[@type='cylinder']")

        if foot is None or post is None:
            raise ValueError("Unexpected leader stand geometry.")

        h = self.leader_height

        # Wider floor plate for the taller visual stand.
        foot.set("size", ".20 .24 .015")
        foot.set("pos", f"0 0 {0.015 - h}")

        # Extend the vertical column to the leader crossbar.
        half = (h - 0.03) / 2

        post.set("size", f".035 {half}")
        post.set("pos", f"0 0 {-half}")

        # Remove the original floor direction arrows.
        for geom in world.findall("geom[@type='capsule']"):
            ends = geom.get("fromto", "").split()

            if (
                len(ends) == 6
                and float(ends[2]) == float(ends[5]) == 0.004
            ):
                world.remove(geom)

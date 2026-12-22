"""Live MuJoCo trajectory visualization.

Displays requested RB-Y1 wrist trajectories and
actual simulated RB5 follower endpoint trajectories.

All geometry is visualization-only.
"""

from collections import deque

import mujoco as mj
import numpy as np


class TrajectoryTrails:
    """Maintain and render independent robot trajectories."""

    def __init__(self):

        # Four independent trajectory buffers.
        #
        # 0 - Left leader
        # 1 - Left follower
        # 2 - Right leader
        # 3 - Right follower

        self.paths = [deque(maxlen=256) for _ in range(4)]

        # RGBA trajectory colors.
        self.colors = np.array(
            [
                # Orange: requested leader trajectory.
                [1.0, 0.55, 0.05, 1.0],
                # Turquoise: actual follower trajectory.
                [0.0, 1.0, 0.85, 1.0],
            ],
            dtype=np.float32,
        )

        # Reusable geometry initialization values.
        self.zero = np.zeros(3)
        self.identity = np.eye(3).ravel()

    # ============================================================
    # TRAJECTORY ACQUISITION
    # ============================================================

    def sample(self, sim, targets, obs):
        """Store both trajectories in world coordinates.

        Parameters
        ----------
        sim:
            Active simulation instance.

        targets:
            Requested leader joint angles in radians.
            Shape: (2, 7).

        obs:
            Accepted simulation observation.
        """

        # Obtain the leader assembly's world transform.
        base = sim.data.body("leader")

        rotation = base.xmat.reshape(3, 3)

        for i, arm in enumerate(sim.arms):
            # ----------------------------------------------------
            # REQUESTED LEADER TRAJECTORY
            # ----------------------------------------------------

            # Calculate the requested leader wrist position
            # using Taeuk's existing forward kinematics.
            wrist_mm = arm.hand.model.wrist_center_mm(targets[i])

            # Transform from local millimeters into
            # MuJoCo world coordinates in meters.
            request = base.xpos + rotation @ wrist_mm / 1000

            # ----------------------------------------------------
            # ACTUAL FOLLOWER TRAJECTORY
            # ----------------------------------------------------

            # Obtain the accepted RB5 endpoint position.
            actual = obs["follower_endpoints"][i]

            # ----------------------------------------------------
            # TRAJECTORY STORAGE
            # ----------------------------------------------------

            for j, point in enumerate((request, actual)):
                path = self.paths[2 * i + j]

                # Skip movements smaller than 2 mm to avoid
                # generating unnecessary visualization geometry.
                if not path or np.linalg.norm(point - path[-1]) >= 0.002:
                    path.append(point.copy())

    # ============================================================
    # TRAJECTORY RENDERING
    # ============================================================

    def draw(self, scene):
        """Render trajectories without replacing joint labels."""

        # Share the available geometry capacity equally
        # between all four trajectories.
        budget = (scene.maxgeom - scene.ngeom) // 4

        if budget < 1:
            return

        # Use three-dimensional capsules for smooth trails.
        kind = mj.mjtGeom.mjGEOM_CAPSULE

        for i, path in enumerate(self.paths):
            # Respect the MuJoCo scene geometry limit.
            points = list(path)[-budget - 1 :]

            # Connect consecutive trajectory coordinates.
            for a, b in zip(points, points[1:]):
                geom = scene.geoms[scene.ngeom]

                # Initialize visualization geometry.
                mj.mjv_initGeom(
                    geom,
                    kind,
                    self.zero,
                    self.zero,
                    self.identity,
                    self.colors[i % 2],
                )

                # Connect the two trajectory points.
                # Capsule radius: 3 mm.
                mj.mjv_connector(
                    geom,
                    kind,
                    0.003,
                    a,
                    b,
                )

                scene.ngeom += 1

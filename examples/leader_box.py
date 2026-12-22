"""Virtual RB-Y1 leaders drive both simulated RB5 followers."""

import argparse
import time

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.core.run import run_cli
from dasl_rb5_sim.scenes.side_by_side import SideBySide


# ============================================================
# TRAJECTORY CONFIGURATION
# ============================================================

# Wrist displacements in millimeters, in the leader's local frame.
CORNERS = np.array(
    [
        [0, 0, 0],
        [0, -90, 0],
        [0, -90, 55],
        [0, 0, 55],
        [0, 0, 0],
    ]
)

EDGE_SECONDS = 3.6

# Initial hold + four edges + final hold.
DURATION = 0.5 + 4 * EDGE_SECONDS + 0.6


# ============================================================
# RECTANGULAR TRAJECTORY GENERATOR
# ============================================================


def wrist_offset(t, side):
    """Mirror the right wrist and ease into each corner."""

    # Determine which edge of the rectangle we are following.
    phase = np.clip((t - 0.5) / EDGE_SECONDS, 0, 4)

    edge = min(int(phase), 3)

    # Normalized progress along the current edge.
    u = phase - edge

    # Quintic interpolation for smooth acceleration
    # and deceleration at each corner.
    s = u**3 * (10 - 15 * u + 6 * u**2)

    # Interpolate between consecutive corners.
    delta = (1 - s) * CORNERS[edge] + s * CORNERS[edge + 1]

    # Mirror the right leader's horizontal movement.
    if side == "right":
        delta[1] *= -1

    return delta


# ============================================================
# LEADER INVERSE KINEMATICS
# ============================================================


def solve_leader(fk, home, delta):
    """Solve wrist XYZ using the first four leader joints."""

    # Desired absolute wrist position in millimeters.
    goal = fk(home) + delta

    q = home.copy()

    # Small angular perturbation in radians.
    eps = 1e-5

    for _ in range(20):
        # Current wrist position from forward kinematics.
        p = fk(q)

        # Cartesian position error.
        error = goal - p

        # Return when the solution converges.
        if np.linalg.norm(error) < 1e-5:
            return q

        # Estimate the 3 x 4 position Jacobian in mm/radian.
        jac = np.column_stack(
            [(fk(q + step) - p) / eps for step in np.eye(7)[:4] * eps]
        )

        # Calculate a least-squares joint correction.
        # The remaining three wrist joints stay unchanged.
        q[:4] += np.linalg.lstsq(
            jac,
            error,
            rcond=None,
        )[0]

    raise RuntimeError("Leader IK did not converge")


# ============================================================
# LEADER-DRIVEN SIMULATION
# ============================================================


def run_box(sim, *, realtime=False):
    """Use the caller's simulation and existing teleoperation path."""

    initial = sim.observe()

    # Initial virtual leader joint configurations.
    home = initial["leader_positions"].copy()

    # Initial RB5 endpoint positions.
    tips = initial["follower_endpoints"].copy()

    # Reuse Taeuk's existing leader forward kinematics.
    fk = [arm.hand.model.wrist_center_mm for arm in sim.arms]

    # Track maximum Cartesian error for each follower.
    peak = np.zeros(2)

    steps = round(DURATION / sim.dt)

    start = time.monotonic()

    for i in range(1, steps + 1):
        if not sim.is_running():
            print("Viewer closed before completion.")
            return

        t = i * sim.dt

        # Generate independent left and right wrist trajectories.
        offsets = [wrist_offset(t, arm.side) for arm in sim.arms]

        # Convert wrist targets to virtual leader joint angles.
        q = np.stack([solve_leader(f, h, d) for f, h, d in zip(fk, home, offsets)])

        # Only the virtual leaders receive joint commands.
        # Both followers respond through the existing controller.
        result = sim.step(
            q,
            clutches=(True, True),
        )

        # Preserve all existing simulation safety checks.
        if not result["accepted"]:
            raise SystemExit(f"Stopped at {t:.2f} s: {result['reason']}")

        # Retrieve the accepted simulation state.
        obs = result["observation"]

        # Measured follower displacement in millimeters.
        actual = (obs["follower_endpoints"] - tips) * 1000

        # Expected follower displacement using the existing
        # leader-to-follower coordinate transformation.
        expected = np.stack(
            [
                arm.hand.mapper.scale * (arm.hand.mapper.frame @ d)
                for arm, d in zip(sim.arms, offsets)
            ]
        )

        # Update maximum tracking error.
        peak = np.maximum(
            peak,
            np.linalg.norm(
                actual - expected,
                axis=1,
            ),
        )

        # Synchronize the viewer with simulation time.
        if realtime:
            time.sleep(max(0, start + t - time.monotonic()))

    # Report trajectory performance.
    print("Accepted steps:", steps)

    print(
        "Peak error, L/R (mm):",
        peak.round(6),
    )

    print(
        "Closure, L/R (mm):",
        np.linalg.norm(actual, axis=1).round(6),
    )


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true",
    )

    args = parser.parse_args()

    # Reuse our existing workstation and simulation engine.
    with Simulation(
        workstation=SideBySide(),
        viewer=args.viewer,
    ) as sim:
        run_box(
            sim,
            realtime=args.viewer,
        )


if __name__ == "__main__":
    run_cli(main)

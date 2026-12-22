"""Live diagnostics for accepted simulation states."""

import numpy as np


def vector(values):
    """Format a numerical vector for terminal display."""

    return "[" + ", ".join(f"{x:.2f}" for x in values) + "]"


class LiveDebug:
    """Monitor simulation states without modifying robot control."""

    def __init__(self, initial, interval):

        # Reporting interval in simulation seconds.
        self.interval = interval

        # Previous follower endpoint positions in meters.
        self.previous = initial["follower_endpoints"].copy()

        # Accumulated Cartesian distance for both followers.
        self.distance = np.zeros(2)

        # Reporting schedule.
        self.next_time = 0.0

        # Number of accepted simulation steps.
        self.steps = 0

    def update(self, result, arms):
        """Process one simulation result."""

        obs = result["observation"]

        t = obs["time"]

        # Report rejected commands immediately.
        if not result["accepted"]:
            print(
                f"[HELD] t={t:.2f}s | {result['reason']}",
                flush=True,
            )

            return

        # ================================================
        # TRAJECTORY MEASUREMENTS
        # ================================================

        tips = obs["follower_endpoints"]

        # Cartesian distance traveled during this step.
        delta = (
            np.linalg.norm(
                tips - self.previous,
                axis=1,
            )
            * 1000
        )

        # Accumulate every accepted step, including steps
        # that occur between terminal reports.
        self.distance += delta

        self.previous = tips.copy()

        self.steps += 1

        # ================================================
        # REPORTING FREQUENCY
        # ================================================

        if t + 1e-9 < self.next_time:
            return

        self.next_time = t + self.interval

        # Convert inter-arm clearance to millimeters.
        gap = result["minimum_clearance"] * 1000

        lines = [f"\n[SIM] t={t:.2f}s | step={self.steps} | inter-arm={gap:.1f} mm"]

        # ================================================
        # INDIVIDUAL ARM DIAGNOSTICS
        # ================================================

        for i, arm in enumerate(arms):
            # Convert simulated joint angles into degrees.
            leader = np.degrees(obs["leader_positions"][i])

            follower = np.degrees(obs["follower_positions"][i])

            # Transform the measured world endpoint into
            # the individual RB5 local base frame.
            actual = arm.rotation.T @ (tips[i] - arm.mount) * 1000

            # Cartesian request tracking error.
            error = np.linalg.norm(arm.requested_tcp_mm - actual)

            # End-effector speed in mm/s.
            speed = delta[i] / obs["dt"]

            # Build the terminal report.
            lines.extend(
                [
                    f"{arm.side.upper()} | clutch={arm.hand.clutch.engaged}",
                    f"  RB-Y1 deg  {vector(leader)}",
                    f"  RB5   deg  {vector(follower)}",
                    f"  Tip world mm {vector(tips[i] * 1000)}",
                    f"  TCP base mm  "
                    f"request={vector(arm.requested_tcp_mm)} "
                    f"planned={vector(arm.planned_tcp_mm)} "
                    f"actual={vector(actual)}",
                    f"  Speed={speed:.1f} mm/s | "
                    f"path={self.distance[i]:.1f} mm | "
                    f"request error={error:.3f} mm",
                ]
            )

        print(
            "\n".join(lines),
            flush=True,
        )

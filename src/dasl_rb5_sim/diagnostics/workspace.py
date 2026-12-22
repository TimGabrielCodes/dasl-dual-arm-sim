"""Workspace diagnostics for RB5 teleoperation experiments.

Reads existing planner restrictions without modifying
the underlying controller or its safety configuration.
"""

import csv

import numpy as np


class WorkspaceDiagnostics:
    """Monitor and record independent workspace restrictions."""

    def __init__(self, sim):

        self.sim = sim
        self.episode = sim.episode

        self.previous = {
            "left": False,
            "right": False,
        }

        self.counts = {
            "left": 0,
            "right": 0,
        }

        from dasl_rb5_sim.core.run import current_run

        self.path = current_run().file(
            "events",
            "workspace_events",
            ".csv",
        )

        self.file = self.path.open("x", newline="")

        self.writer = csv.writer(self.file)

        self.writer.writerow([
            "episode",
            "time_s",
            "side",
            "event",
            "requested_x_mm",
            "requested_y_mm",
            "requested_z_mm",
            "constrained_x_mm",
            "constrained_y_mm",
            "constrained_z_mm",
            "restriction_mm",
        ])

    def inspect(self):
        """Read the latest accepted controller diagnostics."""

        if self.episode != self.sim.episode:
            self.episode = self.sim.episode
            self.previous = dict.fromkeys(self.previous, False)

        messages = []

        for arm in self.sim.arms:

            side = arm.side

            limited = bool(
                arm.planner_flags.get("range", False)
            )

            requested = arm.requested_tcp_mm
            constrained = arm.workspace_tcp_mm

            restriction = np.linalg.norm(
                requested - constrained
            )

            if limited:
                messages.append(
                    f"{side.upper()}: WORKSPACE LIMIT "
                    f"| Restricted by {restriction:.2f} mm"
                )
            else:
                messages.append(
                    f"{side.upper()}: Within workspace"
                )

            # Record transitions instead of printing every frame.
            if limited != self.previous[side]:

                event = "LIMIT_REACHED" if limited else "RECOVERED"

                if limited:
                    self.counts[side] += 1

                self.writer.writerow([
                    self.episode,
                    float(self.sim.data.time),
                    side,
                    event,
                    *requested.tolist(),
                    *constrained.tolist(),
                    float(restriction),
                ])

                self.file.flush()

                print(
                    f"\n{event} | {side.upper()} "
                    f"| Simulation time: {self.sim.data.time:.2f} s"
                )

                print(
                    "Requested local XYZ:",
                    requested.round(3),
                )

                print(
                    "Constrained local XYZ:",
                    constrained.round(3),
                )

                print(
                    f"Restriction: {restriction:.3f} mm"
                )

                self.previous[side] = limited

        return messages

    def close(self):
        """Close the experiment recording."""

        self.file.close()

        print("\n===== WORKSPACE SUMMARY =====")
        print("Left limit events:", self.counts["left"])
        print("Right limit events:", self.counts["right"])
        print("Event log:", self.path)

    def __enter__(self):
        """Activate workspace monitoring."""
        return self

    def __exit__(self, exc_type, exc, traceback):
        """Close the event log automatically."""
        self.close()

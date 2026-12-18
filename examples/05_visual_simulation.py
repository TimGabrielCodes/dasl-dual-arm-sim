"""Visual four-arm simulation using the DASL public Python API.

Author: Timothy Zinwota
Project: Dasl-RB5-Sim
"""

from dasl_rb5_sim.core.run import run_cli

import time

import numpy as np

from dasl_rb5_sim import Simulation


def main():
    with Simulation(viewer=True) as sim:

        initial = sim.observe()
        home = initial["leader_positions"].copy()

        print("\n===== DASL RB5 VISUAL SIMULATION =====")
        print("Control frequency:", 1 / sim.dt, "Hz")
        print("Total joints:", sim.model.njnt)
        print("Press V to toggle camera.")
        print("Close the viewer to exit.")
        print("Hardware commands: NONE")
        print("=====================================\n")

        frame = 0
        rejected = False

        while sim.is_running():
            start = time.monotonic()

            if not rejected:
                # Generate smooth, opposite-phase elbow motion.
                t = frame * sim.dt

                amplitude = np.deg2rad(5.0)
                period = 5.0

                offset = amplitude * np.sin(
                    2.0 * np.pi * t / period
                )

                targets = home.copy()

                targets[0, 3] += offset
                targets[1, 3] -= offset

                result = sim.step(targets)

                if not result["accepted"]:
                    print("Movement rejected:", result["reason"])
                    print("Holding the last accepted pose.")
                    rejected = True

                else:
                    if frame % 50 == 0:
                        observation = result["observation"]
                        clearance = result["minimum_clearance"] * 1000

                        print(
                            f"Time: {observation['time']:6.2f} s | "
                            f"Clearance: {clearance:8.3f} mm"
                        )

                    frame += 1

            else:
                # Keep camera interaction available while holding.
                sim.render()

            # Pace the display at the configured control interval.
            elapsed = time.monotonic() - start
            time.sleep(max(0.0, sim.dt - elapsed))

    print("Simulation closed successfully.")


if __name__ == "__main__":
    try:
        run_cli(main)
    except KeyboardInterrupt:
        print("Simulation interrupted by user.")

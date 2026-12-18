"""Record and render DASL-RB5-Sim experiments."""

from dasl_rb5_sim.core.run import run_cli, current_run

import argparse
import time

import numpy as np

from dasl_rb5_sim.recording.recorder import RecordedSimulation
from dasl_rb5_sim.recording.video import render_video
from dasl_rb5_sim.scenes.side_by_side import SideBySide


def automatic_motion(sim):
    """Generate a short demonstration trajectory."""

    home = sim.observe()["leader_positions"].copy()

    duration = 6.0
    steps = round(duration / sim.dt)

    for frame in range(1, steps + 1):

        if not sim.is_running():
            break

        start = time.monotonic()

        phase = 2 * np.pi * frame / steps

        targets = home.copy()

        # Smooth coordinated elbow movements.
        targets[0, 3] += np.deg2rad(5) * np.sin(phase)
        targets[1, 3] -= np.deg2rad(5) * np.sin(phase)

        result = sim.step(targets)

        if not result["accepted"]:
            print("Command rejected:", result["reason"])
            break

        elapsed = time.monotonic() - start

        time.sleep(max(0.0, sim.dt - elapsed))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manual",
        action="store_true",
        help="Record virtual leader movements using Gradio.",
    )

    parser.add_argument(
        "--camera",
        choices=[
            "overview",
            "top",
            "leader",
            "follower",
        ],
        default="overview",
    )

    args = parser.parse_args()

    folder = (current_run().directory / "recordings")

    print("\n===== DASL VIDEO RECORDING =====")
    print("Mode:", "Manual" if args.manual else "Automatic")
    print("Camera:", args.camera)
    print("Output:", folder)
    print("Hardware commands: NONE")

    with RecordedSimulation(
        folder=folder,
        viewer=True,
        workstation=SideBySide(),
    ) as sim:

        try:
            if args.manual:

                from dasl_rb5_sim.interfaces.workstation_gradio import (
                    GradioInterface,
                )

                GradioInterface(sim).run()

            else:
                automatic_motion(sim)

        except KeyboardInterrupt:
            print("Recording interrupted.")

        finally:
            sim.save_episode()

        model = sim.model

    # Render after closing the interactive viewer.
    recordings = sorted(folder.glob("episode_*.npz"))

    if not recordings:
        print("No recorded motion available.")
        return

    for recording in recordings:
        render_video(
            model,
            recording,
            view=args.camera,
        )

    print("\n===== RECORDING COMPLETE =====")
    print("Episodes:", len(recordings))
    print("Directory:", folder)


if __name__ == "__main__":
    run_cli(main)

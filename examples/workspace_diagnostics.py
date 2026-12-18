"""Interactive RB5 workspace monitoring experiment."""

from dasl_rb5_sim.core.run import run_cli

import argparse

from dasl_rb5_sim import Simulation

from dasl_rb5_sim.scenes.side_by_side import SideBySide

from dasl_rb5_sim.interfaces.workstation_gradio import (
    DiagnosticInterface,
)

from dasl_rb5_sim.diagnostics.workspace import (
    WorkspaceDiagnostics,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=["original", "demo"],
        default="original",
        help="Select simulation workspace configuration.",
    )

    args = parser.parse_args()

    workstation = SideBySide()

    with Simulation(
        viewer=True,
        workstation=workstation,
        workstation_clearance=0.020,
    ) as sim:

        # The demo profile intentionally narrows the workspace
        # to make boundary testing easier.
        if args.profile == "demo":

            sim.backend.settings.range.z_max_mm = 335.0

            # Reconstruct controllers using the new in-memory
            # workspace configuration.
            sim.reset()

        limits = sim.backend.settings.range

        print("\n===== DASL WORKSPACE DIAGNOSTICS =====")

        print("Profile:", args.profile)

        print(
            "Local Z minimum:",
            limits.z_min_mm,
            "mm",
        )

        print(
            "Local Z maximum:",
            limits.z_max_mm,
            "mm",
        )

        print(
            "Maximum configured radius:",
            limits.r_max_mm,
            "mm",
        )

        print("Hardware commands: NONE")

        with WorkspaceDiagnostics(sim) as diagnostics:
            DiagnosticInterface(sim, diagnostics).run()


if __name__ == "__main__":
    try:
        run_cli(main)
    except KeyboardInterrupt:
        print("Simulation interrupted.")

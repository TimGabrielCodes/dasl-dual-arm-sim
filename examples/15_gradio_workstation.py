"""Interactive DASL RB5 workstation with virtual leaders."""

from dasl_rb5_sim.core.run import run_cli

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide
from dasl_rb5_sim.interfaces.workstation_gradio import GradioInterface


def main():

    workstation = SideBySide(
        shoulder_height=1.50,
        shoulder_width=0.20,
        leader_height=1.20,
        leader_x=-1.65,
        leader_y=0.0,
    )

    with Simulation(
        viewer=True,
        workstation=workstation,
        workstation_clearance=0.020,
    ) as sim:

        GradioInterface(sim).run()


if __name__ == "__main__":
    try:
        run_cli(main)
    except KeyboardInterrupt:
        print("Simulation interrupted.")

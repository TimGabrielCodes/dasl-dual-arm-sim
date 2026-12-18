"""Record accepted DASL simulation configurations for replay."""

from pathlib import Path

import numpy as np

from dasl_rb5_sim import Simulation


class RecordedSimulation(Simulation):
    """Simulation with optional offline replay recording."""

    def __init__(self, folder, **kwargs):

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

        self.rows = []
        self.episode = 0

        super().__init__(**kwargs)

    def capture(self):
        """Capture the current accepted robot configuration."""

        self.rows.append(
            (
                float(self.data.time),
                self.data.qpos.copy(),
            )
        )

    def save_episode(self):
        """Save the complete joint trajectory for one experiment."""

        if len(self.rows) > 1:

            path = self.folder / (
                f"episode_{self.episode:03d}.npz"
            )

            timestamps, positions = zip(*self.rows)

            np.savez(
                path,
                time_s=timestamps,
                qpos=np.stack(positions),
                dt=self.dt,
            )

            print("\n===== EPISODE SAVED =====")
            print("File:", path)
            print("Frames:", len(timestamps))
            print(f"Duration: {timestamps[-1]:.2f} seconds")

        self.rows.clear()

    def reset(self):
        """Save the previous episode before resetting."""

        self.save_episode()

        super().reset()

        self.episode += 1

        # Record the initial home configuration.
        self.capture()

    def step(self, *args, **kwargs):
        """Record only accepted simulation steps."""

        result = super().step(*args, **kwargs)

        if result["accepted"]:
            self.capture()

        return result

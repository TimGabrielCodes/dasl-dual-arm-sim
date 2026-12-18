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

            self.folder.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Never overwrite an existing recording.
            part = 1

            while True:
                try:
                    stream = path.open("xb")
                    break

                except FileExistsError:
                    part += 1

                    path = self.folder / (
                        f"episode_{self.episode:03d}"
                        f"_part_{part:03d}.npz"
                    )

            with stream:
                np.savez(
                    stream,
                    time_s=timestamps,
                    qpos=np.stack(positions),
                    dt=self.dt,
                )

            print("\n===== EPISODE SAVED =====")
            print("File:", path)
            print("Frames:", len(timestamps))
            print(f"Duration: {timestamps[-1] - timestamps[0]:.2f} seconds")

        self.rows[:] = self.rows[-1:]

    def close(self):
        """Flush the final episode and always release the viewer."""
        if self._closed:
            return

        try:
            self.save_episode()
        finally:
            super().close()

    def reset(self):
        """Save the previous episode before resetting."""

        self.save_episode()

        super().reset()
        self.rows.clear()

        # Record the initial home configuration.
        self.capture()

    def step(self, *args, **kwargs):
        """Record only accepted simulation steps."""

        result = super().step(*args, **kwargs)

        if result["accepted"]:
            self.capture()

        return result

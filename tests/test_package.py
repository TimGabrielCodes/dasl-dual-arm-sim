"""Validate the installed simulator independently of legacy scripts."""

import subprocess
import sys
import tempfile
import unittest


class PackageTests(unittest.TestCase):

    def test_runtime(self):
        """Validate flat, mounted and asymmetric configurations."""

        with tempfile.TemporaryDirectory() as cwd:

            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    """
import sys

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide


configurations = (
    None,
    SideBySide(),
    SideBySide(
        left_pitch=82,
        right_pitch=-85,
    ),
)

for rig in configurations:

    with Simulation(workstation=rig) as sim:

        q = sim.observe()["leader_positions"]

        q[:, 3] -= 0.07

        for _ in range(15):

            result = sim.step(q)

            assert result["accepted"], result["reason"]

            for arm in sim.arms:
                arm.verify(sim.data)


legacy_modules = {
    "21_virtual_leader",
    "25_four_arms",
    "27_aligned",
    "rb5_model",
}

assert not legacy_modules & set(sys.modules)
""",
                ],
                cwd=cwd,
                check=True,
                timeout=60,
            )


if __name__ == "__main__":
    unittest.main()

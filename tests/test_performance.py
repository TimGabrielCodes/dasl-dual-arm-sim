"""Regression tests for computational benchmarking."""

import unittest

from unittest.mock import patch

from dasl_rb5_sim import Simulation

from dasl_rb5_sim.scenes.side_by_side import SideBySide

from dasl_rb5_sim.analysis.performance import benchmark


class PerformanceTests(unittest.TestCase):

    def test_budget(self):
        """Include controller time in budget calculations."""

        def hold(obs):
            return (
                obs["leader_positions"],
                (False, False),
            )

        with Simulation() as sim:

            # Each triple represents the start,
            # controller completion and simulation completion.
            times = [
                0, 1, 2,
                3, 19, 24,
                25, 27, 30,
            ]

            with patch(
                "dasl_rb5_sim.analysis.performance.perf_counter_ns",
                side_effect=[
                    t * 1000000 for t in times
                ],
            ):

                result = benchmark(
                    sim,
                    hold,
                    steps=2,
                    warmup=1,
                )

            self.assertEqual(
                result["cycle_ms"].tolist(),
                [21, 5],
            )

            self.assertEqual(
                result["overruns"],
                1,
            )

            self.assertAlmostEqual(
                sim.data.time,
                3 * sim.dt,
            )

    def test_rejection(self):
        """Restore monitoring after rejected commands."""

        with Simulation(
            workstation=SideBySide()
        ) as sim:

            monitor = sim.workstation_monitor

            original = monitor.nearest

            with self.assertRaises(RuntimeError):

                benchmark(
                    sim,
                    lambda obs: (
                        obs["leader_positions"] + 10,
                        (True, True),
                    ),
                    steps=1,
                    warmup=0,
                )

            self.assertEqual(
                monitor.nearest,
                original,
            )

            self.assertEqual(
                sim.data.time,
                0,
            )


if __name__ == "__main__":
    unittest.main()

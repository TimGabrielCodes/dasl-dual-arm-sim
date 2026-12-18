"""Benchmark DASL-RB5-Sim headless control performance."""

from dasl_rb5_sim.core.run import run_cli

from time import perf_counter_ns

import numpy as np

from dasl_rb5_sim import Simulation
from dasl_rb5_sim.scenes.side_by_side import SideBySide


def statistics(name, samples):
    """Report execution-time statistics in milliseconds."""

    values = np.asarray(samples)

    print(f"\n===== {name} =====")
    print(f"Mean:    {values.mean():.4f} ms")
    print(f"Median:  {np.median(values):.4f} ms")
    print(f"P95:     {np.percentile(values, 95):.4f} ms")
    print(f"P99:     {np.percentile(values, 99):.4f} ms")
    print(f"Maximum: {values.max():.4f} ms")
    print(f"Minimum: {values.min():.4f} ms")


def main():

    steps = 2000
    warmup = 100

    total_times = []
    collision_times = []

    with Simulation(
        viewer=False,
        workstation=SideBySide(),
    ) as sim:

        period_ms = sim.dt * 1000
        monitor = sim.workstation_monitor

        print("\n===== DASL RB5 PERFORMANCE BENCHMARK =====")
        print("Mode: Headless")
        print("Hardware commands: NONE")
        print("Benchmark steps:", steps)
        print("Warm-up steps:", warmup)
        print("Control frequency:", 1 / sim.dt, "Hz")
        print("Control period:", period_ms, "ms")
        print("Inter-arm pairs:", len(sim.pairs))
        print("Workstation pairs:", len(monitor.pairs))

        home = sim.observe()["leader_positions"]

        # Measure the actual workstation monitoring operation.
        original_nearest = monitor.nearest

        def timed_nearest(data):
            start = perf_counter_ns()

            result = original_nearest(data)

            elapsed = (perf_counter_ns() - start) / 1e6

            collision_times.append(elapsed)

            return result

        monitor.nearest = timed_nearest

        try:
            for frame in range(warmup + steps):

                # Exercise both channels continuously.
                t = frame * sim.dt

                offset = np.deg2rad(5) * np.sin(
                    2 * np.pi * t / 5
                )

                targets = home.copy()

                targets[0, 3] += offset
                targets[1, 3] += offset

                start = perf_counter_ns()

                result = sim.step(targets)

                elapsed = (perf_counter_ns() - start) / 1e6

                if not result["accepted"]:
                    raise RuntimeError(result["reason"])

                if frame >= warmup:
                    total_times.append(elapsed)

        finally:
            monitor.nearest = original_nearest

        assert len(collision_times) == warmup + steps

        # Exclude warm-up measurements.
        collision_times = collision_times[warmup:]

        total = np.asarray(total_times)
        collision = np.asarray(collision_times)

        statistics("COMPLETE SIMULATION STEP", total)

        statistics("WORKSTATION MONITORING", collision)

        statistics(
            "REMAINING SIMULATION COMPUTATION",
            total - collision,
        )

        misses = np.count_nonzero(total > period_ms)

        print("\n===== CONTROL PERIOD ANALYSIS =====")

        print(
            f"Mean compute throughput: "
            f"{1000 / total.mean():.1f} steps/s"
        )

        print(
            f"Mean control period utilization: "
            f"{100 * total.mean() / period_ms:.2f}%"
        )

        print(
            f"Mean remaining time: "
            f"{period_ms - total.mean():.4f} ms"
        )

        print(
            f"Workstation monitoring contribution: "
            f"{100 * collision.sum() / total.sum():.2f}%"
        )

        print(f"Compute budget overruns: {misses}/{steps}")

        print(
            f"Overrun rate: "
            f"{100 * misses / steps:.3f}%"
        )

        if misses == 0:
            print("All measured steps completed within budget.")
        else:
            print("Some measured steps exceeded the compute budget.")

        print("\nBenchmark complete.")


if __name__ == "__main__":
    run_cli(main)

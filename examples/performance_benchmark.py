"""Benchmark DASL-RB5-Sim headless control performance."""

from dasl_rb5_sim.core.run import run_cli

from dasl_rb5_sim.analysis.performance import benchmark
from dasl_rb5_sim.core.run import current_run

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

    with Simulation(
        viewer=False,
        workstation=SideBySide(),
    ) as sim:

        # Run the reusable performance benchmark.
        result = benchmark(sim)

        total = result["cycle_ms"]
        collision = result["workstation_ms"]
        period_ms = result["budget_ms"]

        steps = len(total)

        # Preserve all raw benchmark measurements.
        path = current_run().file(
            "benchmarks",
            "performance",
            ".npz",
        )

        np.savez_compressed(path, **result)

        print("Saved", path)
        print("Control period (ms)", period_ms)

        statistics(
            "CONTROLLER",
            result["controller_ms"],
        )

        statistics(
            "SIMULATION STEP",
            result["step_ms"],
        )

        statistics(
            "FULL CYCLE",
            total,
        )

        statistics(
            "WORKSTATION MONITORING",
            collision,
        )

        statistics(
            "OTHER SIMULATION WORK",
            result["step_ms"] - collision,
        )

        misses = result["overruns"]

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

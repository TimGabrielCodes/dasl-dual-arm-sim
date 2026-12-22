"""Measure controller and simulation computational performance."""

from contextlib import nullcontext
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np


def benchmark(
    sim,
    controller=None,
    *,
    steps=2000,
    warmup=100,
):
    """Benchmark an active DASL simulation.

    Parameters
    ----------
    sim:
        Active simulation instance.

    controller:
        Optional function receiving an observation and
        returning leader targets in radians and two
        Boolean clutch states.

    steps:
        Number of measured control intervals.

    warmup:
        Number of unmeasured initialization intervals.

    Returns
    -------
    Dictionary containing execution times in milliseconds,
    the configured control budget and the overrun count.

    The benchmark advances the supplied simulation.
    """

    if steps < 1 or warmup < 0:
        raise ValueError(
            "Require steps >= 1 and warmup >= 0"
        )

    obs = sim.observe()

    # Default coordinated leader movement.
    if controller is None:

        home = obs["leader_positions"].copy()
        start = obs["time"]

        def controller(state):

            q = home.copy()

            t = state["time"] - start

            q[:, 3] += (
                np.deg2rad(5)
                * np.sin(2 * np.pi * t / 5)
            )

            return q, (True, True)

    # Store raw measurements for later statistical analysis.
    timings = np.empty((steps, 3))

    monitor = sim.workstation_monitor

    context = nullcontext()

    if monitor is not None:

        nearest = monitor.nearest

        def timed(data):
            """Measure existing workstation monitoring."""

            nonlocal monitoring

            before = perf_counter_ns()

            result = nearest(data)

            monitoring += perf_counter_ns() - before

            return result

        # Restore the original method automatically,
        # including when a controller raises an exception.
        context = patch.object(
            monitor,
            "nearest",
            timed,
        )

    with context:

        for i in range(-warmup, steps):

            monitoring = 0

            # Measure controller computation.
            a = perf_counter_ns()

            targets, clutches = controller(obs)

            b = perf_counter_ns()

            # Execute normal validated simulation logic.
            result = sim.step(
                targets,
                clutches=clutches,
            )

            c = perf_counter_ns()

            if not result["accepted"]:
                raise RuntimeError(
                    f"Frame {i} rejected: "
                    f"{result['reason']}"
                )

            obs = result["observation"]

            # Exclude warm-up measurements.
            if i >= 0:

                timings[i] = (
                    b - a,
                    c - b,
                    monitoring,
                )

    # Convert nanoseconds to milliseconds.
    control, step, workstation = timings.T / 1e6

    cycle = control + step

    budget = sim.dt * 1000

    return {
        "controller_ms": control,
        "step_ms": step,
        "workstation_ms": workstation,
        "cycle_ms": cycle,
        "budget_ms": budget,
        "overruns": int((cycle > budget).sum()),
    }

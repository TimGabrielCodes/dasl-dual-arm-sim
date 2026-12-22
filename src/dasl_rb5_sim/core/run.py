"""Shared experiment lifecycle management for DASL-RB5-Sim."""

from __future__ import annotations

import argparse
import sys

from contextlib import contextmanager
from contextvars import ContextVar

from .experiment import Experiment


_active = ContextVar(
    "dasl_experiment",
    default=None,
)


def current_run() -> Experiment:
    """Return the experiment active in the current context."""

    run = _active.get()

    if run is None:
        raise RuntimeError("Start a named experiment before saving results.")

    return run


def finalize(run: Experiment) -> None:
    """Standardize artifact names after recording and rendering."""

    paths = sorted(run.directory.rglob("*"))

    for path in paths:
        if path.is_symlink() or not path.is_file():
            continue

        # Preserve files that already carry this experiment ID.
        if run.run_id in path.stem:
            continue

        group = path.parent.name

        # Organize Cartesian visualizations separately.
        if path.suffix.lower() in {".png", ".svg", ".pdf", ".webp"}:
            group = "plots"

        elif group == "cartesian":
            group = "trajectories"

        destination = run.file(
            group,
            path.stem,
            path.suffix,
        )

        # Never replace an existing artifact.
        if destination.exists():
            raise FileExistsError(f"Kept {path} to avoid overwriting {destination}")

        path.rename(destination)


@contextmanager
def experiment(name: str | None = None):
    """Create one named experiment and finalize its outputs."""

    run = Experiment.from_cli(name)

    token = _active.set(run)

    run.describe()

    try:
        yield run

    finally:
        _active.reset(token)

        finalize(run)

        print("\n===== EXPERIMENT OUTPUTS =====")
        print("Experiment:", run.name)
        print("Directory:", run.directory)
        print("==============================\n")


def debug_interval():
    """Return the active experiment's debug reporting interval."""

    return getattr(
        _active.get(),
        "debug_interval",
        None,
    )


def run_cli(main) -> None:
    """Handle global experiment and diagnostic arguments."""

    parser = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False,
    )

    # Experiment name.
    parser.add_argument(
        "--name",
        help="Name of the experiment.",
    )

    # Enable live simulation diagnostics.
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable live simulation diagnostics.",
    )

    # Configure the diagnostic reporting interval.
    parser.add_argument(
        "--debug-every",
        type=float,
        default=0.5,
        help="Reporting interval in simulation seconds.",
    )

    args, remaining = parser.parse_known_args()

    # Reject zero, negative, infinite or NaN intervals.
    if not 0 < args.debug_every < float("inf"):
        parser.error("--debug-every must be positive and finite")

    # Preserve the existing experiment help functionality.
    if "-h" in remaining or "--help" in remaining:
        print("--name NAME   Experiment name")

        print("--debug  --debug-every SECONDS  Live simulation diagnostics")

        print("Existing simulation arguments remain supported.")

        if "argparse" in main.__globals__:
            main()

        return

    # Forward experiment-specific arguments.
    previous = sys.argv

    sys.argv = [
        previous[0],
        *remaining,
    ]

    try:
        with experiment(args.name) as run:
            # Store diagnostics configuration in the
            # active experiment context.
            run.debug_interval = args.debug_every if args.debug else None

            return main()

    finally:
        sys.argv = previous

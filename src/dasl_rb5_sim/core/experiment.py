"""Centralized experiment and output management for DASL-RB5-Sim."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path


class Experiment:
    """Manage a single simulation experiment and its artifacts."""

    def __init__(
        self,
        name: str,
        root: str | Path = "outputs",
    ) -> None:
        # Preserve the researcher's original experiment name.
        self.name = name.strip()

        # Convert the name into a filesystem-friendly identifier.
        slug = re.sub(
            r"[^a-z0-9]+",
            "-",
            self.name.lower(),
        ).strip("-")

        if not 1 <= len(slug) <= 80:
            raise ValueError(
                "Provide a valid experiment name of up to 80 characters."
            )

        # Generate the timestamp once for the entire experiment.
        now = datetime.now().astimezone()
        stamp = now.strftime("%Y-%m-%d_%H-%M-%S")

        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)

        # Reserve a unique experiment directory.
        # This also handles simultaneous experiments.
        for i in range(1, 10001):
            suffix = "" if i == 1 else f"_{i:03d}"

            self.run_id = f"{stamp}{suffix}_{slug}"
            self.directory = root / self.run_id

            try:
                self.directory.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(
                "Unable to reserve an experiment directory."
            )

        # Save the initial experiment metadata.
        metadata = {
            "name": self.name,
            "run_id": self.run_id,
            "started_at": now.isoformat(),
            "script": Path(sys.argv[0]).name,
        }

        with self.file("", "metadata", ".json").open("x") as stream:
            json.dump(metadata, stream, indent=2)

    def file(
        self,
        group: str,
        artifact: str,
        extension: str,
    ) -> Path:
        """Generate a consistent path for an experiment artifact."""

        components = [artifact]

        if group:
            components.append(group)

        # Prevent invalid paths and directory traversal.
        for part in components:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", part):
                raise ValueError(
                    f"Invalid output component: {part!r}"
                )

        if not re.fullmatch(r"\.[A-Za-z0-9]{1,12}", extension):
            raise ValueError(
                "Expected an extension such as .csv"
            )

        # Only create output categories when needed.
        folder = self.directory / group
        folder.mkdir(exist_ok=True)

        filename = f"{artifact}_{self.run_id}{extension}"

        return folder / filename

    @classmethod
    def from_cli(
        cls,
        name: str | None = None,
        root: str | Path = "outputs",
    ) -> Experiment:
        """Require an experiment name before starting a run."""

        if name is None and sys.stdin.isatty():
            name = input("Experiment name: ")

        if not name or not name.strip():
            raise SystemExit(
                "An experiment name is required. Use --name."
            )

        return cls(name, root)

    def describe(self) -> None:
        """Display the current experiment information."""

        print("\n===== DASL EXPERIMENT =====")
        print("Name:", self.name)
        print("Run ID:", self.run_id)
        print("Directory:", self.directory)
        print("===========================\n")

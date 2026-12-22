"""Cartesian trajectory visualization for DASL-RB5-Sim.

Accepts follower endpoint observations in meters and
displays their Cartesian trajectories in millimeters.

Independent of MuJoCo rendering and Gradio.
"""

import numpy as np


def plot_paths(samples, plane="auto"):
    """Plot accepted RB5 endpoint positions in world coordinates."""

    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    # Convert simulation coordinates from meters to millimeters.
    xyz = np.asarray(samples, dtype=float) * 1000

    if xyz.ndim != 3 or xyz.shape[1:] != (2, 3) or len(xyz) < 2:
        raise ValueError(
            "Expected at least two (2, 3) endpoint samples."
        )

    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite endpoint coordinates.")

    planes = {
        "XY": (0, 1),
        "XZ": (0, 2),
        "YZ": (1, 2),
    }

    if plane == "auto":
        # Select the two axes exhibiting the most motion.
        motion = np.ptp(xyz, axis=0).sum(axis=0)

        plane = max(
            planes,
            key=lambda p: motion[list(planes[p])].sum(),
        )

    if plane not in planes:
        raise ValueError("Choose XY, XZ, YZ or auto.")

    points = xyz[:, :, planes[plane]]

    # Maintain identical physical scales between both plots.
    half = max(
        1.0,
        0.65 * np.ptp(points, axis=0).max(),
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 5),
        layout="constrained",
    )

    fig.suptitle(
        f"RB5 Endpoint Trajectories  /  World {plane} Plane",
        fontsize=15,
    )

    followers = [
        ("Left follower", "#C45B0B"),
        ("Right follower", "#1666BD"),
    ]

    for k, (name, color) in enumerate(followers):
        ax = axes[k]
        path = points[:, k]

        # Center the plot around the observed trajectory.
        x, y = (path.min(axis=0) + path.max(axis=0)) / 2

        # Draw the measured endpoint trajectory.
        ax.plot(
            *path.T,
            color=color,
            linewidth=2,
        )

        # Starting position.
        ax.scatter(
            *path[0],
            s=110,
            facecolors="white",
            edgecolors=color,
            linewidths=2,
            zorder=3,
        )

        # Final position.
        ax.scatter(
            *path[-1],
            s=35,
            color=color,
            zorder=4,
        )

        ax.set(
            title=name,
            xlabel=f"{plane[0]} (mm)",
            ylabel=f"{plane[1]} (mm)",
            xlim=(x - half, x + half),
            ylim=(y - half, y + half),
            aspect="equal",
        )

        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5))

        ax.ticklabel_format(
            useOffset=False,
            style="plain",
        )

        ax.grid(color="#DFE5EC")
        ax.spines[["top", "right"]].set_visible(False)

    fig.supxlabel(
        "Open circle = start     /     Filled dot = end",
        fontsize=10,
    )

    return fig

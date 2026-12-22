"""Two-dimensional and three-dimensional Cartesian visualization."""

import numpy as np


def plot_cartesian(samples, leader_samples=None):
    """Plot RB5 endpoint trajectories.

    Input shape: (samples, 2, 3)
    Input units: meters
    Display units: millimeters
    """

    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    xyz = np.asarray(samples, dtype=float) * 1000

    if xyz.ndim != 3 or xyz.shape[1:] != (2, 3):
        raise ValueError("Expected shape (samples, 2, 3).")

    if len(xyz) < 2:
        raise ValueError("At least two samples are required.")

    if not np.isfinite(xyz).all():
        raise ValueError("Invalid Cartesian coordinates.")

    fig = plt.figure(
        figsize=(15, 8),
        layout="constrained",
    )

    fig.suptitle(
        "DASL · Leader and Follower Cartesian Trajectories",
        fontsize=16,
        fontweight="bold",
    )

    # Equal physical scale across both robots and all projections.
    # Optional RB-Y1 wrist trajectories.
    leaders = None

    if leader_samples is not None:
        leaders = np.asarray(
            leader_samples,
            dtype=float,
        ) * 1000

        if leaders.shape != xyz.shape:
            raise ValueError(
                "Leader and follower sample dimensions differ."
            )

        if not np.isfinite(leaders).all():
            raise ValueError("Invalid leader coordinates.")

    # Preserve the original eight-panel layout when
    # leader observations are not supplied.
    cols = 5 if leaders is not None else 4

    fig.set_size_inches(3.9 * cols, 8.5)

    # Use identical physical scales across all trajectories.
    span = np.ptp(xyz, axis=0).max()

    if leaders is not None:
        span = max(
            span,
            np.ptp(leaders, axis=0).max(),
        )

    half = max(1.0, 0.63 * span)

    channels = [
        ("Left", "#C55A10"),
        ("Right", "#1666BD"),
    ]

    for k, (side, color) in enumerate(channels):

        planes = ("XY", "XZ", "YZ", "XYZ", "XYZ")

        for j, plane in enumerate(planes[:cols]):

            # The final column displays the leader wrist.
            if j == 4:
                name = side + " leader"
                path = leaders[:, k]
            else:
                name = side + " follower"
                path = xyz[:, k]

            center = (
                path.min(axis=0) + path.max(axis=0)
            ) / 2

            spatial = len(plane) == 3

            ax = fig.add_subplot(
                2,
                cols,
                k * cols + j + 1,
                projection="3d" if spatial else None,
            )

            ids = ["XYZ".index(c) for c in plane]

            coords = path[:, ids].T

            # Draw the recorded trajectory.
            ax.plot(
                *coords,
                color=color,
                linewidth=2,
            )

            # Starting position.
            ax.plot(
                *coords[:, 0:1],
                "o",
                ms=10,
                mfc="white",
                mec=color,
                mew=2,
            )

            # Final position.
            ax.plot(
                *coords[:, -1:],
                "o",
                ms=5,
                color=color,
            )

            ax.set_title(
                f"{name} · {plane}",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

            # Configure physical axes.
            for dim, i in zip("xyz", ids):

                axis = getattr(ax, dim + "axis")

                axis.set_label_text(
                    "XYZ"[i] + " (mm)"
                )

                axis.set_major_locator(
                    MaxNLocator(4)
                )

                getattr(ax, f"set_{dim}lim")(
                    center[i] - half,
                    center[i] + half,
                )

            ax.ticklabel_format(
                useOffset=False,
                style="plain",
            )

            ax.tick_params(labelsize=8)

            if spatial:
                ax.set_box_aspect((1, 1, 1))
                ax.view_init(25, -55)

            else:
                ax.set_aspect("equal")
                ax.grid(color="#DAE2EC")

    fig.supxlabel(
        "Open circle = start     •     Filled dot = end",
        fontsize=10,
    )

    return fig

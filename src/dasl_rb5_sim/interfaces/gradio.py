"""Reusable Gradio dashboard for DASL simulations.

The dashboard receives its state and callbacks from the
simulation. It does not own robot control or MuJoCo physics.
"""

import gradio as gr


def panel(
    *,
    home,
    names,
    joint_limits,
    commands,
    toggle_markers,
    set_layers,
    read_details,
    get_layers,
    get_status,
):
    """Build the browser interface for both virtual leaders."""

    def send(*values):
        """Submit the latest slider and clutch settings."""

        commands.put(values)

    def reset():
        """Return the simulation and sliders to their start."""

        commands.put(None)

        return [
            True,
            True,
            *home.flatten().tolist(),
        ]

    with gr.Blocks(title="DASL | Dual leaders") as app:
        gr.Markdown(
            "# DASL · Virtual RB-Y1 leaders\n"
            "Release a slider to move. Angles in degrees."
        )

        switches = []
        sliders = []

        # Place both control panels side by side so that
        # the layout matches the MuJoCo environment.
        with gr.Row():
            for k, title in enumerate(
                [
                    "Left leader · Orange",
                    "Right leader · Blue",
                ]
            ):
                with gr.Column():
                    gr.Markdown("### " + title)

                    # Each leader has its own clutch.
                    # Releasing a clutch allows its leader
                    # to move while the follower holds target.
                    switches.append(
                        gr.Checkbox(
                            value=True,
                            label="Clutch engaged",
                        )
                    )

                    for j, label in enumerate(names):
                        # Use integer-degree endpoints strictly
                        # inside the model's joint limits.
                        # This avoids browser floating-point errors.
                        import math

                        raw_min, raw_max = joint_limits[k, j]

                        # Allow the full nominal model range.
                        # Exact joint safety is checked in MuJoCo.
                        minimum = round(float(raw_min))
                        maximum = round(float(raw_max))

                        center = float(home[k, j])

                        if not minimum <= center <= maximum:
                            raise ValueError(f"Home angle outside limits: {label}")

                        sliders.append(
                            gr.Slider(
                                minimum=float(minimum),
                                maximum=float(maximum),
                                value=center,
                                step=1,
                                label=label,
                            )
                        )

        # Keep the input order consistent.
        #
        # First two values are clutch states.
        # Remaining fourteen values are joint angles.
        # Visualization controls.
        markers = gr.Checkbox(
            value=True,
            label="Show endpoint markers and trails",
        )

        markers.input(
            toggle_markers,
            inputs=markers,
            queue=False,
        )

        # Display the original RB-Y1 joint identifiers
        # beside their corresponding sliders.
        for i, slider in enumerate(sliders):
            slider.label = f"J{(i + 7) % 14}  {names[i % 7]}"

        with gr.Row():
            checks = [
                gr.Checkbox(
                    label=key,
                    value=True,
                )
                for key in get_layers()
            ]

        for check in checks:
            check.input(
                set_layers,
                inputs=checks,
                queue=False,
            )

        gr.Markdown(
            "Each hand drives its own RB5 through "
            "wrist position. The last three wrist "
            "axes rotate around that point."
        )

        # Display all 26 joint angles and the
        # selected simulation measurements.
        diagnostics = gr.Textbox(
            label="Live measurements",
            lines=14,
            interactive=False,
        )

        gr.Timer(0.25).tick(
            read_details,
            outputs=diagnostics,
            queue=False,
        )

        fields = switches + sliders

        # Send a movement request when the operator
        # releases a slider.
        for widget in sliders:
            widget.release(
                send,
                inputs=fields,
                queue=False,
            )

        # Clutch changes are transmitted immediately.
        for switch in switches:
            switch.input(
                send,
                inputs=fields,
                queue=False,
            )

        gr.Button("Reset simulation").click(
            reset,
            outputs=fields,
            queue=False,
        )

        # Display the latest simulation information.
        info = gr.Textbox(
            label="Simulation status",
            interactive=False,
            lines=4,
        )

        # Refresh the displayed measurements four
        # times per second.
        gr.Timer(0.25).tick(
            lambda: (
                get_status()
                if get_layers()["Clearance"] or "Stopped" in get_status()
                else get_status().splitlines()[0]
            ),
            outputs=info,
            queue=False,
        )

    return app

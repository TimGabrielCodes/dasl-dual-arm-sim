"""Decisions that keep transmission-disabled operation free of command connections.

The physical script uses these helpers so that, with transmission disabled:
  * no RB5 backend is constructed (constructing one opens port 5000);
  * only the active arm can ever own a backend;
  * a leader press on any other arm aborts the session rather than streaming.

Nothing here sends a command. It only decides which backends exist and which
stop would run.
"""

from dasl_rb5_sim.control.stop_dispatch import choose_stop

# Commissioning restriction: only the right follower may receive commands.
ACTIVE_ARMS = ("right",)


def command_backends(transmit, ips, make_backend, arms=ACTIVE_ARMS):
    """Backends for the arms allowed to receive commands.

    Returns {} unless transmission is enabled. Only then is make_backend called,
    and only for the arms in `arms`.
    """
    if not transmit:
        return {}
    missing = [s for s in arms if s not in ips]
    if missing:
        raise ValueError(f"no IP for active arm(s): {missing}")
    return {s: make_backend(ips[s]) for s in arms}


def check_pressed(pressed, arms=ACTIVE_ARMS):
    """Abort if any arm outside `arms` has its clutch pressed."""
    for side, is_pressed in pressed.items():
        if is_pressed and side not in arms:
            raise RuntimeError(f"{side} arm is not enabled for this test; release its clutch")


def shutdown_plan(transmit, side, error, target):
    """What the shutdown would do. None when no stream is active.

    With transmission disabled this returns the stop that would have run, and
    nothing is called.
    """
    if side is None:
        return None
    action = choose_stop(error, target)
    return action if transmit else f"dry run: {action}"

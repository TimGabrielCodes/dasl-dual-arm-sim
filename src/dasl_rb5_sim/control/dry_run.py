"""Decisions that keep transmission-disabled operation free of command connections.

The physical script uses these helpers so that, with transmission disabled:
  * no RB5 backend is constructed (constructing one opens port 5000);
  * only the active arm can ever own a backend;
  * a leader press on any other arm aborts the session rather than streaming.

Nothing here sends a command. It only decides which backends exist and which
stop would run.
"""

from dasl_rb5_sim.control.stop_dispatch import choose_stop

# Commissioning restriction: only one follower may receive commands in a run.
# The default is the right arm for dry runs only.
ARM_SELECTIONS = {"right": ("right",), "left": ("left",)}
DEFAULT_ARM = "right"
ACTIVE_ARMS = ARM_SELECTIONS[DEFAULT_ARM]


def select_active_arms(name):
    """Map a selected arm name ("right" or "left") to the arms allowed to receive commands.

    Exactly one arm is selected. Any other value is refused, so no run can
    command both followers at once.
    """
    key = str(name).strip().lower()
    if key not in ARM_SELECTIONS:
        raise ValueError(f"unknown arm selection {name!r}; use 'right' or 'left'")
    return ARM_SELECTIONS[key]


def transmission_from_env(env):
    """Return the sole selected side and its permissions before opening any connection."""
    dry = env.get("DASL_DRY_RUN", "1")
    if dry not in ("0", "1"):
        raise ValueError("DASL_DRY_RUN must be 1 (dry) or 0 (live)")
    if dry == "0" and "DASL_ARM" not in env:
        raise ValueError("Live operation requires explicit DASL_ARM=left or right")
    side, = select_active_arms(env.get("DASL_ARM", DEFAULT_ARM))
    return side, {s: dry == "0" and s == side for s in ARM_SELECTIONS}


def command_backends(transmit, ips, make_backend, arms):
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


def check_pressed(pressed, arms):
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

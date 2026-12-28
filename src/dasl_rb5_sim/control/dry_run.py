"""Decisions that keep transmission-disabled operation free of command connections.

The physical script uses these helpers so that, with transmission disabled:
  * no RB5 backend is constructed (constructing one opens port 5000);
  * only the active arm can ever own a backend;
  * a leader press on any other arm aborts the session rather than streaming.

Nothing here sends a command. It only decides which backends exist and which
stop would run.
"""

from dasl_rb5_sim.control.stop_dispatch import choose_stop

# Arm selection for a run. "right" and "left" select one follower (single-arm loop).
# "both" selects both followers for the dual-arm loop, which is transmission-locked by default
# through TRANSMIT_BY_ARM in the physical application.
ARM_SELECTIONS = {"right": ("right",), "left": ("left",), "both": ("left", "right")}
DEFAULT_ARM = "right"
ACTIVE_ARMS = ARM_SELECTIONS[DEFAULT_ARM]


def dry_run_from_env(env):
    """DASL_DRY_RUN: "1" forces a dry run (no command connection, no command sent).

    Unset, empty or "0" leaves the transmission locks in charge. Any other value is refused,
    so a typo cannot silently enable or disable transmission.
    """
    raw = str(env.get("DASL_DRY_RUN", "")).strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"DASL_DRY_RUN must be 1 or 0 (or unset), got {raw!r}")


def leader_filter_from_env(env):
    """DASL_LEADER_FILTER: "0" turns Taeuk's LeaderFilter off for comparison; "1", unset or empty keeps it on.

    Taeuk's loop always applies the filter, so on is the default. Any other value is refused.
    """
    raw = str(env.get("DASL_LEADER_FILTER", "")).strip()
    if raw in ("", "1"):
        return True
    if raw == "0":
        return False
    raise ValueError(f"DASL_LEADER_FILTER must be 1 or 0 (or unset), got {raw!r}")


def select_active_arms(name):
    """Map a selected mode ("right", "left" or "both") to the arms allowed to receive commands.

    Any other value is refused.
    """
    key = str(name).strip().lower()
    if key not in ARM_SELECTIONS:
        raise ValueError(f"unknown arm selection {name!r}; use 'right', 'left' or 'both'")
    return ARM_SELECTIONS[key]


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

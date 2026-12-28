"""Late-cycle recovery policy, after Taeuk's teleop/loop.py (late check, step 5).

Disabled by default. With the policy disabled, every late cycle stops the run, exactly as before.

With the policy enabled, a late cycle does not move the arm. The frozen target is sent again with
a zero increment (Taeuk: "target frozen"), and the stream continues. The counter counts consecutive
late cycles and the run stops when the count reaches max_consecutive_late (Taeuk: 3).

The policy only decides between "hold" and "stop". It does not run any safety check. The caller
keeps every other check (clutch release, telemetry freshness, controller faults, interlock,
collision and envelope validation of the planned step, the planning budget) and enforces them
before any hold is sent.
"""

from __future__ import annotations

from dataclasses import dataclass

HOLD = "hold"
STOP = "stop"


@dataclass(frozen=True)
class LateRecoveryConfig:
    enabled: bool = False
    max_consecutive_late: int = 3

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a bool")
        if (isinstance(self.max_consecutive_late, bool) or not isinstance(self.max_consecutive_late, int)
                or self.max_consecutive_late < 1):
            raise ValueError("max_consecutive_late must be an integer >= 1")


DEFAULT_LATE_RECOVERY = LateRecoveryConfig()


class LateCycleCounter:
    """Consecutive late-cycle count for one servo stream. Create a new one per stream."""

    def __init__(self, config: LateRecoveryConfig = DEFAULT_LATE_RECOVERY):
        self.config = config
        self.consecutive = 0
        self.holds_sent = 0

    def on_late(self) -> str:
        """Record one late cycle. Returns HOLD (freeze and resend) or STOP."""
        if not self.config.enabled:
            return STOP
        self.consecutive += 1
        if self.consecutive >= self.config.max_consecutive_late:
            return STOP
        return HOLD

    def on_transmitted_on_time(self) -> None:
        """A cycle that sent a planned (not held) target on time ends the late run."""
        self.consecutive = 0

    def on_hold_sent(self) -> None:
        self.holds_sent += 1


# Timing policy for the in-cycle budget. Offline-selectable only: the production hardware object
# has no timing_policy attribute, so every physical run uses the default.
#   TIMING_OUR_BUDGET: a cycle whose work exceeds the 20 ms period is aborted (current behaviour).
#   TIMING_TAEUK: Taeuk's scheduling; no in-cycle abort. Lateness is governed only by the 30 ms
#   send gap, the late-cycle counter and the gate.
TIMING_OUR_BUDGET = "our_20ms_budget"
TIMING_TAEUK = "taeuk_gap_only"
TIMING_POLICIES = (TIMING_OUR_BUDGET, TIMING_TAEUK)
DEFAULT_TIMING_POLICY = TIMING_OUR_BUDGET


def check_timing_policy(policy):
    if policy not in TIMING_POLICIES:
        raise ValueError(f"unknown timing policy {policy!r}; use one of {TIMING_POLICIES}")
    return policy


def recovery_config_from_env(env):
    """Late-cycle recovery from DASL_LATE_RECOVERY. Unset, or 0/off/false, keeps it disabled.

    Only 1/on/true enables it. Any other value is refused, so a typo cannot enable recovery.
    """
    raw = str(env.get("DASL_LATE_RECOVERY", "0")).strip().lower()
    if raw in ("", "0", "off", "false"):
        enabled = False
    elif raw in ("1", "on", "true"):
        enabled = True
    else:
        raise ValueError(f"DASL_LATE_RECOVERY must be 0 or 1; got {raw!r}")
    return LateRecoveryConfig(enabled=enabled, max_consecutive_late=3)


def timing_policy_from_env(env):
    """Timing policy from DASL_TIMING_POLICY. Unset keeps the strict default (our 20 ms budget)."""
    return check_timing_policy(str(env.get("DASL_TIMING_POLICY", DEFAULT_TIMING_POLICY)).strip().lower())


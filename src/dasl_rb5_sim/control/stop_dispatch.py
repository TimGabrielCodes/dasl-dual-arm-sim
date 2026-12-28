"""Clean-exit versus fault-stop dispatch for an active servo stream.

Mirrors the finally block in external teleop/__main__.py: a clean exit with a
commanded target ends servo mode normally (RB5.end_streaming: hold, then
move_speed_j(0), then wait); any error, or a clean exit before a target
exists, uses RB5.emergency_stop (task_stop, then wait).

Both calls belong to Taeuk's RB5 wrapper. This module only chooses between
them and never sends a command of its own.
"""

END_STREAMING = "end_streaming"
EMERGENCY_STOP = "emergency_stop"


def choose_stop(error, target):
    """Taeuk's rule: normal end only for a clean exit with a target."""
    if error is None and target is not None:
        return END_STREAMING
    return EMERGENCY_STOP


def stop_servo_stream(rb5, error, target, rpy, hold_s, period_s):
    """Run the chosen stop on Taeuk's RB5 wrapper. Returns the action taken.

    Exceptions from the stop itself are not swallowed; the caller reports them.
    """
    action = choose_stop(error, target)
    if action == END_STREAMING:
        rb5.end_streaming(target, rpy, hold_s, period_s)
    else:
        rb5.emergency_stop()
    return action


class ServoStreamState:
    """Which arm is streaming and its last commanded target.

    The shutdown stop is chosen from this state, so it must never hold a target
    that a stop request has already invalidated. release() clears the target
    before the stop is requested. The side is cleared only after the stop is
    confirmed, so a failed or interrupted release still ends in emergency_stop.
    """

    def __init__(self):
        self.side = None
        self.target = None

    def release(self, stop_side):
        """Stop the active stream. stop_side(side) may raise; then side stays set."""
        self.target = None
        if self.side is None:
            return
        stop_side(self.side)
        self.side = None

    def shutdown(self, backends, error, rpy, hold_s, period_s):
        """Run the dispatch for a stream still active at exit. None when idle."""
        if self.side is None:
            return None
        return stop_servo_stream(
            backends[self.side], error, self.target, rpy[self.side], hold_s, period_s,
        )

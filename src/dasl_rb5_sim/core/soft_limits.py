"""Reusable bounded search for safe simulation motion.

The evaluator must be side-effect-free with respect to accepted
simulation state. Each evaluation should use isolated controller
and MuJoCo candidate states.

This helper searches only along the current motion segment.
It does not guarantee global reachability or continuous-path safety.
"""

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class MotionRejected(ValueError):
    """A candidate motion violates a recoverable safety constraint."""


@dataclass(frozen=True)
class MotionResult(Generic[T]):
    """The result of searching along a requested motion step."""

    fraction: float
    candidate: T
    limited: bool
    warning: str | None


def find_safe_step(
    evaluate: Callable[[float], T],
    *,
    iterations: int = 12,
    minimum_fraction: float = 1e-5,
) -> MotionResult[T]:
    """Find the largest validated prefix of a motion step.

    evaluate(fraction) must:
      * create an isolated candidate;
      * validate all relevant joint and clearance constraints;
      * return the complete candidate on success;
      * raise MotionRejected for a recoverable limit violation.

    A failure at fraction zero means the starting configuration
    is invalid and is propagated rather than ignored.

    The search assumes validity is monotonic along the tested
    segment. A separate path validator is required before this
    can be treated as a continuous-path safety guarantee.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")

    if not 0.0 < minimum_fraction < 1.0:
        raise ValueError("minimum_fraction must be between 0 and 1")

    # Verify that the currently accepted starting pose is valid.
    baseline = evaluate(0.0)

    try:
        full = evaluate(1.0)
    except MotionRejected as error:
        warning = str(error)
    else:
        return MotionResult(
            fraction=1.0,
            candidate=full,
            limited=False,
            warning=None,
        )

    low = 0.0
    high = 1.0
    accepted = baseline

    for _ in range(iterations):
        midpoint = (low + high) / 2.0

        try:
            candidate = evaluate(midpoint)
        except MotionRejected:
            high = midpoint
        else:
            low = midpoint
            accepted = candidate

    # A tiny accepted fraction may be below useful motion
    # resolution. In that case retain the starting pose.
    if low < minimum_fraction:
        low = 0.0
        accepted = baseline

    return MotionResult(
        fraction=low,
        candidate=accepted,
        limited=True,
        warning=warning,
    )

import time

import numpy as np

from dasl_rb5_sim.hardware.physical_follower import PhysicalFollowerPreview


def test_matching_pose():
    preview = PhysicalFollowerPreview()
    q = np.deg2rad([0, -40, -80, 10, 20, 30])

    result = preview.compare(
        "left", q, q,
        measurement_timestamp=time.monotonic(),
    )

    assert result.ready
    assert result.max_error_deg < 1e-8


def test_right_j5_offset_is_detected():
    preview = PhysicalFollowerPreview()

    measured = np.deg2rad([156, 77, 85, -68, -8.756, -163])
    target = measured.copy()
    target[4] = np.deg2rad(-30)

    result = preview.compare(
        "right", target, measured,
        measurement_timestamp=time.monotonic(),
    )

    assert not result.ready
    assert abs(result.error_deg[4]) > 20


def test_stale_measurement_is_rejected():
    preview = PhysicalFollowerPreview()
    q = np.zeros(6)

    result = preview.compare(
        "left", q, q,
        measurement_timestamp=time.monotonic() - 1,
    )

    assert not result.ready


def test_invalid_joint_count_is_rejected():
    preview = PhysicalFollowerPreview()

    try:
        preview.compare(
            "left", np.zeros(5), np.zeros(6),
            measurement_timestamp=time.monotonic(),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

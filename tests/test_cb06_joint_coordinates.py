"""Tests for read-only CB06 angle representation."""

import numpy as np
import pytest

from dasl_rb5_sim.hardware.joint_coordinates import (
    wrap_degrees,
    cb06_to_simulation_radians,
)


def test_left_physical_pose():
    raw = np.array([
        198.097, -48.579, -82.449,
        -40.246, 18.468, 238.430,
    ])

    expected = np.array([
        -161.903, -48.579, -82.449,
        -40.246, 18.468, -121.570,
    ])

    np.testing.assert_allclose(
        wrap_degrees(raw), expected, atol=1e-8
    )


def test_right_physical_pose():
    raw = np.array([
        156.057, 77.485, 85.334,
        291.735, 351.244, -163.400,
    ])

    expected = np.array([
        156.057, 77.485, 85.334,
        -68.265, -8.756, -163.400,
    ])

    np.testing.assert_allclose(
        wrap_degrees(raw), expected, atol=1e-8
    )


def test_conversion_to_radians():
    raw = np.array([0, 90, 180, 270, 360, -90])

    expected = np.deg2rad([
        0, 90, -180, -90, 0, -90
    ])

    np.testing.assert_allclose(
        cb06_to_simulation_radians(raw),
        expected,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "invalid",
    [
        [0, 1, 2],
        [0, 1, 2, 3, 4, np.nan],
        [0, 1, 2, 3, 4, np.inf],
    ],
)
def test_invalid_measurements_rejected(invalid):
    with pytest.raises(ValueError):
        wrap_degrees(invalid)


def test_raw_measurements_preserved():
    raw = np.array([198, 0, 0, 0, 0, 238.43])
    original = raw.copy()

    wrap_degrees(raw)

    np.testing.assert_array_equal(raw, original)

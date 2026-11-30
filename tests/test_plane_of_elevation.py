import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from shoulder_kinematics.kinematics import (
    calculate_elevation,
    calculate_plane_of_elevation,
    is_arm_in_allowed_plane,
)
from shoulder_kinematics.rotations import relative_rotation


def arm_pose(side, elevation, plane):
    # Build a direction independently from the output angle formula.
    theta, alpha = np.deg2rad([elevation, plane])
    direction = [
        np.sin(theta) * np.sin(alpha),
        side * np.sin(theta) * np.cos(alpha),
        -np.cos(theta),
    ]
    orientation, _ = Rotation.align_vectors(direction, [0, 0, -1])
    return orientation.as_matrix()


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("elevation", [30, 90, 150])
@pytest.mark.parametrize("plane", [-90, -15, 0, 30, 45, 60, 90, 135])
def test_plane_is_side_consistent_and_independent_of_elevation(side, elevation, plane):
    # Sideways, forward and backward planes must work equally on both arms.
    pose = arm_pose(side, elevation, plane)

    assert np.isclose(calculate_elevation(pose), elevation)
    assert np.isclose(calculate_plane_of_elevation(pose, side), plane)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("plane, allowed", [
    (-1, False), (0, True), (30, True), (45, True), (46, False), (90, False), (180, False)
])
def test_exercise_plane_range(side, plane, allowed):
    # Check the specified inclusive range, including just outside its boundaries.
    assert is_arm_in_allowed_plane(arm_pose(side, 90, plane), side) is allowed


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("elevation", [0, 5, 10, 170, 175, 180])
def test_near_vertical_plane_is_unavailable(side, elevation):
    # A vertical or nearly vertical arm cannot give a reliable movement plane.
    pose = arm_pose(side, elevation, 30)

    assert calculate_plane_of_elevation(pose, side) is None
    assert is_arm_in_allowed_plane(pose, side) is None


def test_vertical_margin_is_configurable():
    # A project can choose a smaller guard without changing the 0-to-45-degree range.
    pose = arm_pose(-1, 7, 30)

    assert calculate_plane_of_elevation(pose, -1) is None
    assert np.isclose(calculate_plane_of_elevation(pose, -1, 5), 30)


def test_plane_cancels_common_motion_and_ignores_axial_twist():
    # Shared body motion and local humeral twist preserve the exercise plane.
    pose = arm_pose(-1, 70, 35)
    motion = Rotation.from_euler("xyz", [20, -30, 40], degrees=True).as_matrix()
    twist = Rotation.from_euler("z", 80, degrees=True).as_matrix()
    relative = relative_rotation(motion, motion @ pose @ twist)

    assert np.isclose(calculate_plane_of_elevation(relative, -1), 35)
    assert is_arm_in_allowed_plane(relative, -1) is True


@pytest.mark.parametrize("side", [0, 2])
def test_invalid_side_is_rejected(side):
    with pytest.raises(ValueError):
        calculate_plane_of_elevation(np.eye(3), side)


@pytest.mark.parametrize("margin", [-1, 90, np.nan])
def test_invalid_margin_is_rejected(margin):
    with pytest.raises(ValueError):
        calculate_plane_of_elevation(np.eye(3), -1, margin)

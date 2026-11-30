import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from shoulder_kinematics.kinematics import calculate_clavicle_elevation
from shoulder_kinematics.rotations import relative_rotation


def clavicle_pose(side, elevation):
    # In neutral, local +X points outward: -Y on the right and +Y on the left.
    neutral = Rotation.from_euler("z", side * 90, degrees=True).as_matrix()
    raise_rotation = Rotation.from_euler(
        "x", side * elevation, degrees=True
    ).as_matrix()
    return raise_rotation @ neutral


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("elevation", [0, 10, -10, 90, -90])
def test_clavicle_elevation_for_known_poses(side, elevation):
    # Check upward and downward elevations, including horizontal and vertical limits.
    clavicle = clavicle_pose(side, elevation)
    relative = relative_rotation(np.eye(3), clavicle)

    assert np.isclose(calculate_clavicle_elevation(relative), elevation)


@pytest.mark.parametrize("side", [-1, 1])
def test_clavicle_elevation_change_from_rest(side):
    # A resting elevation of 5 degrees and a later 15-degree pose give a 10-degree rise.
    rest = calculate_clavicle_elevation(clavicle_pose(side, 5))
    current = calculate_clavicle_elevation(clavicle_pose(side, 15))

    assert np.isclose(current - rest, 10.0)


def test_clavicle_elevation_cancels_common_torso_motion():
    # A shared rotation about several world axes must preserve clavicle elevation.
    trunk = np.eye(3)
    clavicle = clavicle_pose(-1, 12)
    motion = Rotation.from_euler("xyz", [20, 30, 40], degrees=True).as_matrix()

    before = relative_rotation(trunk, clavicle)
    after = relative_rotation(motion @ trunk, motion @ clavicle)

    np.testing.assert_allclose(after, before, atol=1e-12)
    assert np.isclose(calculate_clavicle_elevation(after), 12.0)


def test_clavicle_elevation_with_separate_world_heading():
    # Map the clavicle filter world into the torso filter world before taking the relative rotation.
    trunk = Rotation.from_euler("y", 25, degrees=True).as_matrix()
    expected_relative = clavicle_pose(-1, 10)
    alignment = Rotation.from_euler("z", 35, degrees=True).as_matrix()
    clavicle_in_own_world = alignment.T @ trunk @ expected_relative

    relative = relative_rotation(trunk, alignment @ clavicle_in_own_world)

    np.testing.assert_allclose(relative, expected_relative, atol=1e-12)
    assert np.isclose(calculate_clavicle_elevation(relative), 10.0)


def test_clavicle_elevation_ignores_twist_about_long_axis():
    # Twist around local +X changes the transverse axes but keeps elevation unchanged.
    pose = clavicle_pose(-1, 10)
    twist = Rotation.from_euler("x", 45, degrees=True).as_matrix()

    assert np.isclose(calculate_clavicle_elevation(pose @ twist), 10.0)

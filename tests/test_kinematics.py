import numpy as np
from scipy.spatial.transform import Rotation

from shoulder_kinematics.rotations import (
    rotation_y,
    relative_rotation,
)
from shoulder_kinematics.kinematics import calculate_elevation, calculate_torso_tilt


def test_arm_at_rest():
    trunk = np.eye(3)
    arm = np.eye(3)

    relative = relative_rotation(trunk, arm)

    assert np.isclose(calculate_elevation(relative), 0.0)


def test_arm_at_90_degrees():
    trunk = np.eye(3)
    arm = rotation_y(90)

    relative = relative_rotation(trunk, arm)

    assert np.isclose(calculate_elevation(relative), 90.0)


def test_arm_at_180_degrees():
    trunk = np.eye(3)
    arm = rotation_y(180)

    relative = relative_rotation(trunk, arm)

    assert np.isclose(calculate_elevation(relative), 180.0)


def test_relative_rotation_with_torso_lean():
    # Reproduce the LaTeX example: 90 degrees at the arm minus 30 at the torso.
    trunk = rotation_y(30)
    arm = rotation_y(90)

    relative = relative_rotation(trunk, arm)

    np.testing.assert_allclose(relative, rotation_y(60), atol=1e-12)
    assert np.isclose(calculate_elevation(relative), 60.0)


def test_relative_rotation_cancels_shared_world_motion():
    # A shared world rotation leaves the arm orientation relative to the torso unchanged.
    trunk = rotation_y(30)
    arm = rotation_y(90)
    world_rotation = Rotation.from_euler("z", 40, degrees=True).as_matrix()

    relative = relative_rotation(trunk, arm)
    rotated_relative = relative_rotation(world_rotation @ trunk, world_rotation @ arm)

    np.testing.assert_allclose(rotated_relative, relative, atol=1e-12)


def test_forward_raise_checks_direction_and_elevation():
    # A forward raise points the distal humerus toward +x at 60 degrees from trunk-down.
    trunk = np.eye(3)
    arm = rotation_y(-60)

    relative = relative_rotation(trunk, arm)
    direction = relative @ np.array([0.0, 0.0, -1.0])

    np.testing.assert_allclose(direction, [np.sqrt(3) / 2, 0.0, -0.5], atol=1e-12)
    assert np.isclose(calculate_elevation(relative), 60.0)


def test_torso_tilt_measures_lean_from_reference():
    # A further 30-degree lean is measured from the starting posture.
    reference = rotation_y(10)
    trunk = rotation_y(40)

    assert np.isclose(calculate_torso_tilt(reference, trunk), 30.0)


def test_torso_tilt_ignores_upright_turn():
    # Turning around world up leaves the torso's up direction unchanged.
    reference = np.eye(3)
    trunk = Rotation.from_euler("z", 45, degrees=True).as_matrix()

    assert np.isclose(calculate_torso_tilt(reference, trunk), 0.0)


def test_torso_lean_with_arm_fixed_relative_to_trunk():
    # Leaning both segments changes torso tilt while preserving arm orientation.
    reference = np.eye(3)
    arm_at_start = rotation_y(-60)
    trunk = rotation_y(30)
    arm = trunk @ arm_at_start

    relative_at_start = relative_rotation(reference, arm_at_start)
    relative = relative_rotation(trunk, arm)

    assert np.isclose(calculate_torso_tilt(reference, trunk), 30.0)
    np.testing.assert_allclose(relative, relative_at_start, atol=1e-12)

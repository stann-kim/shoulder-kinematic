import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from shoulder_kinematics.calibration import (
    apply_mounting_calibration,
    calculate_mounting_calibration,
)
from shoulder_kinematics.kinematics import (
    calculate_clavicle_elevation,
    calculate_elevation,
    calculate_torso_tilt,
)
from shoulder_kinematics.rotations import relative_rotation, rotation_y


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("separate_worlds", [False, True])
def test_three_imu_motion_with_different_mountings(side, separate_worlds):
    # Use different mounting angles about several axes to catch transpose/order errors.
    mountings = Rotation.from_euler(
        "xyz", [[23, -17, 41], [-31, 14, 62], [11, 37, -26]], degrees=True
    ).as_matrix()
    headings = [0, 35, -50] if separate_worlds else [0, 0, 0]
    alignments = [
        Rotation.from_euler("z", heading, degrees=True).as_matrix()
        for heading in headings
    ]
    start = Rotation.from_euler("z", 27, degrees=True).as_matrix()
    clavicle_neutral = Rotation.from_euler("z", side * 90, degrees=True).as_matrix()

    # The neutral clavicle is already raised 5 degrees, unlike the arm and torso frames.
    clavicle_rest = (
        Rotation.from_euler("x", side * 5, degrees=True).as_matrix() @ clavicle_neutral
    )
    references = [start, start, start @ clavicle_rest]
    calibrations = []
    for reference, mounting, alignment in zip(references, mountings, alignments):
        reference_in_filter_world = alignment.T @ reference
        sensor_reference = reference_in_filter_world @ mounting.T
        calibrations.append(
            calculate_mounting_calibration(sensor_reference, reference_in_filter_world)
        )

    # Rest, combined motion, and a further torso lean with fixed relative segment poses.
    for lean, arm_elevation, clavicle_elevation in [(0, 0, 5), (20, 60, 15), (35, 60, 15)]:
        torso = start @ rotation_y(lean)
        arm_relative = rotation_y(-arm_elevation)
        clavicle_relative = (
            Rotation.from_euler("x", side * clavicle_elevation, degrees=True).as_matrix()
            @ clavicle_neutral
        )
        truths = [torso, torso @ arm_relative, torso @ clavicle_relative]
        recovered = []
        for truth, mounting, calibration, alignment in zip(
            truths, mountings, calibrations, alignments
        ):
            # The filter sees the board orientation in its own world frame.
            sensor = alignment.T @ truth @ mounting.T
            segment = apply_mounting_calibration(sensor, calibration)
            recovered.append(alignment @ segment)
        for result, truth in zip(recovered, truths):
            np.testing.assert_allclose(result, truth, atol=1e-12)

        measured_arm = relative_rotation(recovered[0], recovered[1])
        measured_clavicle = relative_rotation(recovered[0], recovered[2])
        np.testing.assert_allclose(measured_arm, arm_relative, atol=1e-12)
        np.testing.assert_allclose(measured_clavicle, clavicle_relative, atol=1e-12)
        assert np.isclose(calculate_torso_tilt(start, recovered[0]), lean)
        assert np.isclose(calculate_elevation(measured_arm), arm_elevation)
        elevation = calculate_clavicle_elevation(measured_clavicle)
        assert np.isclose(elevation, clavicle_elevation)
        assert np.isclose(elevation - 5, clavicle_elevation - 5)


def test_apply_mounting_calibration_to_recording():
    # The same fixed mounting must work on a whole recording and single samples.
    mounting = Rotation.from_euler("xyz", [21, -32, 17], degrees=True).as_matrix()
    segments = Rotation.from_euler(
        "xyz", [[0, 0, 25], [10, 30, 40], [-15, 45, 70]], degrees=True
    ).as_matrix()
    sensors = segments @ mounting.T
    calibration = calculate_mounting_calibration(sensors[0], segments[0])

    recovered = apply_mounting_calibration(sensors, calibration)

    np.testing.assert_allclose(recovered, segments, atol=1e-12)


@pytest.mark.parametrize("invalid", [
    np.zeros((3, 3)), np.diag([1, 1, -1]), np.full((3, 3), np.nan), np.eye(4)
])
def test_calibration_rejects_invalid_reference(invalid):
    # A malformed reference must fail instead of creating a misleading mounting rotation.
    with pytest.raises(ValueError):
        calculate_mounting_calibration(invalid, np.eye(3))

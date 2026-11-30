import numpy as np
from scipy.spatial.transform import Rotation

from shoulder_kinematics.sensor_fusion import estimate_sensor_rotations


def test_mahony_recovers_known_sensor_rotation():
    # Simulate a board tilting 30 degrees about +Y in one second at 100 Hz.
    timestamps = np.linspace(0.0, 1.0, 101)
    expected = Rotation.from_euler("y", 30.0 * timestamps[:, None], degrees=True)
    gyro = np.tile(np.deg2rad([0.0, 30.0, 0.0]), (timestamps.size, 1))
    acceleration = expected.inv().apply([0.0, 0.0, 9.81])

    estimated = estimate_sensor_rotations(timestamps, gyro, acceleration, np.eye(3))
    error = expected.inv() * Rotation.from_matrix(estimated)

    # Compare the full orientation so a reversed tilt cannot pass.
    assert np.max(np.rad2deg(error.magnitude())) < 0.3


def test_mahony_accelerometer_corrects_initial_tilt_error():
    # Start the estimate 8 degrees off while the simulated sensor keeps turning.
    timestamps = np.linspace(0.0, 3.0, 301)
    expected = Rotation.from_euler("y", 10.0 * timestamps[:, None], degrees=True)
    gyro = np.tile(np.deg2rad([0.0, 10.0, 0.0]), (timestamps.size, 1))
    acceleration = expected.inv().apply([0.0, 0.0, 9.81])
    initial = Rotation.from_euler("y", 8.0, degrees=True).as_matrix()

    estimated = estimate_sensor_rotations(timestamps, gyro, acceleration, initial)
    error_degrees = np.rad2deg((expected.inv() * Rotation.from_matrix(estimated)).magnitude())

    assert np.isclose(error_degrees[0], 8.0)
    assert error_degrees[-1] < 2.0

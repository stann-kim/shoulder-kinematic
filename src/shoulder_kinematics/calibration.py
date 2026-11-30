"""Map sensor-fusion orientations to calibrated anatomical segment frames."""

import numpy as np


def _rotation_matrices(value: np.ndarray) -> np.ndarray:
    matrices = np.asarray(value, dtype=float)
    if matrices.ndim not in (2, 3) or matrices.shape[-2:] != (3, 3):
        raise ValueError("Expected a 3x3 rotation or an array of N 3x3 rotations.")
    if not np.all(np.isfinite(matrices)):
        raise ValueError("Rotation matrices must contain finite values.")
    products = np.swapaxes(matrices, -1, -2) @ matrices
    if not np.allclose(products, np.eye(3), atol=1e-6, rtol=0.0):
        raise ValueError("Rotation matrices must be orthonormal.")
    if not np.allclose(np.linalg.det(matrices), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("Rotation matrices must have determinant +1.")
    return matrices


def calculate_mounting_calibration(
    sensor_reference: np.ndarray,
    segment_reference: np.ndarray,
) -> np.ndarray:
    """Return Q mapping segment coordinates into the attached sensor frame.

    Both inputs are single 3x3 orientations in the SAME filter world at the
    calibration time. The segment reference must specify all three anatomical
    axes. A gravity reading or an unspecified resting pose does not establish
    that reference. Each torso, arm, and clavicle sensor needs its own Q.

    Implements Q = sensor_reference.T @ segment_reference. Q remains fixed
    while the mounting remains fixed.
    """
    sensor = _rotation_matrices(sensor_reference)
    segment = _rotation_matrices(segment_reference)
    if sensor.shape != (3, 3) or segment.shape != (3, 3):
        raise ValueError("Calibration requires one sensor and one segment reference.")
    return sensor.T @ segment


def apply_mounting_calibration(
    sensor_rotation: np.ndarray,
    mounting_rotation: np.ndarray,
) -> np.ndarray:
    """Return segment-to-world orientations using R_segment = R_sensor @ Q.

    Accept one sensor orientation or an array of N orientations. The result
    stays in that sensor filter's world frame; apply world-heading alignment
    before comparing segments whose filters use different world frames.
    """
    sensor = _rotation_matrices(sensor_rotation)
    mounting = _rotation_matrices(mounting_rotation)
    if mounting.shape != (3, 3):
        raise ValueError("Expected one fixed 3x3 mounting rotation.")
    return sensor @ mounting

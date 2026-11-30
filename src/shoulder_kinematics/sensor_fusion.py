import numpy as np
from ahrs.filters import Mahony
from scipy.spatial.transform import Rotation


def estimate_sensor_rotations(
    timestamps: np.ndarray,
    gyro: np.ndarray,
    acceleration: np.ndarray,
    initial_rotation: np.ndarray,
) -> np.ndarray:
    """Estimate sensor-to-world rotations for one IMU recording.

    Timestamps are in seconds, gyro in rad/s, and acceleration in m/s².
    Each measurement row contains X, Y, Z in sensor coordinates. The supplied
    sensor-to-world rotation is the estimate at the first timestamp.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    gyro = np.asarray(gyro, dtype=float)
    acceleration = np.asarray(acceleration, dtype=float)
    if timestamps.ndim != 1 or not timestamps.size:
        raise ValueError("Expected a nonempty one-dimensional timestamp array.")
    if gyro.shape != (timestamps.size, 3) or acceleration.shape != gyro.shape:
        raise ValueError("Expected one XYZ gyro and accelerometer sample per timestamp.")

    steps = np.diff(timestamps)
    if not np.all(np.isfinite(timestamps)) or np.any(steps <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing.")
    if not np.all(np.isfinite(gyro)) or not np.all(np.isfinite(acceleration)):
        raise ValueError("IMU measurements must be finite.")

    orientation = Rotation.from_matrix(initial_rotation)
    # Mahony uses scalar-first quaternions, while SciPy defaults to scalar-last.
    x, y, z, w = orientation.as_quat()
    quaternions = np.empty((timestamps.size, 4))
    quaternions[0] = [w, x, y, z]

    fusion = Mahony()
    for index, dt in enumerate(steps, start=1):
        quaternions[index] = fusion.updateIMU(
            quaternions[index - 1], gyro[index], acceleration[index], dt=dt
        )

    return Rotation.from_quat(quaternions[:, [1, 2, 3, 0]]).as_matrix()

import numpy as np
from ahrs.filters import Mahony
from scipy.spatial.transform import Rotation


class StreamingMahony:
    """Incrementally estimate one board's sensor-to-world orientation.

    Use fresh samples, device timestamps in seconds, gyro in rad/s and
    acceleration in m/s². The initial rotation describes the first sample.
    """

    def __init__(self, initial_rotation: np.ndarray):
        initial = np.asarray(initial_rotation, dtype=float)
        if initial.shape != (3, 3) or not np.isfinite(initial).all():
            raise ValueError("Initial orientation must be a finite 3x3 rotation.")
        if not np.allclose(initial.T @ initial, np.eye(3), atol=1e-6, rtol=0):
            raise ValueError("Initial orientation must be orthonormal.")
        if not np.isclose(np.linalg.det(initial), 1, atol=1e-6, rtol=0):
            raise ValueError("Initial orientation must have determinant +1.")
        x, y, z, w = Rotation.from_matrix(initial).as_quat()
        self.quaternion = np.array([w, x, y, z])
        self.timestamp = None
        self.filter = Mahony()

    def update(self, timestamp, gyro, acceleration) -> np.ndarray:
        gyro = np.asarray(gyro, dtype=float)
        acceleration = np.asarray(acceleration, dtype=float)
        if gyro.shape != (3,) or acceleration.shape != (3,):
            raise ValueError("Each sample must have XYZ gyro and acceleration vectors.")
        if not np.isfinite(timestamp) or not np.isfinite(gyro).all() or not np.isfinite(acceleration).all():
            raise ValueError("Samples and timestamps must be finite.")
        if self.timestamp is not None:
            if timestamp <= self.timestamp:
                raise ValueError("Device timestamps must be strictly increasing.")
            self.quaternion = self.filter.updateIMU(
                self.quaternion, gyro, acceleration, dt=timestamp - self.timestamp
            )
        self.timestamp = float(timestamp)
        return Rotation.from_quat(self.quaternion[[1, 2, 3, 0]]).as_matrix()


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

    tracker = StreamingMahony(initial_rotation)
    return np.array([
        tracker.update(time, angular_rate, force)
        for time, angular_rate, force in zip(timestamps, gyro, acceleration, strict=True)
    ])

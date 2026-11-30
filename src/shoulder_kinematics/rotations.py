import numpy as np
from scipy.spatial.transform import Rotation


def rotation_y(angle_degrees: float) -> np.ndarray:
    """Rotation around the Y axis."""
    return Rotation.from_euler(
        "y", angle_degrees, degrees=True
    ).as_matrix()


def relative_rotation(
    trunk_rotation: np.ndarray,
    arm_rotation: np.ndarray,
) -> np.ndarray:
    """Arm orientation relative to trunk, assuming a common world frame."""
    return trunk_rotation.T @ arm_rotation
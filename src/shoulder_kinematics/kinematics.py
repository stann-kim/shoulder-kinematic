import numpy as np


def calculate_elevation(relative_rotation: np.ndarray) -> float:
    """Calculate humeral elevation in degrees."""
    arm_axis = np.array([0.0, 0.0, -1.0])

    direction = relative_rotation @ arm_axis

    elevation = np.arctan2(
        np.linalg.norm(direction[:2]),
        -direction[2],
    )

    return float(np.degrees(elevation))


def calculate_torso_tilt(
    reference_rotation: np.ndarray,
    trunk_rotation: np.ndarray,
) -> float:
    """Return unsigned tilt from the reference torso posture in degrees.

    Both rotations map torso coordinates to the same world frame.
    """
    up_in_reference = reference_rotation.T @ trunk_rotation[:, 2]
    tilt = np.arctan2(np.linalg.norm(up_in_reference[:2]), up_in_reference[2])
    return float(np.degrees(tilt))


def calculate_clavicle_elevation(relative_rotation: np.ndarray) -> float:
    """Return signed clavicle elevation above the torso horizontal in degrees.

    The rotation maps calibrated clavicle coordinates into torso coordinates.
    The clavicle's local +X axis points from the sternum toward the shoulder,
    on either side. Positive elevation is upward; negative is downward.
    """
    direction = relative_rotation[:, 0]
    elevation = np.arctan2(direction[2], np.linalg.norm(direction[:2]))
    return float(np.degrees(elevation))


def calculate_plane_of_elevation(
    relative_rotation: np.ndarray,
    side: int,
    vertical_margin_degrees: float = 10.0,
) -> float | None:
    """Return the arm's plane in degrees, or None near either vertical direction.

    Use a calibrated arm-to-torso rotation. Side is -1 for right, +1 for left.
    Zero is laterally outward, +90 is forward, and negative is backward.
    The returned signed angle lies in [-180, 180].

    The plane is suppressed within vertical_margin_degrees of hanging or
    overhead. The default 10-degree margin is an adjustable numerical guard,
    not a clinical threshold. Axial humeral rotation does not affect this angle.
    """
    if side not in (-1, 1):
        raise ValueError("Side must be -1 for the right arm or +1 for the left.")
    if not np.isfinite(vertical_margin_degrees) or not 0 <= vertical_margin_degrees < 90:
        raise ValueError("Vertical margin must be finite and in [0, 90) degrees.")
    rotation = np.asarray(relative_rotation, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("Expected a finite 3x3 calibrated relative rotation.")

    # Local -Z points toward the elbow; +X is forward and +Y is patient left.
    direction = -rotation[:, 2]
    horizontal = np.linalg.norm(direction[:2])
    vertical_limit = np.sin(np.deg2rad(vertical_margin_degrees))
    if horizontal <= vertical_limit + 1e-12:
        return None
    return float(np.rad2deg(np.arctan2(direction[0], side * direction[1])))


def is_arm_in_allowed_plane(
    relative_rotation: np.ndarray,
    side: int,
    vertical_margin_degrees: float = 10.0,
) -> bool | None:
    """Check the exercise's inclusive 0-to-45-degree forward plane range.

    Return None when the plane cannot be assessed near hanging or overhead.
    This checks the exercise's geometric range, not clavicular compensation.
    """
    plane = calculate_plane_of_elevation(relative_rotation, side, vertical_margin_degrees)
    if plane is None:
        return None
    # Allow only floating-point rounding at the two range boundaries.
    return bool(-1e-9 <= plane <= 45.0 + 1e-9)

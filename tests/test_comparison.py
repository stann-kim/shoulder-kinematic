import numpy as np

from shoulder_kinematics.comparison import simulate_arm_raise


def test_synthetic_arm_raise_matches_expected_elevation():
    # A fixed torso and a neutral-to-overhead raise should recover the known trajectory.
    _, expected, estimated = simulate_arm_raise()

    np.testing.assert_allclose(expected[[0, -1]], [0.0, 180.0])
    np.testing.assert_allclose(estimated, expected, atol=0.5, rtol=0.0)

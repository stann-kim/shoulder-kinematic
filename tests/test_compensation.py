from dataclasses import replace

import numpy as np
import pytest

from shoulder_kinematics.compensation import (
    ScreeningThresholds, compare_sides, screen_movement,
)


@pytest.fixture
def limits():
    # Illustrative synthetic-test settings only; these are not clinical cutoffs.
    return ScreeningThresholds(
        arm_onset_deg=3, clavicle_onset_deg=2, early_arm_limit_deg=20,
        early_clavicle_raise_deg=8, torso_tilt_deg=10, low_arm_speed_deg_s=5,
        minimum_duration_s=0.3, maximum_sample_gap_s=0.15,
    )


def test_coordinated_raise_is_not_flagged(limits):
    # The clavicle rises with the arm; movement alone must not trigger a flag.
    time = np.linspace(0, 5, 51)
    arm = 36 * time
    result = screen_movement(time, arm, 0.1 * arm, np.zeros_like(time), limits)

    assert not result.early_shoulder_hike
    assert not result.torso_compensation
    assert result.arm_onset_s is not None


def test_early_hike_and_onset_order(limits):
    # A sustained shrug precedes arm movement; the arm later reaches overhead.
    time = np.linspace(0, 5, 51)
    arm = np.clip((time - 2) * 60, 0, 180)
    clavicle = 12 * np.clip((time - 0.2) / 0.5, 0, 1)
    result = screen_movement(time, arm, clavicle, np.zeros_like(time), limits)

    assert result.early_shoulder_hike
    assert not result.torso_compensation
    assert result.clavicle_lead_s > 1
    assert result.shoulder_hike_mask.sum() > 1


def test_torso_lean_with_stalled_arm(limits):
    # Torso tilt increases while the arm stays nearly at rest relative to the torso.
    time = np.linspace(0, 3, 31)
    result = screen_movement(time, time, np.zeros_like(time),
                             np.minimum(time * 15, 15), limits)

    assert result.torso_compensation
    assert not result.early_shoulder_hike


def test_lean_during_fast_arm_progress_does_not_meet_stall_rule(limits):
    # This specific torso rule requires low arm speed as well as torso tilt.
    time = np.linspace(0, 3, 31)
    result = screen_movement(time, time * 40, time, np.minimum(time * 15, 15), limits)

    assert not result.torso_compensation


def test_both_patterns_can_be_reported(limits):
    time = np.linspace(0, 3, 31)
    result = screen_movement(
        time, time, np.minimum(time * 20, 12), np.minimum(time * 20, 15), limits
    )

    assert result.early_shoulder_hike and result.torso_compensation


def test_single_spike_is_rejected(limits):
    # A transient spike must not count as sustained movement or onset.
    time = np.linspace(0, 3, 31)
    spike = np.zeros_like(time)
    spike[10] = 25
    result = screen_movement(time, np.zeros_like(time), spike, spike, limits)

    assert not result.early_shoulder_hike
    assert not result.torso_compensation
    assert result.clavicle_onset_s is None
    assert result.clavicle_lead_s is None


def test_noise_and_resting_offset_are_not_flags(limits):
    time = np.linspace(0, 3, 31)
    result = screen_movement(
        time, 5 + np.sin(time), 7 + 0.2 * np.sin(time),
        4 + 0.3 * np.sin(time), limits
    )

    assert not result.early_shoulder_hike
    assert not result.torso_compensation


def test_large_time_gap_cannot_complete_a_sustained_detection(limits):
    # Four isolated samples cannot be interpreted as a continuous long shrug.
    time = np.array([0, 1, 2, 3])
    result = screen_movement(time, np.zeros(4), [0, 12, 12, 12], np.zeros(4), limits)

    assert not result.early_shoulder_hike


def test_hike_after_arm_is_high_does_not_meet_early_rule(limits):
    time = np.linspace(0, 5, 51)
    arm = np.minimum(time * 60, 180)
    clavicle = np.where(time > 2, 15, 0)
    result = screen_movement(time, arm, clavicle, np.zeros_like(time), limits)

    assert not result.early_shoulder_hike
    assert result.clavicle_lead_s < 0


def test_same_side_pattern_with_different_sampling_does_not_flag():
    # Sampling/time differences disappear when comparing at matched arm angles.
    injured_arm = np.linspace(0, 140, 71)
    reference_arm = np.linspace(0, 180, 101)
    result = compare_sides(
        injured_arm, injured_arm * 0.1, reference_arm, reference_arm * 0.1,
        excess_threshold_deg=5, minimum_span_deg=15,
    )

    assert result is not None and not result.flagged
    np.testing.assert_allclose(result.clavicle_excess_deg, 0, atol=1e-12)
    assert result.arm_elevation_deg[-1] == 140


def test_sustained_side_excess_flags():
    # A 10-degree additional clavicle rise is sustained through much of the raise.
    angles = np.linspace(0, 120, 61)
    excess = np.minimum(angles / 3, 10)
    result = compare_sides(
        angles, 0.1 * angles + excess, angles, 0.1 * angles,
        excess_threshold_deg=5, minimum_span_deg=15,
    )

    assert result.flagged
    assert np.isclose(result.clavicle_excess_deg.max(), 10)


def test_small_side_difference_is_not_flagged():
    angles = np.linspace(0, 120, 61)
    result = compare_sides(
        angles, 0.1 * angles + 2, angles, 0.1 * angles,
        excess_threshold_deg=5, minimum_span_deg=15,
    )

    assert not result.flagged


def test_brief_side_spike_fails_minimum_angular_span():
    # A narrow peak must not be counted as excess over a broad angle range.
    result = compare_sides(
        [0, 49, 50, 51, 120], [0, 0, 20, 0, 0],
        [0, 120], [0, 0], excess_threshold_deg=5, minimum_span_deg=10,
    )

    assert not result.flagged


def test_threshold_crossing_span_is_measured_correctly():
    # A triangular excess exceeds 5 degrees over exactly 10 degrees of arm motion.
    args = ([0, 10, 20], [0, 10, 0], [0, 20], [0, 0])
    assert compare_sides(*args, excess_threshold_deg=5, minimum_span_deg=10).flagged
    assert not compare_sides(*args, excess_threshold_deg=5, minimum_span_deg=11).flagged


def test_insufficient_overlap_is_unassessable():
    assert compare_sides(
        [0, 20], [0, 2], [15, 30], [1.5, 3],
        excess_threshold_deg=5, minimum_span_deg=10,
    ) is None


def test_plateaus_are_averaged():
    result = compare_sides(
        [0, 30, 30, 60], [0, 2, 4, 6], [0, 60], [0, 6],
        excess_threshold_deg=5, minimum_span_deg=10,
    )

    assert not result.flagged
    np.testing.assert_allclose(result.clavicle_excess_deg, 0)


def test_whole_up_down_repetition_is_rejected():
    with pytest.raises(ValueError):
        compare_sides(
            [0, 90, 0], [0, 10, 0], [0, 90], [0, 10],
            excess_threshold_deg=5, minimum_span_deg=10,
        )


def test_missing_data_is_rejected(limits):
    with pytest.raises(ValueError):
        screen_movement([0, 0.1, 0.2], [0, np.nan, 5], [0, 1, 2], [0, 0, 0], limits)


def test_thresholds_must_be_valid(limits):
    with pytest.raises(ValueError):
        replace(limits, minimum_duration_s=0)

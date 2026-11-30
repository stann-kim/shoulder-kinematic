"""Experimental movement screening from calibrated, synchronized angle traces.

Thresholds must be chosen by the caller. These geometric flags do not determine
pain, muscle recruitment, or a clinical diagnosis.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScreeningThresholds:
    arm_onset_deg: float
    clavicle_onset_deg: float
    early_arm_limit_deg: float
    early_clavicle_raise_deg: float
    torso_tilt_deg: float
    low_arm_speed_deg_s: float
    minimum_duration_s: float
    maximum_sample_gap_s: float

    def __post_init__(self):
        values = np.array(list(vars(self).values()), dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("Screening thresholds must be finite and positive.")


@dataclass(frozen=True)
class MovementScreening:
    early_shoulder_hike: bool
    torso_compensation: bool
    arm_onset_s: float | None
    clavicle_onset_s: float | None
    clavicle_lead_s: float | None
    shoulder_hike_mask: np.ndarray
    torso_compensation_mask: np.ndarray


@dataclass(frozen=True)
class SideComparison:
    arm_elevation_deg: np.ndarray
    clavicle_excess_deg: np.ndarray
    sustained_excess_mask: np.ndarray
    flagged: bool


def _trace(values, name):
    trace = np.asarray(values, dtype=float)
    if trace.ndim != 1 or trace.size < 2 or not np.all(np.isfinite(trace)):
        raise ValueError(f"{name} must be a finite 1D trace with at least two samples.")
    return trace


def _sustained_mask(axis, condition, minimum_span, maximum_gap):
    """Mark whole qualifying runs; split runs at missing samples or large gaps."""
    indices = np.flatnonzero(condition)
    groups = np.split(
        indices,
        np.flatnonzero(
            (np.diff(indices) != 1) | (np.diff(axis[indices]) > maximum_gap)
        ) + 1,
    )
    result = np.zeros(axis.size, dtype=bool)
    for group in groups:
        if group.size and axis[group[-1]] - axis[group[0]] >= minimum_span - 1e-12:
            result[group] = True
    return result


def screen_movement(timestamps, arm_elevation, clavicle_elevation, torso_tilt, thresholds):
    """Screen one repetition starting with a quiet reference posture.

    Angles are degrees. Each trace must share the same increasing timestamps.
    Subtract the first sample as the resting reference. Supply valid calibrated
    traces, without missing values; long time gaps break sustained detections.

    Shoulder hike means a sustained large clavicle rise while the arm is still
    near rest. Torso compensation means sustained torso tilt with low arm
    elevation speed relative to the torso. Onsets use independent noise thresholds;
    positive clavicle_lead_s means clavicle motion started before arm motion.
    """
    time = _trace(timestamps, "timestamps")
    arm = _trace(arm_elevation, "arm elevation")
    clavicle = _trace(clavicle_elevation, "clavicle elevation")
    torso = _trace(torso_tilt, "torso tilt")
    if not (time.shape == arm.shape == clavicle.shape == torso.shape):
        raise ValueError("All traces must have the same length.")
    if np.any(np.diff(time) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")
    arm = arm - arm[0]
    clavicle = clavicle - clavicle[0]
    torso = torso - torso[0]
    arm_speed = np.abs(np.gradient(arm, time))

    def sustained(condition):
        return _sustained_mask(
            time, condition, thresholds.minimum_duration_s, thresholds.maximum_sample_gap_s
        )

    def onset(condition):
        indices = np.flatnonzero(sustained(condition))
        return float(time[indices[0]] - time[0]) if indices.size else None

    arm_onset = onset(arm >= thresholds.arm_onset_deg)
    clavicle_onset = onset(clavicle >= thresholds.clavicle_onset_deg)
    lead = None
    if arm_onset is not None and clavicle_onset is not None:
        lead = arm_onset - clavicle_onset
    hike = sustained(
        (clavicle >= thresholds.early_clavicle_raise_deg)
        & (arm >= 0)
        & (arm <= thresholds.early_arm_limit_deg)
    )
    lean = sustained(
        (np.abs(torso) >= thresholds.torso_tilt_deg)
        & (arm_speed <= thresholds.low_arm_speed_deg_s)
    )
    return MovementScreening(
        bool(hike.any()), bool(lean.any()), arm_onset, clavicle_onset, lead, hike, lean
    )


def compare_sides(
    injured_arm_elevation,
    injured_clavicle_elevation,
    reference_arm_elevation,
    reference_clavicle_elevation,
    *,
    excess_threshold_deg,
    minimum_span_deg,
):
    """Compare one prepared raising curve from each side at matched arm angles.

    Both raises must use comparable movement planes and calibrated side conventions.
    Pass clavicle elevation CHANGE FROM EACH SIDE'S REST. Arm angles must increase
    monotonically (plateaus allowed). Segment raising/lowering and prepare noisy
    recordings before calling; this function does not combine whole repetitions.

    Average plateau samples and interpolate onto shared arm angles only. No
    extrapolation is performed. Return None for insufficient overlapping range.
    A flag requires sustained excess across an arm-angle span, not a time duration.
    """
    limits = np.array([excess_threshold_deg, minimum_span_deg], dtype=float)
    if not np.all(np.isfinite(limits)) or np.any(limits <= 0):
        raise ValueError("Comparison thresholds must be finite and positive.")

    def curve(arm_values, clavicle_values):
        arm = _trace(arm_values, "arm elevation")
        clavicle = _trace(clavicle_values, "clavicle elevation change")
        if arm.shape != clavicle.shape or np.any(np.diff(arm) < 0):
            raise ValueError("Each raising curve must have matching, nondecreasing samples.")
        angles, inverse, counts = np.unique(arm, return_inverse=True, return_counts=True)
        means = np.bincount(inverse, weights=clavicle) / counts
        return angles, means

    injured_arm, injured_clavicle = curve(injured_arm_elevation, injured_clavicle_elevation)
    reference_arm, reference_clavicle = curve(reference_arm_elevation, reference_clavicle_elevation)
    start = max(injured_arm[0], reference_arm[0])
    end = min(injured_arm[-1], reference_arm[-1])
    if end - start < minimum_span_deg:
        return None
    # Use all measured knots plus threshold crossings, so brief excursions cannot
    # acquire a spurious wide span through coarse grid sampling.
    angles = np.unique(np.concatenate((
        [start, end],
        injured_arm[(injured_arm >= start) & (injured_arm <= end)],
        reference_arm[(reference_arm >= start) & (reference_arm <= end)],
    )))
    excess = np.interp(angles, injured_arm, injured_clavicle) - np.interp(
        angles, reference_arm, reference_clavicle
    )
    shifted = excess - excess_threshold_deg
    crossing_indices = np.flatnonzero(shifted[:-1] * shifted[1:] < 0)
    crossings = angles[crossing_indices] - shifted[crossing_indices] * (
        angles[crossing_indices + 1] - angles[crossing_indices]
    ) / (shifted[crossing_indices + 1] - shifted[crossing_indices])
    angles = np.unique(np.concatenate((angles, crossings)))
    excess = np.interp(angles, injured_arm, injured_clavicle) - np.interp(
        angles, reference_arm, reference_clavicle
    )
    mask = _sustained_mask(
        angles, excess >= excess_threshold_deg - 1e-10, minimum_span_deg, np.inf
    )
    return SideComparison(angles, excess, mask, bool(mask.any()))

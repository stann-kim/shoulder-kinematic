# Shoulder kinematics

Python prototype for estimating torso, upper-arm, and clavicle orientation from
three IMUs, with synthetic tests and experimental movement screening.

| Sensor | Placement |
| --- | --- |
| IMU 1 | Sternum, representing the torso |
| IMU 2 | Clavicle |
| IMU 3 | Distal upper arm, above the elbow |

## Setup

Use Python 3.11 or newer. Run from the repository root on macOS or Linux.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
~~~

## Tests

Run the complete suite or a focused set.

~~~bash
python -m pytest -q
python -m pytest -q tests/test_calibration.py
python -m pytest -q tests/test_clavicle.py
python -m pytest -q tests/test_plane_of_elevation.py
python -m pytest -q tests/test_compensation.py
~~~

The tests cover ideal rotations, simulated accelerometer and gyro samples,
mounting offsets, separate world headings, coordinated movement, and experimental
screening patterns. Physical accuracy still requires reference measurements.

## Synthetic arm-raise figure

Generate a five-second raise from 0 to 180 degrees with the torso fixed. The
simulation feeds accelerometer and gyro samples through Mahony and the shoulder
model. This example raises the arm forward; sideways movement planes are covered
in the plane-of-elevation tests.

~~~bash
python -m shoulder_kinematics.comparison
~~~

Save the figure.

~~~bash
mkdir -p outputs
python -m shoulder_kinematics.comparison --save outputs/synthetic-arm-elevation.png
~~~

The reported error describes this synthetic trial. The command accepts
--save and does not take a recording CSV argument.

## Frames and pipeline

The torso frame uses +X forward, +Y toward the person's left, and +Z superior.
The arm's local -Z points toward the elbow. The clavicle's local +X points from
the sternum toward the shoulder.

Process sensor readings through Mahony, mounting calibration, world-frame
alignment, relative rotations, and angle extraction. Compare orientations at
matching acquisition times.

| Module | Purpose |
| --- | --- |
| sensor_fusion.py | Estimate sensor-to-world rotations for one recording |
| calibration.py | Calculate and apply fixed mounting rotations |
| rotations.py | Y-axis rotations and relative orientation |
| kinematics.py | Torso tilt, arm/clavicle elevation, and arm movement plane |
| compensation.py | Experimental movement and side-to-side screening |
| comparison.py | Synthetic arm-raise figure |

### Inputs

The fusion function expects timestamps in seconds, gyro readings in radians per
second, acceleration in metres per second squared, and an initial 3×3
sensor-to-world orientation. Samples have shape (N, 3); returned rotations have
shape (N, 3, 3). Use a separate filter state per IMU.

Convert degrees per second using numpy.deg2rad and acceleration in g by
multiplying by 9.81. Confirm firmware units before conversion.

### Mounting calibration

For each board, supply sensor and reference segment orientations at the same
calibration instant, expressed in the same filter world.

~~~python
from shoulder_kinematics.calibration import (
    calculate_mounting_calibration,
    apply_mounting_calibration,
)

# Supply the reference 3x3 matrices and the sensor orientation trace.
Q = calculate_mounting_calibration(sensor_reference, segment_reference)
segment_rotations = apply_mounting_calibration(sensor_rotations, Q)
~~~

Repeat for torso, arm, and clavicle to obtain Q_T, Q_A, and Q_C.
The relationship is R_segment = R_sensor @ Q. Each reference must establish all
three segment axes. Repeat calibration after remounting a board. The clavicle
has its own anatomical reference frame, which generally differs from the torso
frame in neutral.

### Relative rotations and angles

In a shared world frame, relative_rotation(torso, arm) returns torso.T @ arm.
For separate worlds, apply the known world alignment before comparing segments.

~~~python
from shoulder_kinematics.rotations import relative_rotation

arm_relative = relative_rotation(torso_rotation, C_TA @ arm_rotation)
clavicle_relative = relative_rotation(torso_rotation, C_TC @ clavicle_rotation)
~~~

Torso tilt is the unsigned change of the torso's up-axis direction from its
reference posture. Arm elevation is 0 degrees hanging and 180 degrees overhead.
Clavicle elevation is signed above the torso horizontal; subtract resting
elevation to report change from rest.

The arm plane is 0 degrees sideways and positive forward. Pass side=-1 for right
or side=+1 for left. The exercise range check accepts 0 to 45 degrees forward.
The plane functions return None near hanging and overhead. Their default
10-degree vertical margin is an adjustable numerical guard.

### Early shoulder hike and torso contribution

screen_movement accepts synchronized timestamps, arm elevation, clavicle
elevation, torso tilt, and a ScreeningThresholds instance. Angles are in degrees.
Supply one repetition beginning in a quiet reference posture. The function
subtracts each trace's first sample.

It reports sustained clavicle elevation while the arm is near its initial
position and sustained torso tilt with low arm elevation speed. It also reports
movement onsets. Positive clavicle_lead_s means clavicle motion began earlier;
a missing onset produces None.

The minimum_duration_s setting rejects brief excursions. The
maximum_sample_gap_s setting breaks detections across large gaps.
Missing/non-finite values are rejected; prepare valid intervals first.
See tests/test_compensation.py for runnable examples and all threshold fields.

### Side-to-side comparison

compare_sides compares clavicle elevation change at matching arm elevations.
Use comparable movement planes and separately calibrated raising phases.
Reference each side's clavicle trace to its own resting elevation.

Arm angles must be non-decreasing. Segment repetitions and prepare noisy curves
before calling. Plateau samples are averaged and comparison uses the shared
arm range. A flag requires excess over a configurable angular span.
Insufficient overlap returns None.

## Capture raw motion data

Power the three boards with unique firmware names IMU_1, IMU_2, and IMU_3.
Enable Bluetooth and grant the application running Python Bluetooth access.
Run from the repository root.

~~~bash
python -m pip install -e ".[live]"
mkdir -p captures
python scripts/collect_imu_receiver_sync.py --seconds 30 --output captures/motion-trial-01.csv
~~~

The receiver scans for all three boards and records for 30 seconds after
starting capture. Use a new output filename for every trial. It saves individual
readings, common-time aligned frames, and 100 ms window summaries as
motion-trial-01.csv, motion-trial-01_aligned.csv, and
motion-trial-01_windows.csv. Files under captures/ are ignored by Git.

Raw collection can run before mounting calibration. Timing alignment is
approximate and quality columns distinguish exact, interpolated, missing, and
gap samples. Preserve the raw device timestamps and sample counters for
analysis. The --rate option controls aligned output rate rather than the
firmware's sensor sampling rate. For optional serial EMG capture, install
pyserial and pass --emg-port; EMG is recorded in raw/windows output and is
outside the IMU alignment process.

For other capture options, run the help command.

~~~bash
python scripts/collect_imu_receiver_sync.py --help
~~~

## Live entry point

The live module connects the model to the repository's
scripts/collect_imu_receiver_sync.py receiver. It processes fresh samples on each board's
device clock, applies mounting calibration and world alignment, and interpolates
orientations onto the receiver's common output times.

Run a hardware-free demonstration first.

~~~bash
mkdir -p outputs
python -m shoulder_kinematics.live --demo --seconds 5 --output outputs/live-demo.csv
~~~

This streams simulated measurements through three independent Mahony states,
including different mounting angles. The final target is approximately
20 degrees of torso tilt, 60 degrees of arm elevation, and 10 degrees of
clavicle elevation change. Demo thresholds are illustrative.

Install BLE support for a real recording.

~~~bash
python -m pip install -e ".[live]"
~~~

Run one repetition starting at the measured calibration/reference posture.

~~~bash
python -m shoulder_kinematics.live \
  --receiver scripts/collect_imu_receiver_sync.py \
  --calibration /path/to/session-calibration.json \
  --seconds 15 \
  --raw-output captures/trial.csv \
  --output outputs/live-angles.csv
~~~

Create captures/ and outputs/ before recording. Use new filenames on each run.
The receiver writes raw, aligned, and windowed files; the live module writes
the angle CSV and displays status and angle readings in the terminal.

The calibration JSON schema is illustrated in
examples/live_calibration.example.json. That file contains synthetic values and
is explicitly blocked from hardware use. Prepare measured session references
and set simulation_only to false for a physical trial. Each board requires its
initial sensor-to-filter-world rotation, segment-to-sensor mounting rotation,
and filter-world-to-common-world alignment. The reference_torso matrix is in
that common world frame. Initial orientations must match the start of this
trial. Keep local session calibration JSON beside local captures.

The optional screening object supplies the experimental thresholds. Omit it
to leave screening flags unavailable. Screen a single repetition starting at
rest per session. The current entry point does not segment multiple repetitions
or perform live side-to-side comparison. The existing compare_sides function
can evaluate prepared recordings afterward.

Output includes torso tilt, arm elevation, clavicle elevation and change from
rest, arm movement plane, plane-range status, and active experimental flags.
Blank values mean unavailable. Near-vertical movement planes produce blank
plane fields. A lost sequence or excessive device-time gap produces a
restart_required status for the remaining trial. Restart from the calibration
reference after resolving acquisition problems. Missing aligned frames
suppress angles for those frames; screening stays unavailable after a break
in an already-started trial to preserve its original reference.

The bridge targets the receiver interface previously shared in this project,
including LiveAligner, collect, and timestamped Reading objects. Adapter behavior
is tested with simulated receiver traffic. Physical BLE compatibility and
inter-board timing accuracy still require a hardware session. Clock alignment
continues to be the receiver's approximate estimate.

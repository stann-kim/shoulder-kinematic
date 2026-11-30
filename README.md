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

## Experimental compensation screening

Thresholds are explicit caller inputs. Values in the tests are development
settings and require validation before interpreting human trials.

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
Missing/nonfinite values are rejected; prepare valid intervals first.
See tests/test_compensation.py for runnable examples and all threshold fields.

### Side-to-side comparison

compare_sides compares clavicle elevation change at matching arm elevations.
Use comparable movement planes and separately calibrated raising phases.
Reference each side's clavicle trace to its own resting elevation.

Arm angles must be nondecreasing. Segment repetitions and prepare noisy curves
before calling. Plateau samples are averaged and comparison uses the shared
arm range. A flag requires excess over a configurable angular span.
Insufficient overlap returns None.

## Real recordings and live status

The receiver script shared separately collects raw IMU samples and estimates
timing alignment. Live BLE collection, rendering, and receiver-to-model wiring
remain integration work outside the current command-line tools.

Earlier offline CSV trials assumed starting postures, units, and heading
alignment. Their angles and flags are exploratory. Establish mounting calibration,
heading alignment, fresh-sample identification, and synchronization before
interpreting movement. Assess drift and accuracy against independent measurements.

Normal arm raising includes clavicle movement. The screens report geometric
patterns. Pain and muscle recruitment require additional observations or
measurements.

## Local files

Use captures/ or data/raw/ for recordings, data/processed/ for derived data,
and outputs/ for figures. These directories, Python environments, caches,
packaging output, and the existing generated figure filenames are ignored by Git.
Source files, tests, and project configuration remain eligible for version control.

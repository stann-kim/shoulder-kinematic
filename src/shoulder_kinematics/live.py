"""Live three-IMU processing with the timestamp-aware BLE receiver or a demo."""

import argparse
import asyncio
from bisect import bisect_left
from collections import deque
import csv
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from shoulder_kinematics.calibration import apply_mounting_calibration
from shoulder_kinematics.compensation import ScreeningThresholds, screen_movement
from shoulder_kinematics.kinematics import (
    calculate_clavicle_elevation, calculate_elevation, calculate_plane_of_elevation,
    calculate_torso_tilt, is_arm_in_allowed_plane,
)
from shoulder_kinematics.sensor_fusion import StreamingMahony

BOARDS = ("IMU_1", "IMU_2", "IMU_3")
FIELDS = (
    "timestamp_s", "status", "torso_tilt_deg", "arm_elevation_deg",
    "clavicle_elevation_deg", "clavicle_change_deg", "arm_plane_deg",
    "in_allowed_plane", "experimental_shoulder_hike", "experimental_torso_compensation",
)


class LivePipeline:
    """One calibrated trial; device time drives fusion and mapped host time aligns it.

    A lost sample or excessive device-time gap invalidates that board for the
    remainder of the trial. Restart from the calibration reference after fixing
    acquisition. A missing aligned frame breaks the screening accumulation.
    """

    def __init__(self, config):
        self.side = config["side"]
        if self.side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        self.max_gap = float(config.get("maximum_sample_gap_s", 0.065))
        if not np.isfinite(self.max_gap) or self.max_gap <= 0:
            raise ValueError("maximum_sample_gap_s must be positive")
        self.reference_torso = apply_mounting_calibration(
            config["reference_torso"], np.eye(3)
        )
        if self.reference_torso.shape != (3, 3):
            raise ValueError("reference_torso must be one 3x3 rotation")
        self.reference_clavicle = float(config["reference_clavicle_elevation_deg"])
        if not np.isfinite(self.reference_clavicle):
            raise ValueError("reference clavicle elevation must be finite")
        self.sensors = config["sensors"]
        self.trackers, self.buffers = {}, {}
        for name in BOARDS:
            sensor = self.sensors[name]
            # Validate matrices before any hardware connection or output file opens.
            validated = apply_mounting_calibration(
                sensor["mounting_rotation"], sensor["world_alignment"]
            )
            if validated.shape != (3, 3):
                raise ValueError("Each mounting and world alignment must be a single rotation")
            self.trackers[name] = StreamingMahony(sensor["initial_rotation"])
            self.buffers[name] = deque(maxlen=256)
        self.faults = set()
        self.last_device_time = {}
        self.last_frame_time = None
        self.thresholds = (
            ScreeningThresholds(**config["screening"]) if config.get("screening") else None
        )
        self.trial = []
        self.screening_interrupted = False

    def add_sample(self, name, device_time_s, mapped_time_s, values, missing_before=0):
        """Accept fresh ax,ay,az in g and gx,gy,gz in degrees/s for one board."""
        if name not in BOARDS:
            raise ValueError("Unexpected IMU name")
        values = np.asarray(values, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Expected six finite sensor readings")
        if not np.isfinite(mapped_time_s):
            raise ValueError("Mapped timestamps must be finite")
        if name in self.faults:
            return
        previous = self.last_device_time.get(name)
        if previous is not None and device_time_s <= previous:
            raise ValueError("Device timestamps must increase for each board")
        if missing_before or (previous is not None and device_time_s - previous > self.max_gap):
            self.faults.add(name)
            return
        buffer = self.buffers[name]
        if buffer and mapped_time_s <= buffer[-1][0]:
            raise ValueError("Mapped timestamps must increase for each board")
        sensor = self.trackers[name].update(
            device_time_s, np.deg2rad(values[3:]), values[:3] * 9.81
        )
        setup = self.sensors[name]
        segment = np.asarray(setup["world_alignment"]) @ apply_mounting_calibration(
            sensor, setup["mounting_rotation"]
        )
        buffer.append((float(mapped_time_s), segment))
        self.last_device_time[name] = device_time_s

    def _at(self, name, time):
        buffer = self.buffers[name]
        times = [sample[0] for sample in buffer]
        index = bisect_left(times, time)
        if index < len(times) and abs(times[index] - time) < 1e-9:
            return buffer[index][1]
        if index == 0 or index == len(times):
            return None
        before, after = buffer[index - 1], buffer[index]
        if after[0] - before[0] > self.max_gap:
            return None
        rotations = Rotation.from_matrix(np.array([before[1], after[1]]))
        return Slerp([before[0], after[0]], rotations)([time]).as_matrix()[0]

    def frame(self, time, quality_ok=True):
        """Return a CSV-ready frame, interpolating rotations without extrapolation."""
        if not np.isfinite(time) or (self.last_frame_time is not None and time <= self.last_frame_time):
            raise ValueError("Output timestamps must be finite and increase")
        self.last_frame_time = time
        row = dict.fromkeys(FIELDS, "")
        row["timestamp_s"] = float(time)
        if self.faults:
            row["status"] = "restart_required:" + ",".join(sorted(self.faults))
        elif not quality_ok:
            row["status"] = "missing_frame"
        else:
            poses = [self._at(name, time) for name in BOARDS]
            if any(pose is None for pose in poses):
                row["status"] = "waiting_for_aligned_samples"
            else:
                torso, clavicle, arm = poses
                arm_relative = torso.T @ arm
                clavicle_relative = torso.T @ clavicle
                row.update(
                    status="ok",
                    torso_tilt_deg=calculate_torso_tilt(self.reference_torso, torso),
                    arm_elevation_deg=calculate_elevation(arm_relative),
                    clavicle_elevation_deg=calculate_clavicle_elevation(clavicle_relative),
                    arm_plane_deg=calculate_plane_of_elevation(arm_relative, self.side),
                    in_allowed_plane=is_arm_in_allowed_plane(arm_relative, self.side),
                )
                row["clavicle_change_deg"] = (
                    row["clavicle_elevation_deg"] - self.reference_clavicle
                )
                self._screen(row)
                return row
        # Suppress screening for the rest of a trial if continuity was lost after
        # it started; a new arbitrary posture must not silently become neutral.
        if self.trial:
            self.screening_interrupted = True
        return row

    def _screen(self, row):
        if self.thresholds is None or self.screening_interrupted:
            return
        self.trial.append((
            row["timestamp_s"], row["arm_elevation_deg"],
            row["clavicle_elevation_deg"], row["torso_tilt_deg"],
        ))
        if len(self.trial) < 2:
            return
        samples = np.array(self.trial)
        result = screen_movement(*samples.T, self.thresholds)
        # Report active detections after the minimum duration, not historical flags.
        row["experimental_shoulder_hike"] = bool(result.shoulder_hike_mask[-1])
        row["experimental_torso_compensation"] = bool(result.torso_compensation_mask[-1])


def load_receiver(path):
    """Load the separately supplied receiver; its path is an explicit trust choice."""
    spec = importlib.util.spec_from_file_location("shoulder_ble_receiver", path)
    if spec is None or spec.loader is None:
        raise ValueError("Could not load receiver Python file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "LiveAligner") or not hasattr(module, "collect"):
        raise ValueError("Receiver must expose LiveAligner and collect")
    return module


async def run_receiver(receiver, pipeline, seconds, raw_output, emit):
    """Bridge the previously supplied Stream/LiveAligner/collect receiver API."""
    original_aligner = receiver.LiveAligner

    class OrientationAligner(original_aligner):
        def ingest(self, name, readings):
            # The original mapper assigns acquisition estimates, preserving the
            # receiver's raw logging and clock mapping.
            super().ingest(name, readings)
            for reading in readings:
                pipeline.add_sample(
                    name, reading.elapsed_tick / 1_000_000,
                    reading.estimated_us / 1_000_000, reading.values,
                    reading.missing_before,
                )

    def on_frame(row):
        quality_ok = all(value in ("exact", "interpolated") for value in row[-3:])
        emit(pipeline.frame(float(row[0]), quality_ok))

    receiver.LiveAligner = OrientationAligner
    try:
        await receiver.collect(
            seconds, raw_output, device_names=BOARDS, on_frame=on_frame
        )
    finally:
        receiver.LiveAligner = original_aligner


def demo_config():
    """Known simulated mounting/reference matrices and illustrative thresholds."""
    initial = {
        "IMU_1": np.eye(3),
        "IMU_2": Rotation.from_euler("z", -90, degrees=True).as_matrix(),
        "IMU_3": np.eye(3),
    }
    mounting = Rotation.from_euler(
        "xyz", [[20, -15, 30], [-25, 10, 45], [15, 35, -20]], degrees=True
    ).as_matrix()
    sensors = {}
    for (name, pose), q in zip(initial.items(), mounting):
        sensors[name] = {
            "initial_rotation": (pose @ q.T).tolist(),
            "mounting_rotation": q.tolist(),
            "world_alignment": np.eye(3).tolist(),
        }
    return {
        "side": -1, "reference_torso": np.eye(3).tolist(),
        "reference_clavicle_elevation_deg": 0,
        "maximum_sample_gap_s": 0.065, "sensors": sensors,
        "screening": asdict(ScreeningThresholds(
            3, 2, 20, 8, 10, 5, 0.3, 0.065
        )),
    }


def run_demo(pipeline, seconds, emit):
    """Stream ideal sensor samples at 52 Hz through the production live path."""
    config = demo_config()
    previous = {}
    for index, time in enumerate(np.arange(0, seconds, 1 / 52)):
        progress = min(time / max(seconds * 0.8, 0.1), 1.0)
        arm_angle = 60 * progress
        clavicle_angle = 10 * progress
        torso = Rotation.from_euler("y", 20 * progress, degrees=True).as_matrix()
        arm = torso @ Rotation.from_euler("x", -arm_angle, degrees=True).as_matrix()
        clavicle = torso @ Rotation.from_euler(
            "x", -clavicle_angle, degrees=True
        ).as_matrix() @ Rotation.from_euler("z", -90, degrees=True).as_matrix()
        for name, segment in zip(BOARDS, (torso, clavicle, arm)):
            q = np.array(config["sensors"][name]["mounting_rotation"])
            sensor = segment @ q.T
            gyro = np.zeros(3)
            if index:
                gyro = (Rotation.from_matrix(previous[name].T @ sensor).as_rotvec() * 52)
            acc_g = sensor.T @ np.array([0, 0, 1.0])
            pipeline.add_sample(name, time, time, np.r_[acc_g, np.rad2deg(gyro)])
            previous[name] = sensor
        emit(pipeline.frame(time))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use ideal simulated samples")
    source.add_argument("--receiver", type=Path, help="Path to collect_imu_receiver_sync.py")
    parser.add_argument("--calibration", type=Path, help="Session calibration JSON for real sensors")
    parser.add_argument("--output", type=Path, required=True, help="New angle CSV")
    parser.add_argument("--raw-output", type=Path, help="New raw receiver CSV for real sensors")
    parser.add_argument("--seconds", type=float, default=15)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if args.receiver and (not args.calibration or not args.raw_output):
        parser.error("Real sensors require --calibration and --raw-output")
    if args.demo and (args.calibration or args.raw_output):
        parser.error("--demo uses its own known synthetic calibration")
    if args.raw_output and args.output.resolve() in {
        args.raw_output.resolve(),
        args.raw_output.with_name(args.raw_output.stem + "_aligned.csv").resolve(),
        args.raw_output.with_name(args.raw_output.stem + "_windows.csv").resolve(),
    }:
        parser.error("Angle output must differ from all receiver output paths")
    try:
        config = demo_config() if args.demo else json.loads(args.calibration.read_text())
        if args.receiver and config.get("simulation_only"):
            raise ValueError("Replace the synthetic calibration example with measured session references")
        pipeline = LivePipeline(config)
        receiver = load_receiver(args.receiver) if args.receiver else None
        with args.output.open("x", newline="") as output:
            writer = csv.DictWriter(output, FIELDS)
            writer.writeheader()
            print(
                "Experimental single-repetition trial. Blank flags mean unavailable; "
                "receiver clock alignment remains approximate.", flush=True
            )
            last_print = -np.inf

            def emit(row):
                nonlocal last_print
                writer.writerow(row)
                output.flush()
                if row["timestamp_s"] - last_print >= 1:
                    print(
                        f'{row["timestamp_s"]:.2f}s {row["status"]} '
                        f'arm={row["arm_elevation_deg"]} '
                        f'clavicle_change={row["clavicle_change_deg"]} '
                        f'torso={row["torso_tilt_deg"]}', flush=True
                    )
                    last_print = row["timestamp_s"]

            if args.demo:
                run_demo(pipeline, args.seconds, emit)
            else:
                asyncio.run(run_receiver(receiver, pipeline, args.seconds, args.raw_output, emit))
    except (OSError, ValueError, KeyError, ImportError, TypeError) as error:
        parser.exit(1, f"Live pipeline stopped: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Live pipeline interrupted.\n")


if __name__ == "__main__":
    main()

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from shoulder_kinematics.live import BOARDS, LivePipeline, demo_config, run_demo, run_receiver
from shoulder_kinematics.sensor_fusion import StreamingMahony, estimate_sensor_rotations


def test_streaming_fusion_matches_batch_for_same_samples():
    times = np.linspace(0, 1, 101)
    truth = Rotation.from_euler("y", (30 * times)[:, None], degrees=True)
    gyro = np.tile(np.deg2rad([0, 30, 0]), (len(times), 1))
    acc = truth.inv().apply([0, 0, 9.81])
    batch = estimate_sensor_rotations(times, gyro, acc, np.eye(3))
    tracker = StreamingMahony(np.eye(3))
    streamed = np.array([tracker.update(t, g, a) for t, g, a in zip(times, gyro, acc)])
    np.testing.assert_allclose(streamed, batch, atol=1e-12)
    error = (truth.inv() * Rotation.from_matrix(streamed)).magnitude()
    assert np.rad2deg(error).max() < 0.3


def test_three_board_stream_recovers_known_motion():
    pipeline = LivePipeline(demo_config())
    rows = []
    run_demo(pipeline, 5, rows.append)
    assert all(row["status"] == "ok" for row in rows)
    np.testing.assert_allclose(
        [rows[-1]["torso_tilt_deg"], rows[-1]["arm_elevation_deg"],
         rows[-1]["clavicle_change_deg"]], [20, 60, 10], atol=0.5
    )
    assert abs(rows[-1]["arm_plane_deg"]) < 0.5
    assert rows[0]["arm_plane_deg"] is None


def add_pose(pipeline, name, device_time, host_time, sensor_pose, missing=0):
    # Use stationary board readings and a known board initial orientation.
    acc = sensor_pose.T @ [0, 0, 1]
    pipeline.add_sample(name, device_time, host_time, np.r_[acc, [0, 0, 0]], missing)


def test_native_device_timing_and_common_time_interpolation():
    config = demo_config()
    pipeline = LivePipeline(config)
    # Each device has a different time origin; only mapped time aligns the poses.
    for number, name in enumerate(BOARDS):
        initial = np.array(config["sensors"][name]["initial_rotation"])
        for offset in [0, 0.02, 0.04]:
            add_pose(pipeline, name, 100 * number + offset, 1 + offset, initial)
    assert pipeline.frame(1.01)["status"] == "ok"
    # An output beyond the newest sample must never extrapolate a cached pose.
    assert pipeline.frame(1.05)["status"] == "waiting_for_aligned_samples"


def test_sequence_loss_invalidates_tracking_until_restart():
    config = demo_config()
    pipeline = LivePipeline(config)
    for name in BOARDS:
        initial = np.array(config["sensors"][name]["initial_rotation"])
        add_pose(pipeline, name, 0, 0, initial)
    assert pipeline.frame(0)["status"] == "ok"
    add_pose(pipeline, "IMU_2", 0.04, 0.04,
             np.array(config["sensors"]["IMU_2"]["initial_rotation"]), missing=1)
    row = pipeline.frame(0.04)
    assert row["status"] == "restart_required:IMU_2"
    assert row["arm_elevation_deg"] == ""
    assert row["experimental_shoulder_hike"] == ""


def test_long_device_gap_invalidates_tracking():
    config = demo_config()
    pipeline = LivePipeline(config)
    pose = np.array(config["sensors"]["IMU_1"]["initial_rotation"])
    add_pose(pipeline, "IMU_1", 0, 0, pose)
    add_pose(pipeline, "IMU_1", 0.5, 0.5, pose)
    assert "IMU_1" in pipeline.faults


def test_duplicate_device_sample_does_not_advance_filter():
    pipeline = LivePipeline(demo_config())
    pose = np.array(demo_config()["sensors"]["IMU_1"]["initial_rotation"])
    add_pose(pipeline, "IMU_1", 0, 0, pose)
    with pytest.raises(ValueError):
        add_pose(pipeline, "IMU_1", 0, 0.02, pose)
    assert pipeline.trackers["IMU_1"].timestamp == 0


def test_missing_aligned_frame_leaves_flags_unavailable():
    pipeline = LivePipeline(demo_config())
    row = pipeline.frame(0, quality_ok=False)
    assert row["status"] == "missing_frame"
    assert row["experimental_torso_compensation"] == ""


def test_screening_uses_sustained_duration_in_live_frames():
    pipeline = LivePipeline(demo_config())
    rows = []
    # Test the streaming screen with a controlled early shoulder-hike trace.
    for t in np.arange(0, 1, 0.02):
        row = {
            "timestamp_s": t, "arm_elevation_deg": 0,
            "clavicle_elevation_deg": 0 if t < 0.1 else 12,
            "torso_tilt_deg": 0,
        }
        pipeline._screen(row)
        rows.append(row)
    assert rows[8]["experimental_shoulder_hike"] is False
    assert rows[-1]["experimental_shoulder_hike"] is True


def test_screening_does_not_silently_rezero_after_missing_frame():
    pipeline = LivePipeline(demo_config())
    pipeline._screen(dict(timestamp_s=0, arm_elevation_deg=0,
                          clavicle_elevation_deg=0, torso_tilt_deg=0))
    pipeline.frame(0.1, quality_ok=False)
    row = dict(timestamp_s=0.2, arm_elevation_deg=0,
               clavicle_elevation_deg=12, torso_tilt_deg=0)
    pipeline._screen(row)
    assert pipeline.screening_interrupted
    assert "experimental_shoulder_hike" not in row


def test_receiver_adapter_passes_raw_samples_and_restores_receiver():
    config = demo_config()
    pipeline = LivePipeline(config)
    rows = []

    class FakeAligner:
        def ingest(self, name, readings):
            # Stand-in for the receiver mapping device time to the host time base.
            for reading in readings:
                reading.estimated_us = reading.arrived_us

    async def collect(seconds, output, *, device_names, on_frame):
        aligner = receiver.LiveAligner()
        for index in range(3):
            for name in device_names:
                pose = np.array(config["sensors"][name]["initial_rotation"])
                acc = pose.T @ [0, 0, 1]
                reading = SimpleNamespace(
                    elapsed_tick=index * 20_000, arrived_us=index * 20_000,
                    values=tuple(np.r_[acc, [0, 0, 0]]), missing_before=0,
                )
                aligner.ingest(name, [reading])
            on_frame((index * 0.02, *([0] * 18), "exact", "exact", "exact"))

    receiver = SimpleNamespace(LiveAligner=FakeAligner, collect=collect)
    asyncio.run(run_receiver(receiver, pipeline, 1, None, rows.append))
    assert receiver.LiveAligner is FakeAligner
    assert len(rows) == 3 and all(row["status"] == "ok" for row in rows)


def test_bad_calibration_is_rejected_before_sampling():
    config = deepcopy(demo_config())
    config["sensors"]["IMU_2"]["mounting_rotation"] = np.zeros((3, 3)).tolist()
    with pytest.raises(ValueError):
        LivePipeline(config)


def test_device_clock_drives_fusion_before_orientation_interpolation():
    config = demo_config()
    for name in BOARDS:
        config["sensors"][name] = dict(
            initial_rotation=np.eye(3).tolist(), mounting_rotation=np.eye(3).tolist(),
            world_alignment=np.eye(3).tolist(),
        )
    pipeline = LivePipeline(config)
    for name in BOARDS:
        pipeline.add_sample(name, 0, 0, [0, 0, 1, 0, 0, 0])
        if name == "IMU_3":
            # Disable the accel correction for this sample to isolate gyro timing.
            values = [0, 0, 0, 0, 30, 0]
        else:
            values = [0, 0, 1, 0, 0, 0]
        pipeline.add_sample(name, 0.02, 0.04, values)
    halfway = pipeline.frame(0.02)
    endpoint = pipeline.frame(0.04)
    assert np.isclose(halfway["arm_elevation_deg"], 0.3, atol=0.001)
    assert np.isclose(endpoint["arm_elevation_deg"], 0.6, atol=0.001)


def test_receiver_is_restored_when_collection_fails():
    class FakeAligner:
        pass

    async def collect(*args, **kwargs):
        raise OSError("simulated disconnect")

    receiver = SimpleNamespace(LiveAligner=FakeAligner, collect=collect)
    with pytest.raises(OSError):
        asyncio.run(run_receiver(receiver, LivePipeline(demo_config()), 1, None, lambda r: None))
    assert receiver.LiveAligner is FakeAligner

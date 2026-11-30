import asyncio
from pathlib import Path

import numpy as np
import pytest

from shoulder_kinematics.live import BOARDS, LivePipeline, demo_config, load_receiver, run_receiver


def test_repository_receiver_decodes_maps_and_feeds_live_pipeline(monkeypatch, tmp_path):
    # Exercise the real receiver's packet decoder and clock mapper without BLE.
    pytest.importorskip("bleak")
    path = Path(__file__).resolve().parents[1] / "scripts" / "collect_imu_receiver_sync.py"
    receiver = load_receiver(path)
    config = demo_config()
    pipeline = LivePipeline(config)
    output = []
    original_aligner = receiver.LiveAligner

    async def simulated_collect(seconds, raw_output, *, device_names, on_frame):
        aligner = receiver.LiveAligner(device_names, emit=on_frame)
        streams = {name: receiver.Stream(name) for name in device_names}
        for sequence in range(27):
            elapsed = round(sequence / 52 * 1_000_000)
            arrival = elapsed + 10_000
            for number, name in enumerate(device_names):
                sensor = np.array(config["sensors"][name]["initial_rotation"])
                acceleration = sensor.T @ np.array([0.0, 0.0, 1.0])
                axes = np.r_[np.rint(acceleration / 0.000488).astype(int), [0, 0, 0]]
                tick = 1_000_000 * (number + 1) + elapsed
                packet = b"\x11" + receiver.SAMPLE_RECORD.pack(sequence, tick, *axes)
                stream = streams[name]
                stream.receive_batch(packet, arrival)
                aligner.ingest(name, stream.readings[-1:])
            aligner.poll(arrival)
        assert all(len(stream.readings) == 27 for stream in streams.values())
        assert all(stream.readings[-1].sequence == 26 for stream in streams.values())

    monkeypatch.setattr(receiver, "collect", simulated_collect)
    asyncio.run(run_receiver(receiver, pipeline, 1, tmp_path / "raw.csv", output.append))

    assert receiver.LiveAligner is original_aligner
    valid = [row for row in output if row["status"] == "ok"]
    assert len(valid) >= 10
    np.testing.assert_allclose(
        [[row["torso_tilt_deg"], row["arm_elevation_deg"], row["clavicle_change_deg"]]
         for row in valid], 0.0, atol=1e-9,
    )
    assert pipeline.faults == set()

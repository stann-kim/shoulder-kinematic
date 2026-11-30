"""Collect original XIAO firmware over BLE; emit approximate live aligned frames and CSVs."""

import argparse
import asyncio
import csv
import math
import struct
import time
from collections import defaultdict, deque
from statistics import median
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError


DEVICE_NAMES = ("IMU_1", "IMU_2", "IMU_3")
CHARACTERISTIC = "00002a56-0000-1000-8000-00805f9b34fb"
BATCH_DATA = "d8ad2a01-13e9-483e-86ae-a863d9a7f143"
BATCH_CONTROL = "d8ad2a02-13e9-483e-86ae-a863d9a7f143"
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
SAMPLE_RECORD = struct.Struct("<HI6h")
END_RECORD = struct.Struct("<BIIII")
MAX_BATCH = 5
WINDOW_US = 100_000
MICROSECONDS_PER_SECOND = 1_000_000
TICK_MASK = (1 << 32) - 1
SEQUENCE_MASK = (1 << 16) - 1


def host_time_us():
    return time.perf_counter_ns() // 1_000


def batch_limit(client):
    try:
        mtu = client.mtu_size
    except (AttributeError, NotImplementedError):
        mtu = 23
    # Three bytes for ATT and one for the batch header.
    return max(1, min(MAX_BATCH, (mtu - 4) // SAMPLE_RECORD.size))


@dataclass
class Reading:
    tick: int
    arrived_us: int
    estimated_us: int
    values: tuple
    sequence: int | None = None
    missing_before: int | None = None
    elapsed_tick: int = 0


@dataclass
class Stream:
    name: str
    readings: list[Reading] = field(default_factory=list)
    rate: int | None = None
    invalid_packets: int = 0
    end_stats: tuple[int, int, int, int] | None = None
    started: asyncio.Event = field(default_factory=asyncio.Event)
    ended: asyncio.Event = field(default_factory=asyncio.Event)

    def add(self, tick, arrived_us, values, sequence=None):
        if not 0 <= tick <= TICK_MASK or not all(math.isfinite(value) for value in values):
            raise ValueError("invalid timestamp or sensor value")
        estimated_us = arrived_us
        elapsed_tick = 0
        missing_before = sequence  # A batched run starts at sample sequence zero.
        if self.readings:
            previous = self.readings[-1]
            tick_step = (tick - previous.tick) & TICK_MASK
            if tick_step > TICK_MASK // 2:
                raise ValueError("device timestamp moved backwards")
            elapsed_tick = previous.elapsed_tick + tick_step
            estimated_us = previous.estimated_us + tick_step
            if sequence is not None:
                step = (sequence - previous.sequence) & SEQUENCE_MASK
                if not 0 < step <= SEQUENCE_MASK // 2:
                    raise ValueError("duplicate or out-of-order sequence")
                sequence = previous.sequence + step
                missing_before = step - 1

        self.readings.append(Reading(tick, arrived_us, estimated_us, values, sequence, missing_before, elapsed_tick))

    def receive_legacy(self, payload, arrived_us):
        board, timestamp, *values = payload.decode("utf-8").strip().split(",")
        if board != self.name or len(values) != len(CHANNELS):
            raise ValueError("unexpected CSV notification")
        self.add(int(timestamp), arrived_us, tuple(map(float, values)))

    def receive_batch(self, payload, arrived_us):
        if len(payload) == 2 and payload[0] == 0x20 and payload[1]:
            self.rate = payload[1]
            self.started.set()
            return
        if len(payload) == END_RECORD.size and payload[0] == 0x21:
            _, *stats = END_RECORD.unpack(payload)
            self.end_stats = tuple(stats)
            self.ended.set()
            return
        count = payload[0] - 0x10 if payload else 0
        if not 1 <= count <= MAX_BATCH or len(payload) != 1 + count * SAMPLE_RECORD.size:
            raise ValueError("invalid or truncated batch notification")
        for sequence, tick, ax, ay, az, gx, gy, gz in SAMPLE_RECORD.iter_unpack(payload[1:]):
            # Full-scale ranges match the sketch's original ±16 g and ±2000 dps.
            values = (ax * 0.000488, ay * 0.000488, az * 0.000488,
                      gx * 0.070, gy * 0.070, gz * 0.070)
            self.add(tick, arrived_us, values, sequence)
        self.started.set()


@dataclass
class ArrivalClock:
    """One-way timing estimate. Unknown minimum transport delay remains as bias."""
    slope: float = 1.0
    offset: float = 0.0
    blocks: deque = field(default_factory=lambda: deque(maxlen=60))
    pending: list = field(default_factory=list)
    block_start: int | None = None
    initialized: bool = False

    def observe(self, tick, arrival):
        # Only the newest sample in each BLE notification is an arrival anchor.
        if not self.initialized:
            self.offset = arrival - tick
            self.initialized = True
        if self.block_start is None:
            self.block_start = arrival
        self.pending.append((tick, arrival))
        if arrival - self.block_start >= 1_000_000:
            self.blocks.append(min(self.pending, key=lambda p: p[1] - self.slope * p[0]))
            self.pending.clear()
            self.block_start = arrival
        points = list(self.blocks)
        if len(points) >= 6:
            slopes = [(b[1]-a[1])/(b[0]-a[0]) for i,a in enumerate(points)
                      for b in points[i+1:] if b[0]-a[0] >= 5_000_000]
            if slopes:
                self.slope = max(0.95, min(1.05, median(slopes)))
        # Lower envelope of recent arrivals estimates the least-delayed path.
        candidates = points + self.pending
        self.offset = min(a - self.slope*t for t,a in candidates)

    def map(self, tick):
        return self.offset + self.slope*tick


class LiveAligner:
    def __init__(self, names, rate=50, buffer_ms=100, max_gap_ms=65, emit=None):
        self.names = tuple(names)
        self.clocks = {n: ArrivalClock() for n in self.names}
        self.buffers = {n: deque() for n in self.names}
        self.step = 1_000_000 / rate
        self.delay = buffer_ms * 1000
        self.max_gap = max_gap_ms * 1000
        self.next_index = None
        self.emit = emit
        self.frames = self.valid = 0

    def ingest(self, name, readings):
        if not readings or name not in self.clocks:
            return
        clock, buf = self.clocks[name], self.buffers[name]
        newest = readings[-1]
        clock.observe(newest.elapsed_tick, newest.arrived_us)
        # Freeze past samples: do not retroactively change already emitted frames.
        # Slew the mapping at packet boundaries to avoid backwards timestamps.
        correction = 0.0
        if buf:
            previous = buf[-1]
            predicted = previous.estimated_us + clock.slope * (readings[0].elapsed_tick-previous.elapsed_tick)
            correction = predicted - clock.map(readings[0].elapsed_tick)
            correction -= max(-500.0, min(500.0, correction))
        for r in readings:
            mapped = round(clock.map(r.elapsed_tick) + correction)
            r.estimated_us = max(mapped, buf[-1].estimated_us + 1) if buf else mapped
            buf.append(r)

    def poll(self, now_us):
        if self.next_index is None:
            if not all(self.buffers[n] for n in self.names):
                return
            self.next_index = max(0, math.ceil(max(b[0].estimated_us for b in self.buffers.values())/self.step))
        cutoff = now_us - self.delay
        while self.next_index*self.step <= cutoff:
            t = round(self.next_index*self.step)
            values, quality = [], []
            for n in self.names:
                b = self.buffers[n]
                while len(b) >= 2 and b[1].estimated_us <= t:
                    b.popleft()
                if b and b[0].estimated_us == t:
                    v, q = b[0].values, 'exact'
                elif len(b) >= 2 and b[0].estimated_us < t < b[1].estimated_us:
                    a,z = b[0],b[1]
                    gap = z.estimated_us-a.estimated_us
                    if gap <= self.max_gap and not z.missing_before:
                        w = (t-a.estimated_us)/gap
                        v, q = tuple(x+w*(y-x) for x,y in zip(a.values,z.values)), 'interpolated'
                    else:
                        v, q = ('',)*6, 'gap'
                else:
                    v, q = ('',)*6, 'missing'
                values.extend(v); quality.append(q)
            self.frames += 1
            self.valid += all(q in ('exact','interpolated') for q in quality)
            if self.emit:
                self.emit((t/1_000_000, *values, *quality))
            self.next_index += 1

    def header(self):
        return ('timestamp_s', *(f'{n.lower()}_{c}' for n in self.names for c in CHANNELS),
                *(f'{n.lower()}_quality' for n in self.names))


async def live_loop(aligner, origin):
    while True:
        aligner.poll(host_time_us()-origin)
        await asyncio.sleep(0.005)


def window_rows(streams, end_us):
    """Group estimated acquisition times into 100 ms windows."""
    first_times = [stream.readings[0].estimated_us for stream in streams.values() if stream.readings]
    if not first_times:
        return
    start_us = max(first_times)
    window_count = max(0, (end_us - start_us) // WINDOW_US)
    bins = defaultdict(list)
    missing = defaultdict(int)
    for stream in streams.values():
        previous = None
        for reading in stream.readings:
            elapsed = reading.estimated_us - start_us
            index = elapsed // WINDOW_US
            if 0 <= index < window_count:
                bins[stream.name, index].append(reading.values)
            if reading.missing_before and previous is not None:
                # Estimate where skipped readings belong between their two known neighbors.
                interval = reading.estimated_us - previous.estimated_us
                for offset in range(1, reading.missing_before + 1):
                    gap_us = previous.estimated_us + interval * offset // (reading.missing_before + 1)
                    gap_index = (gap_us - start_us) // WINDOW_US
                    if 0 <= gap_index < window_count:
                        missing[stream.name, gap_index] += 1
            previous = reading

    for index in range(window_count):
        means = []
        qc = []
        for name, stream in streams.items():
            readings = bins[name, index]
            count = len(readings)
            gaps = missing[name, index]
            expected = stream.rate * WINDOW_US // MICROSECONDS_PER_SECOND if stream.rate else None
            if name == "EMG":
                means.append(math.sqrt(sum(values[0] ** 2 for values in readings) / count) if count else "")
            else:
                means.extend(sum(samples) / count for samples in zip(*readings))
                if not count:
                    means.extend([""] * len(CHANNELS))
            if not count:
                status = "missing"
            elif gaps or (expected is not None and count < expected):
                status = "partial"
            else:
                status = "ok" if expected is not None else "unknown_rate"
            qc.extend((count, "" if expected is None else expected, gaps, status))
        yield (index * WINDOW_US / MICROSECONDS_PER_SECOND, *means, *qc)


def save_capture(output, windows_output, streams, end_us):
    raw_rows = sorted(
        ((reading.arrived_us, stream, reading) for stream in streams.values() for reading in stream.readings),
        key=lambda entry: entry[0],
    )
    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("board_id", "device_time_us", "host_receive_elapsed_s", *CHANNELS,
                         "sample_sequence", "missing_samples_before", "estimated_capture_elapsed_s",
                         "sample_rate_hz", "emg_value"))
        for _, stream, reading in raw_rows:
            imu_values = reading.values if stream.name != "EMG" else ("",) * len(CHANNELS)
            emg_value = reading.values[0] if stream.name == "EMG" else ""
            writer.writerow((stream.name, reading.tick, reading.arrived_us / MICROSECONDS_PER_SECOND,
                             *imu_values, reading.sequence, reading.missing_before,
                             reading.estimated_us / MICROSECONDS_PER_SECOND, stream.rate, emg_value))

    means = ["emg_rms" if name == "EMG" else f"{name.lower()}_{channel}"
             for name in streams for channel in ((None,) if name == "EMG" else CHANNELS)]
    quality = [f"{name.lower()}_{suffix}" for name in streams for suffix in
               ("count", "minimum_expected_count", "estimated_sequence_gaps", "coverage")]
    with windows_output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("timestamp_s", *means, *quality))
        writer.writerows(window_rows(streams, end_us))
    print(f"Saved raw readings to {output.resolve()}\nSaved 100 ms windows to {windows_output.resolve()}")
    print("Timing uses approximate one-way BLE arrival estimates; absolute inter-device offset is unverified.")


async def receive_emg(port, stream, origin):
    while True:
        line = await asyncio.to_thread(port.readline)
        if not line or origin() is None:
            continue
        arrived_us = host_time_us() - origin()
        try:
            kind, timestamp, value = line.decode().strip().split(",")
            if kind != "EMG":
                raise ValueError("unexpected serial record")
            stream.add(int(float(timestamp)), arrived_us, (float(value),))
        except (UnicodeError, ValueError, OverflowError):
            stream.invalid_packets += 1


async def start_board(client, characteristic, stream, limit):
    await asyncio.wait_for(client.write_gatt_char(characteristic, bytes((1, limit)), response=True), timeout=4)
    await asyncio.wait_for(stream.started.wait(), timeout=4)


async def flush_board(client, characteristic, stream):
    if stream.ended.is_set():
        return
    try:
        await asyncio.wait_for(client.write_gatt_char(characteristic, b"\x02", response=True), timeout=3)
        await asyncio.wait_for(stream.ended.wait(), timeout=4)
    except (BleakError, OSError, asyncio.TimeoutError) as error:
        print(f"{stream.name}: final batch unconfirmed ({type(error).__name__})", flush=True)


async def collect(seconds, output, *, device_names=DEVICE_NAMES, emg_port=None, windows_output=None, aligned_output=None, output_rate=50, buffer_ms=100, max_gap_ms=65, max_batch=2, on_frame=None):
    windows_output = windows_output or output.with_name(f"{output.stem}_windows.csv")
    aligned_output = aligned_output or output.with_name(f"{output.stem}_aligned.csv")
    if len({p.resolve() for p in (output, windows_output, aligned_output)}) != 3:
        raise ValueError("output CSV paths must differ")
    for path in (output, windows_output, aligned_output):
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
        if not path.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {path.parent}")

    print(f"Scanning for {', '.join(device_names)} for 10 seconds...", flush=True)
    advertisements = await BleakScanner.discover(timeout=10, return_adv=True)
    devices = {}
    for device, advertisement in advertisements.values():
        name = advertisement.local_name or device.name
        if name in device_names:
            if name in devices:
                raise RuntimeError(f"Multiple boards advertise as {name}. Give each board a unique name.")
            devices[name] = device
    missing = [name for name in device_names if name not in devices]
    if missing:
        raise RuntimeError(f"Did not find {', '.join(missing)}. Check power and the BLE firmware.")

    streams = {name: Stream(name) for name in device_names}
    if emg_port:
        print("EMG is exported in raw/windows only; it is not synchronized by the IMU aligner.")
        streams["EMG"] = Stream("EMG")
    batch_links = {}
    start_us = None
    stop_us = None
    emg_task = None
    live_task = None
    aligned_file = None
    aligner = LiveAligner(device_names, output_rate, buffer_ms, max_gap_ms)

    def notification_handler(stream, receive, *, drain=False):
        def on_notification(_characteristic, payload):
            arrived_us = host_time_us()
            if start_us is None or (stop_us is not None and not drain):
                return
            try:
                before = len(stream.readings)
                receive(payload, arrived_us - start_us)
                aligner.ingest(stream.name, stream.readings[before:])
            except (UnicodeError, ValueError, struct.error):
                stream.invalid_packets += 1
        return on_notification

    try:
        async with AsyncExitStack() as connections:
            for name in device_names:
                stream = streams[name]
                client = await connections.enter_async_context(BleakClient(devices[name], timeout=15))
                batch_characteristic = client.services.get_characteristic(BATCH_DATA)
                control_characteristic = client.services.get_characteristic(BATCH_CONTROL)
                if batch_characteristic and control_characteristic:
                    handler = notification_handler(stream, stream.receive_batch, drain=True)
                    await client.start_notify(batch_characteristic, handler)
                    limit = min(max_batch, batch_limit(client))
                    batch_links[name] = client, control_characteristic, limit
                    print(f"Subscribed to {name} (binary, up to {limit} samples per notification)", flush=True)
                else:
                    await client.start_notify(CHARACTERISTIC, notification_handler(stream, stream.receive_legacy))
                    print(f"Subscribed to {name} (original text stream)", flush=True)
            if emg_port:
                try:
                    import serial
                except ImportError as error:
                    raise RuntimeError("Install pyserial to use --emg-port.") from error
                port = connections.enter_context(serial.Serial(emg_port, 115200, timeout=0.1))
                # Opening USB serial can reset the EMG Arduino.
                await asyncio.sleep(2)
                port.reset_input_buffer()
                emg_task = asyncio.create_task(receive_emg(port, streams["EMG"], lambda: start_us))

            aligned_file = connections.enter_context(aligned_output.open("x", encoding="utf-8", newline=""))
            writer = csv.writer(aligned_file)
            writer.writerow(aligner.header())
            def emit(row):
                writer.writerow(row)
                if on_frame is not None:
                    on_frame(row)
            aligner.emit = emit
            start_us = host_time_us()
            live_task = asyncio.create_task(live_loop(aligner, start_us))
            try:
                starts = (start_board(client, control, streams[name], limit)
                          for name, (client, control, limit) in batch_links.items())
                results = await asyncio.gather(*starts, return_exceptions=True)
                for name, result in zip(batch_links, results):
                    if isinstance(result, Exception):
                        raise RuntimeError(f"Could not start {name}'s batched capture: {result!r}") from result
                print(f"Recording for {seconds:g} seconds. Tilt the boards together now.", flush=True)
                await asyncio.sleep(seconds)
            finally:
                stop_us = host_time_us() - start_us
                if live_task:
                    live_task.cancel()
                    await asyncio.gather(live_task, return_exceptions=True)
                if emg_task:
                    emg_task.cancel()
                    await asyncio.gather(emg_task, return_exceptions=True)
                await asyncio.gather(*(flush_board(client, control, streams[name])
                                       for name, (client, control, _) in batch_links.items()))
                # Drain only up to recording end, never synthesize beyond it.
                aligner.poll(stop_us + aligner.delay)
                print(f"Aligned frames: {aligner.frames}, complete: {aligner.valid}. Saved {aligned_output}")
    finally:
        if start_us is not None:
            save_capture(output, windows_output, streams, stop_us if stop_us is not None else 0)
            for name, stream in streams.items():
                print(f"{name}: {len(stream.readings)} samples, {stream.invalid_packets} invalid packets")
                if stream.end_stats is not None:
                    produced, queue_drops, fifo_faults, radio_drops = stream.end_stats
                    shortfall = max(0, produced - len(stream.readings))
                    print(f"  Board counted {produced} samples ({shortfall} absent from raw CSV), {queue_drops} queue drops, "
                          f"{fifo_faults} FIFO faults, {radio_drops} send drops")

    empty = [name for name, stream in streams.items() if not stream.readings]
    if empty:
        raise RuntimeError(f"No valid samples from {', '.join(empty)}. Check each notification stream.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15, help="recording duration (default: 15)")
    parser.add_argument("--output", type=Path, help="new raw CSV path (default: timestamped filename)")
    parser.add_argument("--windows-output", type=Path, help="new windows CSV path (default: <output>_windows.csv)")
    parser.add_argument("--devices", nargs="+", choices=DEVICE_NAMES, default=DEVICE_NAMES,
                        help="boards to connect, in order (default: all three)")
    parser.add_argument("--emg-port", help="optional EMG Arduino serial port, e.g. COM4")
    parser.add_argument("--aligned-output", type=Path)
    parser.add_argument("--rate", type=float, default=50, help="aligned output Hz")
    parser.add_argument("--buffer-ms", type=float, default=100)
    parser.add_argument("--max-gap-ms", type=float, default=65)
    parser.add_argument("--batch-size", type=int, choices=range(1,6), default=2)
    args = parser.parse_args()
    if not (math.isfinite(args.rate) and 0 < args.rate <= 1000 and math.isfinite(args.buffer_ms) and args.buffer_ms >= 0 and math.isfinite(args.max_gap_ms) and args.max_gap_ms > 0):
        parser.error("invalid rate, buffer or gap")
    if not 0 < args.seconds < float("inf"):
        parser.error("--seconds must be a positive finite number")
    if len(set(args.devices)) != len(args.devices):
        parser.error("--devices must contain distinct board names")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or Path(f"xiaos_test_{stamp}.csv")
    try:
        asyncio.run(collect(args.seconds, output, device_names=args.devices,
                            emg_port=args.emg_port, windows_output=args.windows_output,
                            aligned_output=args.aligned_output, output_rate=args.rate, buffer_ms=args.buffer_ms,
                            max_gap_ms=args.max_gap_ms, max_batch=args.batch_size))
    except (BleakError, RuntimeError, OSError, ValueError) as error:
        parser.exit(1, f"Capture stopped: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Capture interrupted.\n")


if __name__ == "__main__":
    main()

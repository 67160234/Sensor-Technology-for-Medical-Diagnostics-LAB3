#!/usr/bin/env python3
import argparse
import csv
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import serial
from tgam import TGAMPacketParser

FIELDNAMES = [
    "timestamp", "subject_id", "session_id", "recording_id",
    "raw_eeg", "label", "poor_signal", "source", "sampling_rate"
]


def append_csv(path: Path, row: dict) -> None:
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect TGAM raw EEG samples to CSV")
    parser.add_argument("--port", default="COM5", help="Serial port, e.g. COM5 or /dev/rfcomm0")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--label", default="calm", help="calm, stress, or a custom label")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--output", default="data/raw_eeg.csv")
    parser.add_argument("--subject", default="subject01", help="Subject identifier")
    parser.add_argument("--session", default=None, help="Recording session identifier")
    parser.add_argument("--recording", default=None, help="Individual recording identifier")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    session_id = args.session or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{args.subject}_{args.label}"
    recording_id = args.recording or f"{session_id}_r01"

    stop = threading.Event()

    def on_signal(_sig, _frame):
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
    except serial.SerialException as exc:
        print(f"CONNECTION: FAILED - {exc}", file=sys.stderr)
        return 2

    decoder = TGAMPacketParser()
    poor_signal = 0
    samples = 0
    start = time.monotonic()
    print(f"CONNECTED {args.port} @ {args.baud} | label={args.label} | session={session_id}")

    try:
        with ser:
            ser.reset_input_buffer()
            while not stop.is_set():
                elapsed = time.monotonic() - start
                if elapsed >= args.seconds:
                    break

                data = ser.read(ser.in_waiting or 1)
                if not data:
                    continue

                for kind, value in decoder.feed(data):
                    if kind == "poor_signal":
                        poor_signal = value
                        continue
                    append_csv(output, {
                        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        "raw_eeg": value,
                        "label": args.label,
                        "poor_signal": poor_signal,
                        "subject_id": args.subject,
                        "session_id": session_id,
                        "recording_id": recording_id,
                        "source": "real",
                        "sampling_rate": 512,
                    })
                    samples += 1
                    if samples % 512 == 0:
                        quality = "GOOD" if poor_signal == 0 else f"POOR({poor_signal})"
                        print(f"Samples: {samples} | Signal: {quality} | elapsed: {elapsed:.1f}s")
    finally:
        print(f"STOPPED | saved {samples} samples to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

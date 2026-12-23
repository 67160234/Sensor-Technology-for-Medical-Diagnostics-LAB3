#!/usr/bin/env python3
"""Collect a fixed number of real TGAM recordings sequentially, one process at a time."""
import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM4")
    parser.add_argument("--baud", type=int, default=57600)
    parser.add_argument("--label", default="bad")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--subject", default="subject01")
    parser.add_argument("--session", default=None)
    parser.add_argument("--output", default="data/raw_eeg.csv")
    args = parser.parse_args()

    project = Path(__file__).resolve().parent
    session = args.session or f"{args.label}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{args.subject}"

    for index in range(1, args.count + 1):
        recording = f"{session}_r{index:02d}"
        print(f"Recording {index}/{args.count} | label={args.label} | recording={recording}", flush=True)
        result = subprocess.run([
            sys.executable, str(project / "collect.py"),
            "--port", args.port,
            "--baud", str(args.baud),
            "--label", args.label,
            "--seconds", str(args.seconds),
            "--subject", args.subject,
            "--session", session,
            "--recording", recording,
            "--output", str(project / args.output),
        ], cwd=str(project), check=False)
        if result.returncode != 0:
            print(f"Collection stopped at recording {index}: collector exit code {result.returncode}", file=sys.stderr)
            return result.returncode

    print(f"COMPLETE: {args.count} recordings | session={session}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

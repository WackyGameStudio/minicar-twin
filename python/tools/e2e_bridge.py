"""End-to-end check: launch MiniCarTwin headless, connect over Twin Bridge gRPC, handshake, shut down.

Usage (from python/):
    uv run python tools/e2e_bridge.py
    uv run python tools/e2e_bridge.py --engine D:/EpicGames/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import grpc

from twin_common.bridge import TwinBridgeClient

PROJECT = Path(__file__).resolve().parents[2] / "MiniCarTwin.uproject"
DEFAULT_ENGINE = Path("D:/EpicGames/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for the server")
    args = parser.parse_args()

    command = [
        str(args.engine),
        str(PROJECT),
        "-game",
        "-nullrhi",
        "-unattended",
        "-nosound",
        "-nosplash",
        f"-TwinBridgePort={args.port}",
        "-log=TwinBridgeE2E.log",
    ]
    print("Launching:", " ".join(command))
    started = time.monotonic()
    process = subprocess.Popen(command)
    try:
        with TwinBridgeClient(f"127.0.0.1:{args.port}") as client:
            try:
                client.wait_until_ready(timeout=args.timeout)
            except grpc.FutureTimeoutError:
                print(f"FAIL: server not reachable within {args.timeout:.0f}s")
                return 1
            connect_seconds = time.monotonic() - started

            info = client.handshake()
            round_trips = []
            for _ in range(20):
                begin = time.perf_counter()
                client.get_info()
                round_trips.append((time.perf_counter() - begin) * 1000.0)
            round_trips.sort()

        print(f"OK: {info}")
        print(f"connected after {connect_seconds:.1f}s")
        print(f"GetInfo round trip over 20 calls: median {round_trips[10]:.2f} ms, max {round_trips[-1]:.2f} ms")
        return 0
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    sys.exit(main())

"""Shared lifecycle manager for launching MiniCarTwin UE5 offscreen for Lockstep clients."""

from __future__ import annotations

import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from minicar_twin.paths import REPO_ROOT
from twin_common.bridge import TwinBridgeClient

DEFAULT_ENGINE = Path("D:/EpicGames/UE_5.8/Engine/Binaries/Win64/UnrealEditor.exe")


@contextmanager
def launch_ue_lockstep(
    port: int = 50071,
    engine: Path = DEFAULT_ENGINE,
    log_name: str = "MiniCarLockstep.log",
    startup_timeout: float = 90.0,
    nullrhi: bool = False,
) -> Iterator[str]:
    address = f"127.0.0.1:{port}"
    render_flags = ["-nullrhi"] if nullrhi else ["-RenderOffscreen", "-windowed", "-ForceRes", "-ResX=640", "-ResY=480"]
    cmd = [
        str(engine),
        str(REPO_ROOT / "MiniCarTwin.uproject"),
        "-game",
        *render_flags,
        "-nosound",
        "-nosplash",
        "-unattended",
        "-MiniCarNoHUD",
        f"-TwinBridgePort={port}",
        f"-log={log_name}",
    ]
    proc = subprocess.Popen(cmd)
    try:
        with TwinBridgeClient(address) as bridge:
            bridge.wait_until_ready(timeout=startup_timeout)
        yield address
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

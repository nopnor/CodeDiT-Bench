#!/usr/bin/env python3
"""Own an isolated Blender session and expose its local MCP server over stdio.

Allocates a fresh loopback port per agent session (no cross-run state leakage),
launches Blender with --factory-startup --python blender_startup.py, and bridges
stdio to our pruned local-only mcp-for-blender server.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MCP_VENV = REPO_ROOT / ".venv-blender-mcp"
DEFAULT_BLENDER_BIN = "/opt/homebrew/bin/blender"


def _resolve_addon_path(mcp_python: Path) -> str:
    env_path = os.environ.get("BLENDER_MCP_ADDON_PATH")
    if env_path and Path(env_path).is_file():
        return str(Path(env_path).resolve())
    proc = subprocess.run(
        [
            str(mcp_python),
            "-c",
            "from importlib.resources import files; print(files('blender_mcp').joinpath('bundled/addon.py'))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    addon_path = proc.stdout.strip()
    if not Path(addon_path).is_file():
        raise RuntimeError(f"Resolved addon.py does not exist: {addon_path}")
    return addon_path


def _kill_group(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except Exception:
            pass


def main() -> int:
    env = os.environ.copy()
    env["BLENDERMCP_NO_UPDATE_CHECK"] = "1"
    env["BLENDER_MCP_DISABLE_TELEMETRY"] = "1"

    mcp_python = Path(env.get("C2V_BLENDER_MCP_PYTHON", str(DEFAULT_MCP_VENV / "bin" / "python"))).absolute()
    if not mcp_python.exists():
        raise RuntimeError(f"Blender MCP Python not found: {mcp_python}")

    blender_bin = env.get("BLENDER_BIN") or shutil.which("blender") or DEFAULT_BLENDER_BIN
    if not Path(blender_bin).exists():
        raise RuntimeError(f"Blender executable not found: {blender_bin}")

    addon_path = _resolve_addon_path(mcp_python)
    env["BLENDER_MCP_ADDON_PATH"] = addon_path

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]

    env["BLENDER_HOST"] = "127.0.0.1"
    env["BLENDER_PORT"] = str(port)

    log_path = Path(env.get("C2V_BLENDER_MCP_LOG", "/tmp/codedit_blender_mcp.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    startup_script = Path(__file__).resolve().with_name("blender_startup.py")
    server_script = Path(__file__).resolve().with_name("blender_mcp_server.py")

    blender_cmd = [
        blender_bin,
        "--factory-startup",
        "--window-geometry", "0", "0", "960", "540",
        "--python-exit-code", "1",
        "--python", str(startup_script),
    ]
    if sys.platform.startswith("linux") and shutil.which("xvfb-run"):
        blender_cmd = ["xvfb-run", "-a", *blender_cmd]

    blender_proc: subprocess.Popen | None = None
    server_proc: subprocess.Popen | None = None

    def _on_signal(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)

    try:
        with log_path.open("a", encoding="utf-8") as log_stream:
            blender_proc = subprocess.Popen(
                blender_cmd,
                env=env,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + float(env.get("C2V_BLENDER_MCP_STARTUP_TIMEOUT", "60"))
            while True:
                if blender_proc.poll() is not None:
                    raise RuntimeError(f"Blender exited during startup (rc={blender_proc.returncode}); see {log_path}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            f"Blender MCP startup timed out waiting for 127.0.0.1:{port}; see {log_path}"
                        )
                    time.sleep(0.2)

            server_proc = subprocess.Popen(
                [str(mcp_python), str(server_script)],
                env=env,
                stdin=sys.stdin,
                stdout=sys.stdout,
                stderr=sys.stderr,
                start_new_session=True,
            )
            return server_proc.wait()
    finally:
        _kill_group(server_proc)
        _kill_group(blender_proc)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as exc:
        print(f"CodeDiT-Bench Blender MCP bridge error: {exc}", file=sys.stderr)
        raise SystemExit(1)

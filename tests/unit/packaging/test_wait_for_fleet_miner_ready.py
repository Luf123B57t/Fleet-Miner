from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HELPER = ROOT / "packaging" / "Wait-ForFleetMinerReady.ps1"
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="readiness helper is Windows-only")


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200 if self.path == "/api/health" else 404)
        self.end_headers()

    def log_message(self, _format: str, *_args: object) -> None:
        pass


def _unused_port() -> int:
    with socket.socket() as socket_handle:
        socket_handle.bind(("127.0.0.1", 0))
        return socket_handle.getsockname()[1]


def _run_helper(port: int, process_id: int, log_path: Path, *, soft: int, hard: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HELPER),
            "-Port", str(port), "-BackendProcessId", str(process_id), "-StartupLogPath", str(log_path),
            "-SoftWarningSeconds", str(soft), "-HardTimeoutSeconds", str(hard),
            "-PollIntervalMilliseconds", "100", "-HealthRequestTimeoutSeconds", "1",
        ],
        capture_output=True, text=True, timeout=10, check=False,
    )


def test_readiness_helper_logs_soft_warning_then_accepts_delayed_health(tmp_path: Path) -> None:
    port = _unused_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _HealthHandler)
    command = [
        "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HELPER),
        "-Port", str(port), "-BackendProcessId", str(os.getpid()), "-StartupLogPath", str(tmp_path / "startup.log"),
        "-SoftWarningSeconds", "1", "-HardTimeoutSeconds", "8", "-PollIntervalMilliseconds", "100", "-HealthRequestTimeoutSeconds", "1",
    ]
    helper = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(2)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stdout, stderr = helper.communicate(timeout=10)
    finally:
        server.shutdown()
        server.server_close()

    assert helper.returncode == 0, stderr or stdout
    assert "still starting" in (tmp_path / "startup.log").read_text(encoding="utf-8")


def test_readiness_helper_reports_process_exit_before_ready(tmp_path: Path) -> None:
    exited = subprocess.Popen([sys.executable, "-c", "pass"])
    assert exited.wait(timeout=5) == 0

    result = _run_helper(_unused_port(), exited.pid, tmp_path / "startup.log", soft=1, hard=5)

    assert result.returncode == 10


def test_readiness_helper_times_out_when_owner_is_alive_and_health_never_arrives(tmp_path: Path) -> None:
    result = _run_helper(_unused_port(), os.getpid(), tmp_path / "startup.log", soft=1, hard=2)

    assert result.returncode == 20
    assert "hard startup timeout" in (tmp_path / "startup.log").read_text(encoding="utf-8")

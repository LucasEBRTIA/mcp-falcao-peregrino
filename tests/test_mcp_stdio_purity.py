"""Tests ensuring MCP stdio channel remains free of stray stdout prints."""

from __future__ import annotations

import io
import json
import subprocess
import sys


def test_stdio_guard_redirects_stdout_and_cli_doctor_json_is_clean() -> None:
    from mcp_falcao_peregrino.utils.stdio_guard import redirect_stdout_to_stderr

    fake_stdout = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = fake_stdout
    try:
        with redirect_stdout_to_stderr():
            print("noisy library banner that must go to stderr")
    finally:
        sys.stdout = old_stdout

    assert fake_stdout.getvalue() == ""

    proc = subprocess.run(
        [sys.executable, "-m", "mcp_falcao_peregrino.cli", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert "onnx_providers" in payload
    assert "models" in payload

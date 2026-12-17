"""Coordinator import stays inside the headless profile."""

import subprocess
import sys


def test_coordinator_import_stays_headless() -> None:
    script = """
import sys
import utm_lab
assert "utm_lab.execution" not in sys.modules
from utm_lab.execution.coordinator import Coordinator
assert Coordinator.__name__ == "Coordinator"
for name in ("streamlit", "plotly", "torch", "transformers"):
    assert name not in sys.modules
print("coordinator-headless-ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "coordinator-headless-ok" in completed.stdout

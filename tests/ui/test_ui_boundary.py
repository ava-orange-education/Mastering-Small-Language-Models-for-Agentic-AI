"""The UI package boundary does not import Streamlit or Plotly."""

import subprocess
import sys


def test_ui_package_import_stays_headless() -> None:
    script = """
import sys
import utm_lab.ui
assert utm_lab.ui.__doc__
assert "streamlit" not in sys.modules
assert "plotly" not in sys.modules
assert "utm_lab.ui.app" not in sys.modules
print("ui-boundary-ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "ui-boundary-ok" in completed.stdout

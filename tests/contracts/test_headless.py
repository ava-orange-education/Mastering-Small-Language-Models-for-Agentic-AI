"""Headless imports do not load optional UI or model packages."""

import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import pytest


def test_optional_packages_are_not_installed() -> None:
    for name in ("streamlit", "plotly", "torch", "transformers"):
        with pytest.raises(PackageNotFoundError):
            version(name)


def test_package_and_composition_root_stay_headless() -> None:
    script = """
import sys
import utm_lab
assert "utm_lab.catalog" not in sys.modules
assert "utm_lab.bootstrap" not in sys.modules
import utm_lab.bootstrap as bootstrap
app = bootstrap.compose()
assert len(app.catalog.units) == 21
assert app.catalog.experiments[0].availability == "available"
assert app.handler.calls == 0
assert app.runtime.acquire_count == 0
app.catalog.discover()
assert app.handler.calls == 0
assert app.runtime.acquire_count == 0
for name in ("streamlit", "plotly", "torch", "transformers"):
    assert name not in sys.modules
print("headless-ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "headless-ok" in completed.stdout

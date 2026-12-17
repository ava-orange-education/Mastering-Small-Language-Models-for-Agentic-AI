"""Smoke test for the installed headless package."""

import utm_lab


def test_utm_lab_imports() -> None:
    assert utm_lab.__name__ == "utm_lab"

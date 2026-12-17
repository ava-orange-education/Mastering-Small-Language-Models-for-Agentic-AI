"""AppTest coverage for the production A/Lab entry point."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

_APP = Path(__file__).resolve().parents[2] / "src" / "utm_lab" / "ui" / "app.py"


def _open() -> AppTest:
    app = AppTest.from_file(str(_APP), default_timeout=30)
    app.run()
    assert not app.exception
    return app


def _calls(app: AppTest) -> int:
    return int(app.session_state["application"].handler.calls)


def _exports(app: AppTest) -> int:
    return int(app.session_state["application"].storage.publish_count)


def _metrics(app: AppTest) -> dict[str, str]:
    return {item.label: item.value for item in app.metric}


def test_opening_presets_and_navigation_do_not_submit() -> None:
    app = _open()
    captions = [item.value for item in app.caption if " — " in item.value]
    assert len(captions) == 21
    assert captions[0].startswith("1. Compact Models")
    assert "ch01.kv_cache_estimator runnable" in captions[0]
    assert "ch02.single_head_causal_self_attention runnable" in captions[1]
    assert _calls(app) == 0
    app.button(key="preset-reference_dimensions").click().run()
    assert not app.exception
    assert _calls(app) == 0
    app.selectbox(key="unit").set_value("2. Chapter_02").run()
    assert not app.exception
    assert _calls(app) == 0
    assert not any("no runnable experiment" in item.value for item in app.markdown)
    assert app.selectbox(key="experiment").value.endswith("ch02.single_head_causal_self_attention")
    app.selectbox(key="unit").set_value("1. Chapter_01").run()
    assert _calls(app) == 0
    assert _exports(app) == 0


def test_presets_commit_exact_payloads_and_replay_does_not_rerun() -> None:
    app = _open()
    app.button(key="preset-reference_dimensions").click().run()
    app.button(key="run").click().run()
    assert not app.exception
    metrics = _metrics(app)
    assert metrics["kv_cache_bytes"] == "6291456"
    assert float(metrics["kv_cache_mib"]) == 6.0
    assert _calls(app) == 1
    text = " ".join(
        item.value
        for item in (*app.markdown, *app.text)
        if isinstance(item.value, str)
    )
    assert "The factor 2 counts keys and values." in text
    assert "Cached sequences have equal length." in text
    assert "model weights" in text
    assert "runtime workspaces" in text
    assert "C01-M04 KV cache size, Chapter_01, V15 pp. 5–6" in text
    checks = app.dataframe[1].value
    assert "pass" in checks.to_csv(index=False)
    assert "ch01.required_outputs" in checks.to_csv(index=False)
    frozen = app.dataframe[0].value
    assert "512" in frozen.to_csv(index=False)
    app.button(key="preset-reference_tokens_1024").click().run()
    assert _calls(app) == 1
    app.button(key="run").click().run()
    assert not app.exception
    metrics = _metrics(app)
    assert metrics["kv_cache_bytes"] == "12582912"
    assert float(metrics["kv_cache_mib"]) == 12.0
    assert _calls(app) == 2
    points = app.dataframe[2].value
    assert points["cached_tokens"].tolist() == [512, 1024]
    assert points["kv_cache_mib"].tolist() == [6.0, 12.0]
    assert len(app.get("plotly_chart")) == 1
    app.button(key="preset-reference_dimensions").click().run()
    app.button(key="run").click().run()
    assert _calls(app) == 2
    assert _metrics(app)["kv_cache_bytes"] == "6291456"
    app.run()
    assert _calls(app) == 2


def test_over_cap_input_preserves_the_committed_result() -> None:
    app = _open()
    app.button(key="preset-reference_dimensions").click().run()
    app.button(key="run").click().run()
    assert _calls(app) == 1
    app.number_input(key="param-cached_tokens").set_value(2000).run()
    assert _calls(app) == 1
    app.selectbox(key="unit").set_value("2. Chapter_02").run()
    app.selectbox(key="unit").set_value("1. Chapter_01").run()
    assert app.number_input(key="param-cached_tokens").value == 2000
    assert _calls(app) == 1
    app.button(key="run").click().run()
    assert not app.exception
    assert _calls(app) == 1
    assert any("parameter product exceeds the declared cap" in item.value for item in app.error)
    assert _metrics(app)["kv_cache_bytes"] == "6291456"
    assert float(_metrics(app)["kv_cache_mib"]) == 6.0


def test_export_is_explicit_and_bound_to_the_committed_run() -> None:
    app = _open()
    app.button(key="preset-reference_dimensions").click().run()
    app.button(key="run").click().run()
    app.button(key="preset-reference_tokens_1024").click().run()
    app.button(key="run").click().run()
    assert _exports(app) == 0
    assert _calls(app) == 2
    app.selectbox(key="displayed-run").set_value(app.session_state["runs"]["run-1"].run_id).run()
    app.button(key="export").click().run()
    assert _exports(app) == 1
    assert _calls(app) == 2
    payload = app.session_state["export_payload"].decode("utf-8")
    assert "6291456" in payload
    assert "resources/" not in payload
    assert "Traceback" not in payload
    assert len(app.download_button) == 1
    published = _exports(app)
    app.download_button[0].click().run()
    assert _exports(app) == published
    assert _calls(app) == 2
    app.selectbox(key="displayed-run").set_value("run-2").run()
    assert len(app.download_button) == 0
    assert _exports(app) == 1
    assert _metrics(app)["kv_cache_bytes"] == "12582912"
    app.run()
    assert _exports(app) == 1
    assert _calls(app) == 2

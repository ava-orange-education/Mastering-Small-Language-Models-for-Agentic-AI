"""Every Mode A experiment can be selected, preset, and run from A/Lab."""

import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from utm_lab.bootstrap import compose

_APP = Path(os.environ.get("UTM_LAB_APP", Path(__file__).resolve().parents[2] / "src" / "utm_lab" / "ui" / "app.py"))
_IDS = [item.experiment_id for item in compose().catalog.discover()]


def _open() -> AppTest:
    app = AppTest.from_file(str(_APP), default_timeout=60)
    app.run()
    assert not app.exception
    return app


def _label(experiment: object) -> str:
    return f"{experiment.title} — {experiment.experiment_id}"  # type: ignore[attr-defined]


@pytest.mark.parametrize("experiment_id", _IDS)
def test_each_experiment_preset_commits_required_outputs(experiment_id: str) -> None:
    app = _open()
    application = app.session_state["application"]
    experiment = next(item for item in application.catalog.discover() if item.experiment_id == experiment_id)
    unit = next(item for item in application.catalog.units if experiment_id in item.experiment_ids)
    app.selectbox(key="unit").set_value(f"{unit.display_order}. {unit.unit_id}").run()
    app.selectbox(key="experiment").set_value(_label(experiment)).run()
    assert not app.exception
    assert application.runtime.acquire_count == 0
    preset_id = "reference_dimensions" if experiment_id == "ch01.kv_cache_estimator" else "reader"
    app.button(key=f"preset-{preset_id}").click().run()
    assert not app.exception
    assert application.runtime.acquire_count == 0
    app.button(key="run").click().run()
    assert not app.exception, app.exception
    assert application.runtime.acquire_count == 1
    snapshot = app.session_state["runs"][app.session_state["displayed-run"]]
    assert snapshot.state == "succeeded"
    assert snapshot.result is not None and snapshot.resolved_request is not None
    assert snapshot.resolved_request.experiment_id == experiment_id
    present = {item.output_id for item in snapshot.result.outputs}
    required = {spec.output_id for spec in experiment.output_specs if spec.required}
    assert required <= present
    assert snapshot.result.provenance.source_refs
    assert all(ref.source_revision == "V15" for ref in snapshot.result.provenance.source_refs)


def test_scalar_edit_and_malformed_complex_input_keep_the_committed_result() -> None:
    app = _open()
    app.button(key="preset-reference_dimensions").click().run()
    app.button(key="run").click().run()
    assert app.session_state["application"].runtime.acquire_count == 1
    app.number_input(key="param-cached_tokens").set_value(256).run()
    app.button(key="run").click().run()
    assert not app.exception
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["kv_cache_bytes"] == "3145728"
    assert app.session_state["application"].runtime.acquire_count == 2
    app.selectbox(key="unit").set_value("2. Chapter_02").run()
    app.button(key="preset-reader").click().run()
    app.button(key="run").click().run()
    assert not app.exception
    committed = app.session_state["application"].runtime.acquire_count
    assert committed == 3
    original = app.text_area(key="param-w_v").value
    app.text_area(key="param-w_v").set_value("{").run()
    app.button(key="run").click().run()
    assert not app.exception
    assert app.session_state["application"].runtime.acquire_count == committed
    assert any("not valid JSON" in item.value for item in app.error)
    snapshot = app.session_state["runs"][app.session_state["displayed-run"]]
    assert snapshot.resolved_request.experiment_id == "ch02.single_head_causal_self_attention"
    app.text_area(key="param-w_v").set_value(original.replace("4", "5", 1)).run()
    app.button(key="run").click().run()
    assert not app.exception
    assert app.session_state["application"].runtime.acquire_count == committed + 1
    edited = app.session_state["runs"][app.session_state["displayed-run"]]
    assert edited.resolved_request.parameters["w_v"][0][0] == 5

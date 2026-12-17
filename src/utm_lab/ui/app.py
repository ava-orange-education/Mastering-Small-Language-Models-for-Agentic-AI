"""A/Lab entry point for the Mode A preview.

Launch the installed app with the preview environment:

    env -u PYTHONPATH .venv/bin/streamlit run \
        "$(env -u PYTHONPATH .venv/bin/python -c 'import pathlib, utm_lab; print(pathlib.Path(utm_lab.__file__).resolve().parent / "ui" / "app.py")')" \
        --server.headless true --server.address 127.0.0.1 --server.port 8765 \
        --browser.gatherUsageStats false
"""

import json
import math
from uuid import uuid4

import plotly.graph_objects as go
import streamlit as st

from utm_lab.bootstrap import compose
from utm_lab.contracts.requests import RunRequest
from utm_lab.contracts.units import CHAPTER1_EXPERIMENT_ID
from utm_lab.ui.reader import (
    action_id_for_draft,
    draft_from_widgets,
    format_cell,
    format_scalar,
    is_structured,
    presets_for,
    resolved_preset,
    widget_value,
)
from utm_lab.ui.workflow import comparison_points

_SCHEMA = "0.1.0"
_WIDGET_INT_LIMIT = (1 << 53) - 1


def main() -> None:
    st.set_page_config(page_title="UTM A/Lab", layout="wide")
    _ensure_session()
    _render_sidebar()
    _prepare_selection()
    units = st.session_state.application.catalog.units
    st.selectbox(
        "Unit",
        options=[f"{unit.display_order}. {unit.unit_id}" for unit in units],
        key="unit",
    )
    unit = _selected_unit()
    st.selectbox(
        "Experiment",
        options=[_experiment_label(item) for item in _experiments(unit.unit_id)],
        key="experiment",
    )
    _render_workspace(_selected_experiment())


def _ensure_session() -> None:
    if "application" in st.session_state:
        return
    application = compose()
    st.session_state.application = application
    st.session_state.session_id = f"ui-{uuid4().hex}"
    st.session_state.runs = {}
    st.session_state.drafts = {}
    st.session_state.active_preset = {}
    st.session_state.validation_error = None
    st.session_state.export_for = None
    st.session_state.export_payload = None
    st.session_state.export_name = None
    first = application.catalog.units[0]
    st.session_state.unit = f"{first.display_order}. {first.unit_id}"
    st.session_state.experiment = _experiment_label(_experiments(first.unit_id)[0])


def _render_sidebar() -> None:
    st.sidebar.header("Catalog")
    for unit in st.session_state.application.catalog.units:
        first = unit.experiment_ids[0] if unit.experiment_ids else "none"
        st.sidebar.caption(f"{unit.display_order}. {unit.title} — {first} runnable")


def _prepare_selection() -> None:
    unit = _selected_unit()
    experiments = _experiments(unit.unit_id)
    labels = [_experiment_label(item) for item in experiments]
    if st.session_state.get("experiment") not in labels:
        st.session_state.experiment = labels[0]
    experiment = _selected_experiment()
    previous = st.session_state.get("draft_experiment")
    if previous == experiment.experiment_id:
        return
    if previous is not None:
        _store_draft(previous)
    _ensure_draft(experiment)
    _write_widgets(experiment)
    st.session_state.draft_experiment = experiment.experiment_id
    st.session_state.validation_error = None


def _render_workspace(experiment: object) -> None:
    st.header(experiment.title)  # type: ignore[attr-defined]
    st.caption(experiment.question)  # type: ignore[attr-defined]
    if experiment.experiment_id == CHAPTER1_EXPERIMENT_ID:  # type: ignore[attr-defined]
        st.caption("Mode A analytical KV-cache payload estimate. Presets update the draft only.")
    else:
        st.caption("Mode A. Presets and edits update the draft only. Run submits the draft.")
    presets = presets_for(experiment.experiment_id)  # type: ignore[attr-defined]
    for preset in presets:
        st.button(
            preset["label"],
            key=f"preset-{preset['preset_id']}",
            on_click=_apply_preset,
            args=(experiment.experiment_id, preset["preset_id"]),  # type: ignore[attr-defined]
        )
    st.button(
        "Reset to preset",
        key="reset-preset",
        on_click=_apply_preset,
        args=(
            experiment.experiment_id,  # type: ignore[attr-defined]
            st.session_state.active_preset[experiment.experiment_id],  # type: ignore[attr-defined]
        ),
    )
    active = st.session_state.active_preset[experiment.experiment_id]  # type: ignore[attr-defined]
    st.caption(f"Draft preset: {active}")
    _render_fields(experiment)
    _store_draft(experiment.experiment_id)  # type: ignore[attr-defined]
    if st.button("Run", key="run"):
        _submit_draft(experiment)
    if st.session_state.validation_error:
        st.error(st.session_state.validation_error)
    _render_committed(experiment)


def _render_fields(experiment: object) -> None:
    draft = st.session_state.drafts[experiment.experiment_id]  # type: ignore[attr-defined]
    specs = [spec for spec in experiment.parameter_specs if spec.key in draft]  # type: ignore[attr-defined]
    scalars = [spec for spec in specs if not is_structured(spec)]
    structured = [spec for spec in specs if is_structured(spec)]
    if scalars:
        columns = st.columns(3)
        for index, spec in enumerate(scalars):
            with columns[index % 3]:
                _render_scalar(spec)
    for spec in structured:
        st.caption(
            f"{spec.key} ({spec.type}). {spec.description} "
            f"Limits: length {spec.max_length}, rows {spec.max_rows}, columns {spec.max_cols}."
        )
        st.text_area(spec.key, key=f"param-{spec.key}", height=140)


def _render_scalar(spec: object) -> None:
    key = f"param-{spec.key}"  # type: ignore[attr-defined]
    label = spec.key  # type: ignore[attr-defined]
    if spec.units:  # type: ignore[attr-defined]
        label = f"{label} ({spec.units})"  # type: ignore[attr-defined]
    kind = spec.type  # type: ignore[attr-defined]
    if kind == "bool":
        st.checkbox(label, key=key)
        return
    if kind == "enum":
        st.selectbox(label, options=list(spec.allowed_values), key=key)  # type: ignore[attr-defined]
        return
    if kind == "string":
        st.text_input(label, key=key, max_chars=spec.max_length)  # type: ignore[attr-defined]
        return
    kwargs: dict[str, object] = {"step": 1 if kind == "int" else float(spec.step or 0.1)}  # type: ignore[attr-defined]
    minimum = _widget_bound(kind, spec.minimum)  # type: ignore[attr-defined]
    maximum = _widget_bound(kind, spec.maximum)  # type: ignore[attr-defined]
    if minimum is not None:
        kwargs["min_value"] = minimum
    if maximum is not None:
        kwargs["max_value"] = maximum
    if spec.minimum is not None or spec.maximum is not None:  # type: ignore[attr-defined]
        st.caption(f"Declared limits {spec.minimum} to {spec.maximum}.")  # type: ignore[attr-defined]
    st.number_input(label, key=key, **kwargs)  # type: ignore[arg-type]


def _render_committed(experiment: object) -> None:
    experiment_id = experiment.experiment_id  # type: ignore[attr-defined]
    runs = {
        run_id: snapshot
        for run_id, snapshot in st.session_state.runs.items()
        if snapshot.resolved_request is not None
        and snapshot.resolved_request.experiment_id == experiment_id
    }
    if not runs:
        st.info("No committed run yet.")
        return
    run_ids = list(runs)
    if st.session_state.get("displayed-run") not in runs:
        st.session_state["displayed-run"] = run_ids[-1]
    selected = st.selectbox("Committed run", options=run_ids, key="displayed-run")
    snapshot = runs[selected]
    st.caption(_run_label(snapshot))
    result = snapshot.result
    resolved = snapshot.resolved_request
    assert result is not None and resolved is not None
    st.subheader(experiment.title)  # type: ignore[attr-defined]
    for output in result.outputs:
        if output.scalar is not None:
            st.metric(output.output_id, format_scalar(output.scalar))
            if output.scalar.unit:
                st.caption(f"{output.output_id} unit: {output.scalar.unit}")
    st.markdown("Frozen inputs")
    st.dataframe(
        [{"parameter": key, "value": _display_value(value)} for key, value in resolved.parameters.items()],
        hide_index=True,
    )
    st.markdown("Provenance")
    for item in result.provenance.limitations:
        st.text(item)
    for source in result.provenance.source_refs:
        st.text(
            f"{source.section_label}, {source.unit_id}, {source.source_revision} "
            f"pp. {source.printed_pages.start}–{source.printed_pages.end}"
        )
    st.markdown("Mandatory per-run checks")
    st.dataframe(
        [
            {
                "check_id": check.check_id,
                "revision": check.revision,
                "scope": check.scope,
                "status": check.status,
            }
            for check in result.checks
            if check.scope == "per_run" and check.mandatory
        ],
        hide_index=True,
    )
    if experiment_id == CHAPTER1_EXPERIMENT_ID:
        points = comparison_points(tuple(runs.values()))
        if len(points) >= 2:
            st.markdown("Committed comparison")
            st.dataframe(
                [{"cached_tokens": token, "kv_cache_mib": mib} for token, mib in points],
                hide_index=True,
            )
            figure = go.Figure(
                data=[
                    go.Scatter(
                        x=[token for token, _mib in points],
                        y=[mib for _token, mib in points],
                        mode="markers+lines",
                        name="committed MiB",
                    )
                ]
            )
            figure.update_layout(
                xaxis_title="cached_tokens",
                yaxis_title="kv_cache_mib",
                title="Committed KV-cache payload",
            )
            st.plotly_chart(figure, key="comparison-chart")
    for output in result.outputs:
        if output.table is None:
            continue
        st.markdown(output.output_id)
        if output.table.truncated:
            st.caption(f"Preview {len(output.table.rows)} of {output.table.total_count} rows.")
        rows = []
        for row in output.table.rows:
            rows.append(
                {column: format_cell(cell) for column, cell in zip(output.table.column_ids, row, strict=True)}
            )
        st.dataframe(rows, hide_index=True)
    if st.button("Export JSON", key="export"):
        _export(snapshot)
    if st.session_state.export_for == snapshot.run_id and st.session_state.export_payload is not None:
        st.download_button(
            f"Download {st.session_state.export_name}",
            data=st.session_state.export_payload,
            file_name=st.session_state.export_name,
            mime="application/json",
            key="download-export",
        )


def _apply_preset(experiment_id: str, preset_id: str) -> None:
    experiment = _experiment(experiment_id)
    preset = next(item for item in presets_for(experiment_id) if item["preset_id"] == preset_id)
    st.session_state.drafts[experiment_id] = resolved_preset(experiment, preset["values"])
    st.session_state.active_preset[experiment_id] = preset_id
    st.session_state.draft_experiment = experiment_id
    _write_widgets(experiment)


def _widget_bound(kind: str, value: object) -> int | float | None:
    if value is None:
        return None
    if kind == "int":
        number = int(value)  # type: ignore[arg-type]
        if abs(number) > _WIDGET_INT_LIMIT:
            return None
        return number
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or abs(number) > 1e15:
        return None
    return number


def _submit_draft(experiment: object) -> None:
    experiment_id = experiment.experiment_id  # type: ignore[attr-defined]
    draft_keys = st.session_state.drafts[experiment_id]
    widgets = {
        spec.key: st.session_state.get(f"param-{spec.key}")
        for spec in experiment.parameter_specs  # type: ignore[attr-defined]
        if spec.key in draft_keys
    }
    draft, message = draft_from_widgets(experiment, widgets)  # type: ignore[arg-type]
    if message is not None or draft is None:
        st.session_state.validation_error = message or "The draft is not valid."
        return
    st.session_state.validation_error = None
    st.session_state.drafts[experiment_id] = draft
    snapshot = st.session_state.application.coordinator.submit(
        st.session_state.session_id,
        RunRequest(
            contract_schema_version=_SCHEMA,
            action_id=action_id_for_draft(experiment_id, draft),
            experiment_id=experiment_id,
            experiment_version=_SCHEMA,
            mode="A",
            parameter_overrides=draft,
        ),
    )
    if snapshot.state != "succeeded" or snapshot.result is None:
        diagnostic = snapshot.diagnostic
        st.session_state.validation_error = (
            "The run was not committed."
            if diagnostic is None
            else f"{diagnostic.code}: {diagnostic.message}"
        )
        return
    st.session_state.runs[snapshot.run_id] = snapshot
    st.session_state["displayed-run"] = snapshot.run_id
    if st.session_state.export_for != snapshot.run_id:
        st.session_state.export_for = None
        st.session_state.export_payload = None
        st.session_state.export_name = None


def _ensure_draft(experiment: object) -> None:
    experiment_id = experiment.experiment_id  # type: ignore[attr-defined]
    if experiment_id in st.session_state.drafts:
        return
    preset = presets_for(experiment_id)[0]
    st.session_state.drafts[experiment_id] = resolved_preset(experiment, preset["values"])  # type: ignore[arg-type]
    st.session_state.active_preset[experiment_id] = preset["preset_id"]


def _write_widgets(experiment: object) -> None:
    draft = st.session_state.drafts[experiment.experiment_id]  # type: ignore[attr-defined]
    for spec in experiment.parameter_specs:  # type: ignore[attr-defined]
        if spec.key not in draft:
            continue
        value = draft[spec.key]
        if is_structured(spec) and isinstance(value, str):
            st.session_state[f"param-{spec.key}"] = value
        else:
            st.session_state[f"param-{spec.key}"] = widget_value(spec, value)


def _store_draft(experiment_id: str) -> None:
    experiment = _experiment(experiment_id)
    current = st.session_state.drafts.get(experiment_id, {})
    stored: dict[str, object] = {}
    for spec in experiment.parameter_specs:
        if spec.key not in current:
            continue
        key = f"param-{spec.key}"
        stored[spec.key] = st.session_state[key] if key in st.session_state else current[spec.key]
    st.session_state.drafts[experiment_id] = stored


def _export(snapshot: object) -> None:
    application = st.session_state.application
    run_id = snapshot.run_id  # type: ignore[attr-defined]
    storage_key = f"exports/{st.session_state.session_id}/{run_id}.json"
    artifact = application.coordinator.export_run(st.session_state.session_id, run_id, storage_key)
    payload = application.storage.read(artifact.storage_key)
    st.session_state.export_for = run_id
    st.session_state.export_payload = payload
    st.session_state.export_name = f"{run_id}.json"


def _selected_unit():
    label = st.session_state.unit
    unit_id = label.split(". ", 1)[1]
    return next(item for item in st.session_state.application.catalog.units if item.unit_id == unit_id)


def _experiments(unit_id: str) -> list[object]:
    unit = next(item for item in st.session_state.application.catalog.units if item.unit_id == unit_id)
    by_id = {item.experiment_id: item for item in st.session_state.application.catalog.discover()}
    return [by_id[experiment_id] for experiment_id in unit.experiment_ids]


def _experiment_label(experiment: object) -> str:
    return f"{experiment.title} — {experiment.experiment_id}"  # type: ignore[attr-defined]


def _selected_experiment():
    label = st.session_state.experiment
    experiment_id = label.rsplit(" — ", 1)[1]
    return _experiment(experiment_id)


def _experiment(experiment_id: str):
    return next(
        item
        for item in st.session_state.application.catalog.discover()
        if item.experiment_id == experiment_id
    )


def _run_label(snapshot: object) -> str:
    resolved = snapshot.resolved_request  # type: ignore[attr-defined]
    tokens = resolved.parameters.get("cached_tokens")
    if tokens is None:
        return f"{snapshot.run_id} {resolved.experiment_id}"  # type: ignore[attr-defined]
    return f"{snapshot.run_id} cached_tokens={tokens}"  # type: ignore[attr-defined]


def _display_value(value: object) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


main()

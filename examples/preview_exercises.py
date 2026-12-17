"""Reader exercises for Companion Lab 0.1.0 — Mode A Preview.

Run with the preview environment, from outside the source checkout:

    env -u PYTHONPATH .venv/bin/python examples/preview_exercises.py kv
    env -u PYTHONPATH .venv/bin/python examples/preview_exercises.py attention
    env -u PYTHONPATH .venv/bin/python examples/preview_exercises.py nll
    env -u PYTHONPATH .venv/bin/python examples/preview_exercises.py softmax

Add --vary to apply the one safe input change described in QUICKSTART.md.
"""

from __future__ import annotations

import math
import sys

from utm_lab.bootstrap import compose
from utm_lab.contracts.requests import RunRequest

_SCHEMA = "0.1.0"


def _submit(experiment_id: str, action_id: str, parameters: dict[str, object]):
    application = compose()
    snapshot = application.coordinator.submit(
        "preview",
        RunRequest(
            contract_schema_version=_SCHEMA,
            action_id=action_id,
            experiment_id=experiment_id,
            experiment_version=_SCHEMA,
            mode="A",
            parameter_overrides=parameters,
        ),
    )
    if snapshot.state != "succeeded" or snapshot.result is None:
        diagnostic = snapshot.diagnostic
        detail = "no diagnostic" if diagnostic is None else f"{diagnostic.code}: {diagnostic.message}"
        raise SystemExit(f"{experiment_id} {action_id} was not committed ({detail})")
    return {item.output_id: item for item in snapshot.result.outputs}


def _scalar(outputs: dict, output_id: str) -> float:
    scalar = outputs[output_id].scalar
    if scalar is None or not isinstance(scalar.value, (int, float)):
        raise SystemExit(f"{output_id} has no numeric scalar")
    if not math.isfinite(float(scalar.value)):
        raise SystemExit(f"{output_id} is not finite")
    return float(scalar.value)


def _cell(outputs: dict, output_id: str, row: int, column: int) -> float:
    table = outputs[output_id].table
    if table is None:
        raise SystemExit(f"{output_id} has no table")
    value = table.rows[row][column].value
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise SystemExit(f"{output_id}[{row}][{column}] is not finite")
    return float(value)


def kv(vary: bool) -> None:
    if vary:
        raise SystemExit("kv compares the two A/Lab presets; it has no --vary mode")
    outputs = _submit(
        "ch01.kv_cache_estimator",
        "kv-512",
        {
            "layers": 12,
            "kv_heads": 4,
            "head_dim": 64,
            "batch": 1,
            "cached_tokens": 512,
            "bytes_per_element": 2,
        },
    )
    other = _submit(
        "ch01.kv_cache_estimator",
        "kv-1024",
        {
            "layers": 12,
            "kv_heads": 4,
            "head_dim": 64,
            "batch": 1,
            "cached_tokens": 1024,
            "bytes_per_element": 2,
        },
    )
    print(
        "kv "
        f"cached_tokens=512 "
        f"bytes={int(_scalar(outputs, 'kv_cache_bytes'))} "
        f"mib={_scalar(outputs, 'kv_cache_mib'):.1f} "
        f"cached_tokens=1024 "
        f"bytes={int(_scalar(other, 'kv_cache_bytes'))} "
        f"mib={_scalar(other, 'kv_cache_mib'):.1f}"
    )


def attention(vary: bool) -> None:
    first_value = 5 if vary else 4
    outputs = _submit(
        "ch02.single_head_causal_self_attention",
        "attention",
        {
            "x": [[1, 0], [0, 1]],
            "w_q": [[0, 0, 0, 0], [1, 1, 1, 1]],
            "w_k": [[1, 1, 1, 1], [0, 0, 0, 0]],
            "w_v": [[first_value, 7], [2, 5]],
        },
    )
    print(
        "attention "
        f"w_v00={first_value} "
        f"key_dimension={int(_scalar(outputs, 'key_dimension'))} "
        f"value_dimension={int(_scalar(outputs, 'value_dimension'))} "
        f"first_output={_cell(outputs, 'attention_output', 0, 2):.1f},"
        f"{_cell(outputs, 'attention_output', 1, 2):.1f} "
        f"first_mask={int(_cell(outputs, 'causal_mask', 0, 2))},"
        f"{int(_cell(outputs, 'causal_mask', 1, 2))}"
    )


def nll(vary: bool) -> None:
    mask = [True, False] if vary else [True, True]
    outputs = _submit(
        "ch03.causal_nll_entropy",
        "nll",
        {
            "tokens": [0, 2, 1],
            "logits": [[0.0, 0.0, math.log(2.0)], [math.log(4.0), 0.0, 0.0]],
            "mask": mask,
        },
    )
    print(
        "nll "
        f"mask={int(mask[0])},{int(mask[1])} "
        f"active_count={int(_scalar(outputs, 'active_count'))} "
        f"total_nll={_scalar(outputs, 'total_nll'):.12g} "
        f"mean_nll={_scalar(outputs, 'mean_nll'):.12g} "
        f"perplexity={_cell(outputs, 'perplexity', 0, 0):.12g}"
    )


def softmax(vary: bool) -> None:
    milli = 500 if vary else 1000
    outputs = _submit(
        "appc.temperature_softmax_and_greedy",
        "softmax",
        {
            "vocabulary_ids": [11, 3, 7],
            "logits": [2, 1, 0],
            "temperature_milli": milli,
        },
    )
    print(
        "softmax "
        f"temperature_milli={milli} "
        f"temperature={_scalar(outputs, 'temperature'):.3f} "
        f"greedy_id={int(_scalar(outputs, 'greedy_id'))} "
        f"probabilities="
        f"{_cell(outputs, 'probabilities', 0, 2):.16f},"
        f"{_cell(outputs, 'probabilities', 1, 2):.16f},"
        f"{_cell(outputs, 'probabilities', 2, 2):.16f}"
    )


def main(argv: list[str]) -> None:
    vary = "--vary" in argv
    names = [item for item in argv if not item.startswith("-")]
    if len(names) != 1 or names[0] not in {"kv", "attention", "nll", "softmax"}:
        raise SystemExit("usage: preview_exercises.py {kv,attention,nll,softmax} [--vary]")
    {"kv": kv, "attention": attention, "nll": nll, "softmax": softmax}[names[0]](vary)


if __name__ == "__main__":
    main(sys.argv[1:])

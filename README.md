# Companion Lab 0.1.0 — Mode A

Browser companion for the Mode A experiments in this repository,
[Mastering Small Language Models for Agentic AI](https://github.com/ava-orange-education/Mastering-Small-Language-Models-for-Agentic-AI).

The lab lists 21 units, from Chapter 1 through Chapter 18 and then Appendix A, B, and C. Each of the 103 Mode A experiments has a packaged synthetic preset, editable inputs, and a Run button. Mode B, Mode C, model weights, and notebooks are not part of this tree.

The lab is covered by the MIT license in `LICENSE`. Copyright (c) 2026 ava-orange-education.

The `description` field in `pyproject.toml` still says “Interactive companion lab for Ultimate Transformer Models for Compact and Agentic AI Systems.” That working title does not match the repository name. It is unchanged from the qualified source so the published tree stays identical to the source that produced the qualified wheel.

## Verified on Windows 11 with Ubuntu on WSL2

These commands were run on Ubuntu under WSL2, CPython 3.12, with [uv](https://docs.astral.sh/uv/). Do not set `PYTHONPATH`.

### Install with the local uv cache

This path was run in this checkout with the machine’s existing uv cache. `uv sync` reused cached wheels and did not need a download for packages already present.

```bash
uv sync --frozen --extra ui --no-dev
```

`uv.lock` is the reproducible lock. `--frozen` refuses to update it. The `ui` extra installs Streamlit and Plotly.

### Install with an empty uv cache

This path was run with `UV_CACHE_DIR` pointed at a new empty directory and `UV_PROJECT_ENVIRONMENT` pointed at `/tmp/utm-empty-venv`, so the download did not replace the cache-backed `.venv`. uv fetched the locked wheels, installed the same 40 packages, and imported `utm_lab` 0.1.0 from this checkout. On a fresh clone the same install is:

```bash
UV_CACHE_DIR=/tmp/utm-empty-uv-cache uv sync --frozen --extra ui --no-dev
```

Use a fresh empty directory for `UV_CACHE_DIR`. An offline install (`UV_OFFLINE=1`) works only when the cache already contains the locked wheels. That offline command was the local-cache check above, not the empty-cache check.

`requirements.txt` is the hashed export of the same frozen `ui` extra, without the project itself. It records the dependency set used when the qualified wheel was installed. Installing from this source uses `uv sync` above, not that file.

## Start the lab

From this directory, after the install:

```bash
env -u PYTHONPATH STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
  .venv/bin/streamlit run \
  "$(env -u PYTHONPATH .venv/bin/python -c 'import pathlib, utm_lab; print(pathlib.Path(utm_lab.__file__).resolve().parent / "ui" / "app.py")')" \
  --server.headless true --server.address 127.0.0.1 --server.port 8765 \
  --browser.gatherUsageStats false
```

Open http://127.0.0.1:8765 in a browser on the same machine.

1. Leave **Unit** on `1. Chapter_01` — Compact Models in the Post-Scaling Era.
2. Leave **Experiment** on `KV cache estimator — ch01.kv_cache_estimator`. The 512-token preset is already loaded. Loading it does not run the experiment.
3. Press **Run**. The committed result is `kv_cache_bytes` 6291456 and `kv_cache_mib` 6.0.
4. Choose **1024-token preset**, then **Run**. The committed result is `kv_cache_bytes` 12582912 and `kv_cache_mib` 12.0.

Choosing another unit or experiment loads its preset and does not submit a run. **Reset to preset** restores the draft. **Run** submits only the draft on screen.

## Optional Python examples

```bash
env -u PYTHONPATH .venv/bin/python examples/preview_exercises.py kv
```

Expected output:

```text
kv cached_tokens=512 bytes=6291456 mib=6.0 cached_tokens=1024 bytes=12582912 mib=12.0
```

The same script also runs `attention`, `nll`, and `softmax`.

## Tests

The synthetic tests are under `tests/`. They do not need the book manuscript, figures, or a private knowledge base.

```bash
uv sync --frozen --extra ui --group dev
env -u PYTHONPATH .venv/bin/python -m pytest tests/ui -q
```

The UI route test covers all 103 experiments. On the qualified source this checkout was copied from, that run was 103 passed and 0 failed.

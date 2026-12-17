# Companion Lab 0.1.0 — Mode A

Browser companion for the Mode A experiments in *Ultimate Transformer Models for Compact and Agentic AI Systems*. The source is in the AVA repository [Mastering-Small-Language-Models-for-Agentic-AI](https://github.com/ava-orange-education/Mastering-Small-Language-Models-for-Agentic-AI).

**Version 0.1.0 — Mode A.** This first version includes 103 interactive experiments across all 18 chapters and three appendices. Each experiment comes with a synthetic preset, editable inputs, and a **Run** button. Modes B and C, model weights, and notebooks are outside the scope of this version.

The lab is covered by the MIT license in `LICENSE`. Copyright (c) 2026 ava-orange-education.

## Quick start

Run the commands below in a Linux terminal. On Windows 11, use the Ubuntu terminal in [WSL2](https://learn.microsoft.com/windows/wsl/install). Then open the lab in your regular browser on the same computer. The setup has been tested on Ubuntu in WSL2 and on Linux with Chromium.

### 1. Check the prerequisites

Have Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) available in your terminal. The project uses Python 3.12. If you need that version, run `uv python install 3.12`. The first setup needs an internet connection to clone the repository and download dependencies.

### 2. Clone and install

```bash
git clone https://github.com/ava-orange-education/Mastering-Small-Language-Models-for-Agentic-AI.git
cd Mastering-Small-Language-Models-for-Agentic-AI
uv sync --frozen --extra ui --no-dev
```

This creates `.venv` and installs the dependencies from `uv.lock`, including Streamlit and Plotly. Run the remaining commands from this repository directory.

### 3. Start the lab

```bash
env -u PYTHONPATH .venv/bin/streamlit run src/utm_lab/ui/app.py \
  --server.headless true --server.address 127.0.0.1 --server.port 8765 \
  --browser.gatherUsageStats false
```

Wait for Streamlit to print the local URL, then open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser. Keep the terminal open while you use the lab. If port `8765` is already in use, change `--server.port 8765` to an available port and open the matching URL. Press **Ctrl+C** in the terminal to stop the server. To use the lab again, return to the repository directory and repeat the start command.

## Run your first experiment

1. Leave **Unit** on `1. Chapter_01` and **Experiment** on `KV cache estimator — ch01.kv_cache_estimator`. The 512-token preset is already loaded.
2. Click **Run**. The expected KV-cache payload is **6,291,456 bytes (6 MiB)**.
3. Select **1024-token preset**, then click **Run** again. The expected result is **12,582,912 bytes (12 MiB)**.

To explore another topic, choose its **Unit** and **Experiment**. You can run the included preset as is or edit the input fields first. Choosing a preset or editing an input prepares a draft. **Run** executes that draft, and **Reset to preset** restores the active preset values. To save a completed result, select it, click **Export JSON**, and use the download button.

## Offline use

After installation, the experiments run locally on the supplied or edited inputs. To reinstall without internet access, the dependencies must already be in your uv cache. In that case run `uv sync --offline --frozen --extra ui --no-dev`.

## Optional Python examples

```bash
env -u PYTHONPATH .venv/bin/python examples/preview_exercises.py kv
```

The `kv` example prints the same 512- and 1024-token results. You can also pass `attention`, `nll`, or `softmax`.

## Tests

To run the optional UI tests, install the development dependencies and run pytest from the repository directory:

```bash
uv sync --frozen --extra ui --group dev
env -u PYTHONPATH .venv/bin/python -m pytest tests/ui -q
```

The UI tests include a preset run for each of the 103 experiments.

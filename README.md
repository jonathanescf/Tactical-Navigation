# Tactical Navigation

Simulation of an autonomous surface vehicle (USV) with a GCS-style GUI.

## Requirements

- Python >= 3.13
- [uv](https://docs.astral.sh/uv/)
- A display (the GUI uses the Qt backend, PyQt6 is installed by `uv sync`)

## Install

```bash
git clone <repository-url>
cd Tactical-Navigation
uv sync
```

## Activate the virtual environment

`uv sync` creates the environment in `.venv/`. Activate it from the project root:

```bash
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
```

The prompt then shows `(tactical-navigation)`. To leave the environment:

```bash
deactivate
```

All commands below assume the environment is active.

## Run the simulation

```bash
python main.py 
```

or

```bash
python3 main.py 
```


The scenario is selected by editing `path_scenario` in `main()` inside `main.py`.
Available scenarios are in `scenarios/*.toml`.

## Run the tests

```bash
pytest            # run everything in tests/
pytest -v         # one line per test
pytest -s         # show print output
pytest -x         # stop at the first failure
pytest -k name    # run tests whose name contains "name"
pytest tests/test_file.py::test_name   # a single test
```

Plots are hidden by default. To display them:

```bash
pytest -s --show-plots
```

pytest configuration lives in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

The `--show-plots` option is declared in `tests/conftest.py`.

## Without activating the environment

Prefix any command with `uv run` and `uv` uses `.venv/` automatically:

```bash
uv run python main.py
uv run pytest
```

## Conventions

- Test files: `tests/test_*.py`, test functions: `test_*`.
- Never import `src.graphics.graphical_interface` in a test (it opens a Qt window).
- Timing results depend on the machine: `test_time` measures the cost of one tick
  and is only meaningful as a benchmark, not as a pass/fail test.

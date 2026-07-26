# Task 1 report: project foundation and typed configuration

## Implementation

- Added Python package metadata, dependency ranges, dev extras, lint/type/test settings, and the `coursepulse` entry point.
- Added immutable `Settings` with environment-backed data, artifact, and demo directories.
- Added the Typer `doctor` command. A no-op application callback keeps `doctor` as an explicit subcommand with the installed Typer version.
- Added the requested CLI test, ignore rules, MIT license, lock file, and a minimal bootstrap README.

`README.md` was outside the brief's initial file list. It was added with parent approval because the required `readme = "README.md"` made `uv sync --extra dev` fail when the file was absent. Task 8 is expected to replace it.

## RED evidence

```text
$ uv run pytest tests/test_cli.py -v
error: Failed to spawn: `pytest`
Caused by: No such file or directory (os error 2)
```

After the first successful dependency sync, the test also exposed Typer's single-command behavior:

```text
assert result.exit_code == 0
E assert 2 == 0
```

Adding the application callback made `coursepulse doctor` an explicit command, as required by the test.

## GREEN evidence

```text
$ uv run pytest tests/test_cli.py -v
collected 1 item
tests/test_cli.py .
1 passed in 0.01s

$ uv run ruff check .
All checks passed!

$ uv run mypy src
Success: no issues found in 3 source files

$ COURSEPULSE_DATA_DIR=/tmp/coursepulse-raw COURSEPULSE_ARTIFACT_DIR=/tmp/coursepulse-artifacts uv run coursepulse doctor
Python 3.11+
Runtime: 3.11.15
Data: /tmp/coursepulse-raw
Artifacts: /tmp/coursepulse-artifacts
```

## Commands run

```text
uv run pytest tests/test_cli.py -v
uv sync --extra dev
uv sync --extra dev --no-editable
uv run pytest tests/test_cli.py -v
uv run ruff check .
uv run mypy src
uv run coursepulse doctor
COURSEPULSE_DATA_DIR=/tmp/coursepulse-raw COURSEPULSE_ARTIFACT_DIR=/tmp/coursepulse-artifacts uv run coursepulse doctor
git diff --check
```

## Files changed

- `.gitignore`
- `LICENSE`
- `README.md`
- `pyproject.toml`
- `uv.lock`
- `src/coursepulse/__init__.py`
- `src/coursepulse/config.py`
- `src/coursepulse/cli.py`
- `tests/test_cli.py`

## Self-review

- Kept the pre-existing `.worktrees/` ignore rule.
- The doctor output uses `Path` string conversion, so test-provided absolute paths appear unchanged.
- Settings stays side-effect free. It reads defaults and does not create directories.
- `git diff --check` passed.

## Concern

On this interpreter, `uv sync --extra dev` installs Hatchling's editable path as `_editable_impl_coursepulse.pth`. Python 3.11.15 skips underscore-prefixed `.pth` files, so imports fail in that editable environment. The mandatory sync completed and created `uv.lock`; `uv sync --extra dev --no-editable` was then used for test and CLI execution. This is an environment/toolchain behavior, not a package-source failure.

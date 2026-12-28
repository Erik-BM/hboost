"""Every script in examples/ runs from start to end, so the examples keep up with the code."""

import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"
SCRIPTS = sorted(path for path in EXAMPLES.glob("*.py") if not path.name.startswith("_"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_an_example_runs_to_its_end(script, monkeypatch):
    if script.stem == "tuning":
        pytest.importorskip("sklearn")
        pytest.importorskip("optuna")
    monkeypatch.syspath_prepend(str(EXAMPLES))  # The scripts import their data from _data.py next to them.
    runpy.run_path(str(script), run_name="__main__")

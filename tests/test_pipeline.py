"""dvc.yaml pipeline (issue #70 phase 3) -- checks that need no data artifacts."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _config_literals() -> dict:
    """Top-level constants of config.py that are plain literals -- what DVC can read as params."""
    out = {}
    for node in ast.parse((ROOT / "config.py").read_text(encoding="utf-8")).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        if isinstance(target, ast.Name) and getattr(node, "value", None) is not None:
            try:
                out[target.id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def _has_tuple(value) -> bool:
    if isinstance(value, tuple):
        return True
    if isinstance(value, dict):
        return any(_has_tuple(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_tuple(v) for v in value)
    return False


class TestDvcYaml:
    def _stages(self) -> dict:
        yaml = pytest.importorskip("yaml")
        return yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]

    def test_params_are_readable_literals(self):
        """A param that isn't a literal (a comprehension, a Path) or holds a tuple
        breaks `dvc params diff` / `dvc exp run -S` -- MLP_PARAMS.hidden_sizes was
        a tuple until the pipeline was added."""
        literals = _config_literals()
        for name, stage in self._stages().items():
            for entry in stage.get("params", []):
                for key in entry.get("config.py", []):
                    assert key in literals, f"{name}: config.py:{key} is not a literal DVC can read"
                    assert not _has_tuple(literals[key]), f"{name}: config.py:{key} holds a tuple"

    def test_code_deps_exist(self):
        for name, stage in self._stages().items():
            for dep in stage.get("deps", []):
                if dep.endswith(".py"):
                    assert (ROOT / dep).exists(), f"{name}: missing dep {dep}"


class TestBacktestMetrics:
    def test_windows_and_market(self, monkeypatch):
        from scripts import backtest_v1

        n = 100
        rng = np.random.default_rng(0)
        prob = rng.uniform(0.2, 0.8, n)
        target = (rng.uniform(size=n) < prob).astype(int)
        results = pd.DataFrame({
            "fight_id": [f"f{i}" for i in range(n)],
            "date": pd.date_range("2024-01-01", periods=n, freq="7D"),
            "target": target,
            "prob_red": prob,
        })
        results["year"] = results["date"].dt.year
        results["correct"] = ((prob >= 0.5).astype(int) == target).astype(int)
        # Odds for every other fight.
        market = pd.DataFrame({"fight_id": results["fight_id"],
                               "market_red": np.where(np.arange(n) % 2 == 0, 0.6, np.nan)})
        monkeypatch.setattr(backtest_v1, "_experience_frame", lambda: market)

        m = backtest_v1._metrics(results, 2025)
        split = int(n * backtest_v1.TRAIN_TEST_SPLIT)
        hold = split + (n - split) // 2
        assert m["test_first_half"]["fights"] == hold - split
        assert m["holdout"]["fights"] == n - hold
        assert m["from_2025"]["fights"] == int((results["year"] >= 2025).sum())
        assert m["holdout_with_odds"]["fights"] == int((np.arange(hold, n) % 2 == 0).sum())
        assert 0 < m["holdout"]["log_loss"] < 1

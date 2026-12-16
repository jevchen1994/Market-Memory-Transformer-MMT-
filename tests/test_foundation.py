"""Smoke tests for the package and illustrative configurations."""

from importlib import import_module
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_package_namespaces_import() -> None:
    """Every planned package namespace can be imported."""
    for name in ("mmt", "mmt.data", "mmt.models", "mmt.cache",
                 "mmt.training", "mmt.evaluation", "mmt.utils"):
        module = import_module(name)
        assert module.__name__ == name
        assert module.__file__ is not None


def test_example_configurations_are_consistent() -> None:
    """Example settings are parseable and mutually consistent."""
    configs = {}
    for name in ("data", "model", "training", "cache"):
        with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as file:
            configs[name] = yaml.safe_load(file)

    model = configs["model"]
    assert model["hidden_dim"] % model["num_heads"] == 0
    assert all(horizon > 0 for horizon in model["horizons"])
    assert set(model["tasks"]) == set(configs["training"]["task_weights"])
    assert configs["data"]["split"]["method"] == "chronological"
    assert configs["data"]["split"]["purge_overlapping_targets"]
    assert configs["data"]["normalization"]["fit_on"] == "train"
    assert configs["data"]["timestamps"]["require_availability_time"]
    assert configs["cache"]["rolling"]["window_size"] > 0
    assert configs["cache"]["rolling"]["refresh"]["interval_tokens"] > 0

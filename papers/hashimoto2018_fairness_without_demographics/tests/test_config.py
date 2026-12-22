"""Tests of the settings and their validation."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from optora_reproductions.config import load_config

from ..config import Config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def smoke() -> Config:
    return load_config(CONFIGS / "smoke.toml", Config)


def test_full_config_uses_the_settings_of_the_authors_code() -> None:
    config = load_config(CONFIGS / "full.toml", Config)

    assert config.replicates == tuple(range(10)) and config.rounds == 500
    assert (config.initial_users, config.new_users) == (1000.0, 50.0)
    assert (config.retention_scale, config.retention_cap) == (0.85, 0.99)
    assert (config.held_out, config.steps) == (5000, 2000)
    assert (config.erm_learning_rate, config.dro_learning_rate) == (0.01, 0.1)
    assert (config.alpha_min, config.fixed_eta) == (0.2, 0.95)
    assert (config.window, config.report_round) == (50, 450)
    assert config.minority_fractions == (0.01, 0.05, 0.07, 0.1, 0.15, 0.2, 0.5)
    assert (config.imbalance_samples, config.imbalance_steps) == (10_000, 5000)
    assert (config.median_minority, config.median_alpha_min) == (0.1, 0.1)
    assert config.dtype == "float64"


def test_report_round_may_end_exactly_at_the_last_round() -> None:
    config = smoke()

    dataclasses.replace(config, report_round=config.rounds - config.window)


@pytest.mark.parametrize(
    "changes",
    [
        {"replicates": ()},
        {"replicates": (0, 0)},
        {"imbalance_seeds": ()},
        {"median_seeds": (1, 1)},
        {"rounds": 0},
        {"window": 0},
        {"report_round": -1},
        {"report_round": 5},
        {"initial_users": 0.0},
        {"new_users": -1.0},
        {"retention_scale": 0.0},
        {"retention_cap": 0.0},
        {"retention_cap": 1.5},
        {"held_out": 1},
        {"imbalance_held_out": 1},
        {"imbalance_samples": 1},
        {"steps": 0},
        {"imbalance_steps": 0},
        {"erm_learning_rate": 0.0},
        {"dro_learning_rate": -0.1},
        {"imbalance_learning_rate": 0.0},
        {"fixed_eta": 0.0},
        {"alpha_min": 0.0},
        {"alpha_min": 1.0},
        {"median_alpha_min": 1.0},
        {"median_minority": 0.0},
        {"minority_fractions": ()},
        {"minority_fractions": (0.01, 1.0)},
        {"median_samples": 1},
        {"median_grid_points": 2},
        {"dtype": "float16"},
    ],
)
def test_invalid_settings_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(smoke(), **changes)

"""Tests of the settings and their validation."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch

from optora_reproductions.config import load_config

from ..config import Config, lambda_grid

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def smoke() -> Config:
    return load_config(CONFIGS / "smoke.toml", Config)


def test_lambda_grid_is_a_base_ten_logarithmic_grid() -> None:
    grid = lambda_grid((-2.0, 1.0, 4))

    expected = torch.tensor([0.01, 0.1, 1.0, 10.0], dtype=torch.float64)
    assert grid.dtype == torch.float64
    assert torch.allclose(grid, expected, rtol=1e-12, atol=0.0)


def test_lambda_grid_with_one_point_is_its_first_exponent() -> None:
    assert lambda_grid((3.0, 5.0, 1)).tolist() == [1000.0]


@pytest.mark.parametrize("spec", [(), (0.0, 1.0), (0.0, 1.0, 0), (0.0, 1.0, 2.5)])
def test_lambda_grid_rejects_a_malformed_spec(spec: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="grid spec"):
        lambda_grid(spec)


def test_full_config_uses_the_settings_of_the_notebooks() -> None:
    config = load_config(CONFIGS / "full.toml", Config)

    assert (config.easy_num_samples, config.hard_num_samples) == (100, 20)
    assert (config.easy_noise_std, config.hard_noise_std) == (0.1, 1.0)
    assert (config.easy_trials, config.hard_trials) == (100, 1000)
    assert config.population_size == 10_000 and config.bandwidth == 1.0
    assert lambda_grid(config.easy_norm_grid).shape == (13,)
    assert lambda_grid(config.hard_code_grid).shape == (25,)
    assert config.dtype == "float64"


@pytest.mark.parametrize(
    "changes",
    [
        {"population_size": 1},
        {"bandwidth": 0.0},
        {"easy_num_samples": 1},
        {"hard_num_samples": 1},
        {"easy_noise_std": -0.1},
        {"hard_trials": 1},
        {"easy_product_grid": (0.0, 1.0)},
        {"hard_code_grid": (0.0, 1.0, 0)},
        {"cutoff": 1.0},
        {"check_cutoff": 0.0},
        {"cutoff": 1e-10, "check_cutoff": 1e-8},
        {"newton_iterations": 0},
        {"trial_batch": 0},
        {"mmd_seeds": ()},
        {"mmd_seeds": (0, 0)},
        {"lemma51_num_samples": 1},
        {"lemma52_num_samples": 1},
        {"loss_lambda": 0.0},
        {"radius_fractions": ()},
        {"radius_fractions": (0.5, 1.0)},
        {"lemma52_coefficients": ()},
        {"lemma52_coefficients": (1.0,)},
        {"lemma52_coefficients": (0.0, 1.0)},
        {"lemma52_coefficients": (1.0, -1.0)},
        {"dtype": "float16"},
    ],
)
def test_invalid_settings_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(smoke(), **changes)

"""Tests of the claim values, the curve record and the summary table."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from optora_reproductions.config import load_config

from ..config import Config
from ..data import population, target
from ..run import (
    ARMS,
    Identities,
    Regime,
    check_identities,
    claim_seeds,
    claim_values,
    curve_record,
    fit_regime,
    table,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
F64 = torch.float64


def smoke() -> Config:
    return load_config(CONFIGS / "smoke.toml", Config)


def regime(norm: list[list[float]], product: list[list[float]]) -> Regime:
    lambdas = torch.tensor([0.1, 1.0], dtype=F64)
    rmse = {arm: torch.tensor(product, dtype=F64) for arm in ARMS}
    rmse["norm"] = torch.tensor(norm, dtype=F64)
    return Regime(
        lambdas={arm: lambdas for arm in ARMS},
        rmse=rmse,
        decrement={"product": 1e-12, "code": 2e-12, "product_check": 3e-12},
        rank={"cutoff": 9.5, "check_cutoff": 11.0},
    )


def identities() -> Identities:
    return Identities(
        [1e8, 1e9], [1e-12, 0.0], [1e-3, 2e-2], [1e-13, 1e-14], [3.0, 3.0]
    )


def test_best_strength_is_the_lowest_mean_over_trials() -> None:
    fitted = regime([[0.3, 0.2], [0.1, 0.3]], [[0.5, 0.1], [0.5, 0.2]])

    assert fitted.best("norm") == 0
    assert fitted.best("product") == 1


def test_gaps_are_paired_at_each_arms_best_strength() -> None:
    easy = regime([[0.3, 0.2], [0.1, 0.3]], [[0.5, 0.1], [0.5, 0.2]])
    hard = regime([[1.0, 2.0], [1.0, 2.0]], [[0.5, 0.9], [0.7, 0.9]])

    c1, c2, c3, c4 = claim_values({"easy": easy, "hard": hard}, identities())

    assert c1 == [pytest.approx(0.2), pytest.approx(-0.1)]
    assert c2 == [pytest.approx(0.5), pytest.approx(0.3)]
    assert c3 == [1e-12, 0.0]
    assert c4 == [1e-13, 1e-14]


def test_claim_seeds_match_the_number_of_values() -> None:
    config = smoke()

    seeds = claim_seeds(config)

    assert [len(group) for group in seeds] == [
        config.easy_trials,
        config.hard_trials,
        len(config.mmd_seeds),
        len(config.mmd_seeds),
    ]


def test_curve_record_holds_every_arm_and_identity() -> None:
    fitted = regime([[0.3, 0.2], [0.1, 0.4]], [[0.5, 0.1], [0.5, 0.2]])

    record = curve_record({"easy": fitted, "hard": fitted}, identities())

    arm = record["easy"]["arms"]["norm"]
    assert arm["mean"] == [pytest.approx(0.2), pytest.approx(0.3)]
    half = 1.96 * math.sqrt(0.02) / math.sqrt(2.0)
    assert arm["half_width"][0] == pytest.approx(half)
    assert set(record["hard"]["arms"]) == set(ARMS)
    assert record["easy"]["newton_decrement"]["code"] == 2e-12
    assert record["easy"]["rank"] == {"cutoff": 9.5, "check_cutoff": 11.0}
    assert record["lemma51"]["error_float32"] == [1e-3, 2e-2]
    assert record["lemma52"]["condition"] == [3.0, 3.0]


def test_table_flags_a_best_strength_on_the_grid_edge() -> None:
    fitted = regime([[0.3, 0.2], [0.1, 0.4]], [[0.5, 0.1], [0.5, 0.2]])

    lines = table({"easy": fitted}, identities()).splitlines()

    assert lines[2].startswith("| easy | norm | 9.5 | 0.1 | yes |")
    assert lines[3].endswith("| 1.00e-12 |")
    assert lines[5].startswith("| easy | product_check | 11.0 |")
    assert "| 1 | 1.00e+09 |" in lines[-1]


def test_fit_regime_is_independent_of_the_trial_batch() -> None:
    config = smoke()
    inputs = population(config.population_seed, config.population_size, F64)
    targets = target(inputs, config.bandwidth)

    whole = fit_regime(config, "easy", inputs, targets)
    split = fit_regime(
        dataclasses.replace(config, trial_batch=1), "easy", inputs, targets
    )

    for arm in ARMS:
        assert whole.rmse[arm].shape == (config.easy_trials, len(whole.lambdas[arm]))
        assert torch.allclose(whole.rmse[arm], split.rmse[arm], rtol=1e-10, atol=0.0)


def test_identity_errors_are_small_in_float64() -> None:
    config = smoke()

    errors = check_identities(config)

    assert len(errors.condition) == len(config.mmd_seeds)
    assert max(errors.lemma51) < 1e-8
    assert max(errors.lemma52) < 1e-8
    assert all(value > 1.0 for value in errors.condition)

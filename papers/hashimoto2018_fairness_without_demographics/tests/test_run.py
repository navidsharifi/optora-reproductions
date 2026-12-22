"""Tests of the experiments, the claim values, the curve record and the table."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from optora_reproductions.config import load_config

from ..config import Config
from ..run import (
    ARMS,
    MEDIAN_ESTIMATORS,
    Median,
    Outcome,
    Trajectory,
    claim_seeds,
    claim_values,
    curve_record,
    imbalance,
    median,
    round_zero_duals,
    running_mean,
    simulate,
    table,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
F64 = torch.float64


def smoke(**changes: object) -> Config:
    config = load_config(CONFIGS / "smoke.toml", Config)
    return dataclasses.replace(config, **changes)  # type: ignore[arg-type]


def trajectory(minority: list[float], other: float, group: int) -> Trajectory:
    """Two replicates with the minority as `group`, accuracy `minority` per round."""
    rounds = len(minority)
    accuracy = torch.full((2, rounds, 2), other, dtype=F64)
    accuracy[:, :, group] = torch.tensor(minority, dtype=F64)
    proportions = torch.full((2, rounds, 2), 0.7, dtype=F64)
    proportions[:, :, group] = 0.3
    return Trajectory(accuracy, proportions, torch.full((2, rounds), 0.9, dtype=F64))


def outcome(config: Config) -> Outcome:
    rounds = config.rounds
    trajectories = {
        "erm": trajectory([0.5] * rounds, 0.9, 0),
        "fixed": trajectory([0.6] * rounds, 0.9, 1),
        "dro": trajectory([0.8] * rounds, 0.8, 1),
    }
    seeds, fractions = len(config.imbalance_seeds), len(config.minority_fractions)
    accuracy = {arm: torch.full((seeds, fractions, 2), 0.9, dtype=F64) for arm in ARMS}
    accuracy["dro"][:, 0, 1] = torch.tensor([0.7, 0.75], dtype=F64)
    grid = torch.linspace(-2.0, 2.0, config.median_grid_points, dtype=F64)
    samples = len(config.median_seeds)
    result = Median(
        grid,
        {
            name: (grid - 0.1 * i).abs().expand(samples, -1)
            for i, name in enumerate(MEDIAN_ESTIMATORS)
        },
        {name: torch.tensor([0.05, -0.05], dtype=F64) for name in MEDIAN_ESTIMATORS},
        {
            name: torch.tensor([[0.9, 1.1], [1.0, 1.0]], dtype=F64)
            for name in MEDIAN_ESTIMATORS
        },
    )
    duals = {
        "eq5": torch.tensor([0.9, 1.0], dtype=F64),
        "tight": torch.tensor([0.6, 0.7]),
    }
    return Outcome(trajectories, duals, accuracy, result)


def test_running_mean_averages_the_next_window() -> None:
    series = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=F64)

    assert running_mean(series, 2).tolist() == [[1.5, 2.5, 3.5]]


@pytest.mark.parametrize("group", [0, 1])
def test_minority_follows_the_lower_mean_proportion(group: int) -> None:
    path = trajectory([0.1, 0.2, 0.3], 0.9, group)

    assert path.minority(path.accuracy).tolist() == [[0.1, 0.2, 0.3]] * 2


def test_claim_values_read_each_experiment() -> None:
    config = smoke()

    values = claim_values(config, outcome(config))

    assert values[0] == pytest.approx([0.3, 0.3])
    assert values[1] == pytest.approx([0.7, 0.75])
    assert values[2] == pytest.approx([0.9, 1.0])
    assert values[3] == pytest.approx([0.05, -0.05])
    assert claim_seeds(config) == [
        config.replicates,
        config.imbalance_seeds,
        config.replicates,
        config.median_seeds,
    ]


def test_claim_values_need_the_one_percent_minority() -> None:
    config = smoke(minority_fractions=(0.05, 0.2))

    with pytest.raises(ValueError, match="0.01"):
        claim_values(config, outcome(config))


def test_curve_record_and_table_hold_every_series() -> None:
    config = smoke()
    result = outcome(config)

    record = curve_record(config, result)
    summary = table(config, result)

    width = config.rounds - config.window + 1
    assert set(record["dynamics"]) == {"window", "report_round", *ARMS}
    assert len(record["dynamics"]["dro"]["minority_accuracy"]["q50"]) == width
    assert record["dynamics"]["dro"]["minority_accuracy"]["q50"][0] == pytest.approx(
        0.8
    )
    assert len(record["dynamics"]["erm"]["eta"]["q90"]) == config.rounds
    assert record["round_zero_eta"]["eq5"] == pytest.approx([0.9, 1.0])
    assert record["imbalance"]["fractions"] == list(config.minority_fractions)
    assert record["imbalance"]["dro"]["minority"][0] == pytest.approx(0.725)
    assert len(record["median"]["grid"]) == len(record["median"]["risks"]["eq5"])
    assert record["median"]["group_risks"]["erm"] == pytest.approx([0.95, 1.05])
    for arm in ARMS:
        assert f"| {arm} | " in summary
    assert "| eq5 | 32 |" in summary and "| tight | 9 |" in summary


def test_curve_record_thins_a_long_median_grid() -> None:
    config = smoke(median_grid_points=4001)

    record = curve_record(config, outcome(config))

    assert len(record["median"]["grid"]) == 401
    assert record["median"]["grid"][0] == -2.0 and record["median"]["grid"][-1] == 2.0


def test_simulate_records_every_round_and_keeps_proportions_normalized() -> None:
    config = smoke(rounds=3, report_round=0, steps=5)

    path = simulate(config, "erm")

    assert path.accuracy.shape == path.proportions.shape == (2, 3, 2)
    assert path.eta.shape == (2, 3)
    torch.testing.assert_close(
        path.proportions.sum(dim=-1), torch.ones(2, 3, dtype=F64)
    )
    torch.testing.assert_close(
        path.proportions[:, 0], torch.full((2, 2), 0.5, dtype=F64)
    )
    assert torch.all((path.accuracy >= 0.0) & (path.accuracy <= 1.0))


def test_round_zero_duals_refit_the_first_round_of_the_dro_arm() -> None:
    config = smoke(rounds=3, report_round=0, steps=5)

    duals = round_zero_duals(config)
    path = simulate(config, "dro")

    torch.testing.assert_close(duals["eq5"], path.eta[:, 0], rtol=1e-12, atol=1e-12)
    assert set(duals) == {"eq5", "code", "tight"}


def test_round_zero_duals_skip_a_nonpositive_radius() -> None:
    duals = round_zero_duals(smoke(alpha_min=0.4, steps=2))

    assert set(duals) == {"eq5", "tight"}


def test_imbalance_scores_every_seed_fraction_and_group() -> None:
    config = smoke(imbalance_steps=5)

    accuracy = imbalance(config)

    assert set(accuracy) == set(ARMS)
    for values in accuracy.values():
        assert values.shape == (2, 2, 2)
        assert torch.all((values >= 0.0) & (values <= 1.0))


def test_median_erm_estimate_sits_at_the_majority() -> None:
    config = smoke()

    result = median(config)

    assert set(result.estimates) == set(MEDIAN_ESTIMATORS)
    assert result.risks["eq5"].shape == (2, config.median_grid_points)
    torch.testing.assert_close(
        result.estimates["erm"], torch.full((2,), -1.0, dtype=F64), rtol=0.0, atol=0.1
    )
    assert torch.all(result.estimates["eq5"] > result.estimates["erm"])
    assert torch.all(result.group_risks["eq5"][:, 1] < result.group_risks["erm"][:, 1])

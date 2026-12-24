"""Tests of the claim values, the table, the curve record, the cache and the pilot."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from .. import run as run_module
from ..claims import CLAIMS
from ..config import Config
from ..data import NUM_CLASSES, Dataset
from ..model import ADVSHIFT, AGNOSTIC, ERM, OPTORA, Run, Setting, Training
from ..pilot import main as pilot_main
from ..pilot import scores
from ..pilot import table as pilot_table
from ..run import (
    claim_seeds,
    claim_values,
    curve_record,
    load_data,
    measure,
    settings,
    table,
    taus,
)

CONFIG = Config(
    data="synthetic",
    seeds=(0, 1),
    radii=(0.01, 0.1, 0.3),
    agnostic_step_sizes=(0.01, 0.1),
    adversary_step_sizes=(0.1,),
    stabilisers=(0.001,),
    epochs=4,
    tau_points=6,
)
UNIFORM = torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES, dtype=torch.float64)
ERROR = {
    ERM: (0.30, 0.50),
    f"{AGNOSTIC}_0.01": (0.40, 0.47),
    f"{AGNOSTIC}_0.1": (0.35, 0.44),
    f"{ADVSHIFT}_0.01_0.1_0.001": (0.25, 0.46),
    f"{ADVSHIFT}_0.1_0.1_0.001": (0.20, 0.42),
    f"{ADVSHIFT}_0.3_0.1_0.001": (0.22, 0.43),
    f"{OPTORA}_0.01": (0.28, 0.48),
    f"{OPTORA}_0.1": (0.26, 0.45),
    f"{OPTORA}_0.3": (0.27, 0.45),
}
"""Error of every class on the training and test sets, by method and parameter.

A constant class error is its own worst case at every KL threshold, so each
claim value is a difference of two entries."""


def _run(setting: Setting, seed_offset: float = 0.0) -> Run:
    train_error, test_error = ERROR[setting.label]
    shape = (1, NUM_CLASSES)
    return Run(
        setting=setting,
        epochs=(CONFIG.epochs,),
        train_error=torch.full(shape, train_error + seed_offset, dtype=torch.float64),
        evaluation_error=torch.full(
            shape, test_error + seed_offset, dtype=torch.float64
        ),
        train_distribution=UNIFORM,
        evaluation_distribution=UNIFORM,
        weights=UNIFORM,
        seconds_per_epoch=2.0,
    )


def _runs(config: Config = CONFIG) -> dict[Setting, Run]:
    return {setting: _run(setting, 0.01 * setting.seed) for setting in settings(config)}


def test_settings_go_seed_by_seed_through_every_method() -> None:
    every = settings(CONFIG)

    assert len(every) == 2 * (1 + 2 + 3 + 3)
    assert [setting.seed for setting in every[:9]] == [0] * 9
    assert {setting.label for setting in every} == set(ERROR)


def test_settings_skip_the_methods_not_asked_for() -> None:
    config = dataclasses.replace(CONFIG, methods=(ADVSHIFT,), seeds=(0,))

    assert {setting.method for setting in settings(config)} == {ADVSHIFT}


def test_claim_values_are_the_differences_the_claims_name() -> None:
    values = claim_values(CONFIG, _runs())

    expected = [
        100 * (0.42 - 0.50),
        100 * (0.42 - 0.50),
        100 * (0.20 - 0.30),
        100 * (0.44 - 0.43),
        100 * (0.42 - 0.46),
    ]
    for claim_values_, value in zip(values[:5], expected, strict=True):
        assert claim_values_ == pytest.approx([value, value], abs=1e-9)
    assert values[5] == pytest.approx([1.5], abs=1e-9)
    assert len(values) == len(CLAIMS)


def test_claim_seeds_give_c6_a_single_value() -> None:
    seeds = claim_seeds(CONFIG)

    assert seeds == [(0, 1)] * 5 + [(0,)]


def test_claim_values_need_every_run_the_claims_read() -> None:
    runs = _runs()
    del runs[Setting(AGNOSTIC, 1, step_size=0.1)]

    with pytest.raises(ValueError):
        claim_values(CONFIG, runs)


def test_table_has_one_row_per_method_and_parameter() -> None:
    lines = table(CONFIG, _runs()).splitlines()

    assert len(lines) == 2 + len(ERROR)
    assert lines[2].startswith("| erm | 30.50 | 30.50 | 50.50 |")


def test_curve_record_holds_every_seed_and_threshold() -> None:
    record = curve_record(CONFIG, _runs())

    assert record["taus"] == pytest.approx(taus(CONFIG).tolist())
    assert set(record["methods"]) == set(ERROR)
    entry = record["methods"][f"{ADVSHIFT}_0.1_0.1_0.001"]
    assert entry["radius"] == 0.1 and entry["stabiliser"] == 0.001
    assert len(entry["evaluation"]) == 2
    assert entry["evaluation"][1] == pytest.approx([43.0] * CONFIG.tau_points)
    assert record["appendix_d"]["log_ratio"] == pytest.approx(1.5, abs=1e-9)
    json.dumps(record, allow_nan=False)


def test_load_data_holds_out_training_images_for_the_pilot() -> None:
    config = dataclasses.replace(CONFIG, held_out=1, synthetic_train=3)

    data = load_data(config)

    assert len(data.train) == 2 * NUM_CLASSES
    assert len(data.evaluation) == NUM_CLASSES


def test_measure_saves_and_resumes_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = dataclasses.replace(CONFIG, seeds=(0,), methods=(ERM, OPTORA))
    calls: list[Setting] = []

    def fake_train(
        setting: Setting,
        data: Dataset,
        generator: torch.Generator,
        training: Training,
        device: torch.device,
    ) -> Run:
        calls.append(setting)
        return _run(setting)

    monkeypatch.setattr(run_module, "train", fake_train)
    first = measure(config, tmp_path, resume=True)
    second = measure(config, tmp_path, resume=True)

    assert len(calls) == len(first) == 4
    assert set(second) == set(first)
    assert torch.equal(
        second[Setting(ERM, 0)].evaluation_error,
        first[Setting(ERM, 0)].evaluation_error,
    )
    measure(dataclasses.replace(config, epochs=8), tmp_path, resume=True)
    assert len(calls) == 8


def test_pilot_scores_need_a_held_out_split() -> None:
    with pytest.raises(ValueError):
        scores(CONFIG, _runs())


def test_pilot_picks_the_lowest_held_out_error() -> None:
    config = dataclasses.replace(
        CONFIG,
        seeds=(0,),
        methods=(ADVSHIFT,),
        radii=(0.1,),
        adversary_step_sizes=(0.01, 0.1),
        stabilisers=(0.0,),
        held_out=1,
    )
    runs = {}
    for setting, test_error in zip(settings(config), (0.3, 0.25), strict=True):
        runs[setting] = dataclasses.replace(
            _run(Setting(ADVSHIFT, 0, 0.1, 0.1, 0.001)),
            setting=setting,
            evaluation_error=torch.full(
                (1, NUM_CLASSES), test_error, dtype=torch.float64
            ),
        )

    score = scores(config, runs)
    lines = pilot_table(config, runs).splitlines()

    assert score == pytest.approx(
        {
            Setting(ADVSHIFT, 0, 0.1, 0.01, 0.0): 30.0,
            Setting(ADVSHIFT, 0, 0.1, 0.1, 0.0): 25.0,
        }
    )
    assert lines[2].endswith("|  |") and lines[3].endswith("| yes |")


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _fake_train(calls: list[Setting], epochs: int) -> Callable[..., Run]:
    def fake_train(
        setting: Setting,
        data: Dataset,
        generator: torch.Generator,
        training: Training,
        device: torch.device,
    ) -> Run:
        calls.append(setting)
        return dataclasses.replace(_run(setting), epochs=(epochs,))

    return fake_train


def test_measure_stops_after_max_runs_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = dataclasses.replace(CONFIG, seeds=(0,), methods=(ERM, OPTORA))
    calls: list[Setting] = []
    monkeypatch.setattr(run_module, "train", _fake_train(calls, config.epochs))

    first = measure(config, tmp_path, resume=True, max_runs=3)
    second = measure(config, tmp_path, resume=True, max_runs=3)

    assert len(first) == 3 and len(second) == 4
    assert calls == settings(config)


def test_chunked_main_writes_the_records_only_once_every_run_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[Setting] = []
    monkeypatch.setattr(run_module, "train", _fake_train(calls, 1))
    arguments = [
        "--config",
        str(CONFIGS / "smoke.toml"),
        "--output-dir",
        str(tmp_path / "results"),
        "--table-dir",
        str(tmp_path / "runs"),
        "--resume",
        "--max-runs",
        "5",
    ]

    run_module.main(arguments)
    assert "5 of 8 runs saved" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()

    run_module.main(arguments)
    assert len(calls) == 8
    assert len(list((tmp_path / "results").glob("*.json"))) == len(CLAIMS)


def test_chunked_pilot_writes_its_table_only_once_every_run_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Setting] = []
    monkeypatch.setattr(run_module, "train", _fake_train(calls, 1))
    smoke = (CONFIGS / "smoke.toml").read_text(encoding="utf-8")
    pilot = tmp_path / "pilot.toml"
    pilot.write_text(
        smoke.replace(
            'methods = ["erm", "agnostic", "advshift", "optora"]',
            'methods = ["advshift"]',
        ).replace("held_out = 0", "held_out = 1"),
        encoding="utf-8",
    )
    arguments = ["--config", str(pilot), "--table-dir", str(tmp_path), "--resume"]

    pilot_main([*arguments, "--max-runs", "2"])
    assert not (tmp_path / "pilot_table.md").exists()

    pilot_main(arguments)
    assert len(calls) == 3 and (tmp_path / "pilot_table.md").exists()

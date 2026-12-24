"""Smoke test of the reproduction, run in CI on CPU."""

from __future__ import annotations

from pathlib import Path

import pytest

from optora_reproductions.config import load_config
from optora_reproductions.figures import THEMES, render, stored_digest
from optora_reproductions.results import read_curves, read_results

from .. import PAPER_ID
from ..claims import CLAIMS
from ..config import Config
from ..figures import FIGURES
from ..pilot import main as pilot_main
from ..run import claim_seeds, main, settings

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder holding the `results` and `runs` of one smoke run of `main`."""
    directory = tmp_path_factory.mktemp("smoke")
    main(
        [
            "--config",
            str(CONFIGS / "smoke.toml"),
            "--output-dir",
            str(directory / "results"),
            "--table-dir",
            str(directory / "runs"),
        ]
    )
    return directory


def test_every_config_loads() -> None:
    for path in sorted(CONFIGS.glob("*.toml")):
        load_config(path, Config)


def test_main_writes_one_record_per_claim(outputs: Path) -> None:
    config = load_config(CONFIGS / "smoke.toml", Config)

    records = read_results(outputs / "results")

    assert [record.claim for record in records] == list(CLAIMS)
    assert [record.seeds for record in records] == claim_seeds(config)
    assert (outputs / "runs" / "smoke_table.md").exists()
    saved = list((outputs / "runs" / "smoke").glob("*.json"))
    assert len(saved) == len(settings(config))


def test_every_figure_draws_from_the_smoke_run(outputs: Path) -> None:
    curves = read_curves(PAPER_ID, outputs / "results")
    assert curves is not None
    results = read_results(outputs / "results")

    names = [spec.name for spec in FIGURES]
    assert len(set(names)) == len(names)
    for spec in FIGURES:
        for theme in THEMES:
            assert stored_digest(render(spec, theme, curves, results)) is not None


def test_pilot_reuses_the_smoke_runs_and_writes_its_table(outputs: Path) -> None:
    smoke = (CONFIGS / "smoke.toml").read_text(encoding="utf-8")
    pilot = outputs / "pilot.toml"
    pilot.write_text(
        smoke.replace(
            'methods = ["erm", "agnostic", "advshift", "optora"]',
            'methods = ["advshift"]',
        )
        .replace("held_out = 0", "held_out = 1")
        .replace("synthetic_train = 2", "synthetic_train = 3"),
        encoding="utf-8",
    )

    pilot_main(["--config", str(pilot), "--table-dir", str(outputs / "runs")])

    lines = (
        (outputs / "runs" / "pilot_table.md").read_text(encoding="utf-8").splitlines()
    )
    assert len(lines) == 2 + 3
    assert sum(line.endswith("| yes |") for line in lines) == 1

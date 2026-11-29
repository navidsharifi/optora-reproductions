"""Smoke test of the reproduction, run in CI on CPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from optora_reproductions.config import load_config
from optora_reproductions.figures import THEMES, render, stored_digest
from optora_reproductions.results import read_curves, read_results

from .. import PAPER_ID
from ..claims import CLAIMS
from ..config import Config
from ..figures import FIGURES
from ..run import main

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
    assert all(len(record.values) == 1 for record in records)
    assert (outputs / "runs" / "smoke_table.md").exists()
    saved = sorted(
        path.relative_to(outputs / "runs" / "smoke").as_posix()
        for path in (outputs / "runs" / "smoke").rglob("*.pt")
    )
    expected = [f"linf/{name}.pt" for name in config.linf_networks]
    expected += [f"l2/{name}.pt" for name in config.l2_networks]
    expected.append(f"linf/{config.repeat_network}_repeat.pt")
    assert saved == sorted(expected)


def test_resume_reuses_the_saved_networks(outputs: Path) -> None:
    before = (outputs / "results" / "curves" / f"{PAPER_ID}.json").read_text()
    main(
        [
            "--config",
            str(CONFIGS / "smoke.toml"),
            "--output-dir",
            str(outputs / "results"),
            "--table-dir",
            str(outputs / "runs"),
            "--resume",
        ]
    )
    after = json.loads(
        (outputs / "results" / "curves" / f"{PAPER_ID}.json").read_text()
    )

    assert after["networks"] == json.loads(before)["networks"]


def test_every_figure_draws_from_the_smoke_run(outputs: Path) -> None:
    curves = read_curves(PAPER_ID, outputs / "results")
    assert curves is not None
    results = {
        record.claim.claim_id: record for record in read_results(outputs / "results")
    }

    names = [spec.name for spec in FIGURES]
    assert len(set(names)) == len(names)
    for spec in FIGURES:
        for theme in THEMES:
            assert (
                stored_digest(render(spec, theme, curves, list(results.values())))
                is not None
            )

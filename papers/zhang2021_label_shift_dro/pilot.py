r"""Choose the step size and stabiliser of AdvShift on a held-out split.

The paper tunes the adversary step size $\eta_\pi$ but reports neither it
nor the stabiliser $\epsilon$ (Appendix B, Section 3.5). The pilot trains
AdvShift at the radius of the claims for every pair in the configuration,
on the training set without `held_out` images of each class, and scores it
on those held-out images. The test set is never read. The pair with the
lowest held-out error under label shift, averaged over the grid of KL
thresholds, is then written into `configs/full.toml` by hand before the
full run.

Usage::

    python -m papers.zhang2021_label_shift_dro.pilot \
        --config papers/zhang2021_label_shift_dro/configs/pilot.toml
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from optora_reproductions.config import load_config

from .config import Config
from .model import ADVSHIFT, Run, Setting
from .run import RUNS_DIR, add_max_runs, complete, final_shifted, measure, taus


def scores(config: Config, runs: dict[Setting, Run]) -> dict[Setting, float]:
    """Return the mean held-out error under label shift of every AdvShift run.

    Args:
        config: Settings of the pilot, with `held_out` positive.
        runs: Every run by its setting.

    Returns:
        For each AdvShift setting, its held-out error in percent averaged
        over the KL thresholds of the configuration and over the seeds.

    Raises:
        ValueError: If the configuration does not hold out a split.
    """
    if not config.held_out:
        raise ValueError("the pilot must score on a held-out split, not the test set")
    thresholds = taus(config)
    per_setting: dict[Setting, list[float]] = {}
    for setting, run_ in runs.items():
        if setting.method != ADVSHIFT:
            continue
        key = Setting(
            ADVSHIFT,
            config.seeds[0],
            setting.radius,
            setting.step_size,
            setting.stabiliser,
        )
        curve = final_shifted(run_, thresholds, "evaluation")
        per_setting.setdefault(key, []).append(float(curve.mean()))
    return {key: sum(values) / len(values) for key, values in per_setting.items()}


def table(config: Config, runs: dict[Setting, Run]) -> str:
    """Return a Markdown table of the pilot, the chosen pair marked."""
    score = scores(config, runs)
    best = min(score, key=score.__getitem__)
    points = torch.tensor([0.0, 2.0, config.tau_max], dtype=torch.float64)
    lines = [
        "| radius | step size | stabiliser | mean over tau | tau 0 | tau 2 "
        f"| tau {config.tau_max:g} | chosen |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, value in score.items():
        group = [
            run_
            for setting, run_ in runs.items()
            if setting.method == ADVSHIFT
            and (setting.radius, setting.step_size, setting.stabiliser)
            == (key.radius, key.step_size, key.stabiliser)
        ]
        at = torch.stack([final_shifted(r, points, "evaluation") for r in group])
        cells = [
            f"{key.radius:g}",
            f"{key.step_size:g}",
            f"{key.stabiliser:g}",
            f"{value:.2f}",
            *(f"{float(v):.2f}" for v in at.mean(dim=0)),
            "yes" if key == best else "",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, run the pilot and write its table.

    Args:
        argv: Command-line arguments without the program name.
    """
    parser = argparse.ArgumentParser(description="Choose the AdvShift step size.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, default=RUNS_DIR)
    parser.add_argument(
        "--resume", action="store_true", help="reuse the runs saved by an earlier call"
    )
    add_max_runs(parser)
    args = parser.parse_args(argv)
    config = load_config(args.config, Config)

    cache_dir = args.table_dir / args.config.stem
    runs = measure(config, cache_dir, args.resume, args.max_runs)
    if not complete(config, runs, cache_dir):
        return
    summary = table(config, runs)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    (args.table_dir / f"{args.config.stem}_table.md").write_text(
        summary + "\n", encoding="utf-8"
    )
    print(summary)


if __name__ == "__main__":
    main()

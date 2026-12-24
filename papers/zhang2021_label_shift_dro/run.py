"""Run the CIFAR-100 experiment and write one result record per claim.

Usage::

    python -m papers.zhang2021_label_shift_dro.run \
        --config papers/zhang2021_label_shift_dro/configs/smoke.toml

Every finished training run is saved as JSON under
`runs/zhang2021_label_shift_dro/<config stem>/`. With `--resume`, a later
call reuses the saved runs whose settings match, so an interrupted full run
continues at the first missing run. The runs go seed by seed, so every
finished seed holds every method.

With `--max-runs N` a call trains at most `N` runs that are not saved
yet and then stops, which splits the full run into sessions of a chosen
length. The table, the curve record and the claim records are written
only by the call that finds every run saved.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import optora
import torch

from optora_reproductions.config import load_config
from optora_reproductions.results import (
    ClaimResult,
    make_result,
    write_curves,
    write_result,
)
from optora_reproductions.seeding import seed_everything

from . import PAPER_ID
from .claims import (
    APPENDIX_D_LOSSES,
    APPENDIX_D_RADIUS,
    APPENDIX_D_SOLUTION,
    C1_TAU,
    CLAIMS,
    WORST_CLASS_TAU,
)
from .config import Config
from .data import Dataset, hold_out, load_cifar100, random_images
from .model import (
    ADVSHIFT,
    AGNOSTIC,
    ERM,
    OPTORA,
    Run,
    Setting,
    Training,
    log_ratio,
    shifted_error,
    train,
    worst_case_distribution,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs" / PAPER_ID
MEMORY_FRACTION = 0.9
HOLD_OUT_SEED = 1_000_003
"""Seed of the choice of the held-out images, outside every seed list."""
SYNTHETIC_TEST_SEED = 1_000_033
"""Seed of the random test images of the smoke run."""
CLAIM_RADIUS = 0.1
LARGE_RADIUS = 0.3
SMALL_RADIUS = 0.01
AGNOSTIC_STEP_SIZE = 0.1
REPORT_TAUS = (1.0, C1_TAU, WORST_CLASS_TAU)
"""KL thresholds shown in the table of the run."""
APPENDIX_D_POINTS = 81
"""Radii of the Appendix D curve, evenly spaced on twice the radius of c6."""


def settings(config: Config) -> list[Setting]:
    """Return every training run of the configuration, seed by seed."""
    every: list[Setting] = []
    for seed in config.seeds:
        if ERM in config.methods:
            every.append(Setting(ERM, seed))
        if AGNOSTIC in config.methods:
            every.extend(
                Setting(AGNOSTIC, seed, step_size=step)
                for step in config.agnostic_step_sizes
            )
        if ADVSHIFT in config.methods:
            every.extend(
                Setting(ADVSHIFT, seed, radius, step, stabiliser)
                for radius in config.radii
                for step in config.adversary_step_sizes
                for stabiliser in config.stabilisers
            )
        if OPTORA in config.methods:
            every.extend(Setting(OPTORA, seed, radius=r) for r in config.radii)
    return every


def training(config: Config) -> Training:
    """Return the optimization settings of the configuration."""
    return Training(
        epochs=config.epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        widths=config.widths,
        loss_clip=config.loss_clip,
        ema_decay=config.ema_decay,
        eval_interval=config.eval_interval,
        precision=config.precision,
    )


def load_data(config: Config) -> Dataset:
    """Load the training and evaluation splits that the configuration names.

    With `held_out` positive, that many training images of every class form
    the evaluation split and the test set is not read.
    """
    if config.data == "cifar100":
        train_split, test_split = load_cifar100()
    else:
        train_split = random_images(config.synthetic_train, seed_everything(0))
        test_split = random_images(
            config.synthetic_test, torch.Generator().manual_seed(SYNTHETIC_TEST_SEED)
        )
    if config.held_out:
        generator = torch.Generator().manual_seed(HOLD_OUT_SEED)
        return hold_out(train_split, config.held_out, generator)
    return Dataset(train=train_split, evaluation=test_split)


def measure(
    config: Config,
    cache_dir: Path | None = None,
    resume: bool = False,
    max_runs: int | None = None,
) -> dict[Setting, Run]:
    """Train every run, or at most `max_runs` new ones, and save it in `cache_dir`.

    Args:
        config: Settings of the run.
        cache_dir: Folder of the saved runs, or `None` to keep nothing.
        resume: Whether to reuse the runs already saved in `cache_dir` whose
            settings match instead of training them again.
        max_runs: Largest number of runs to train in this call, or `None`
            for no limit. Saved runs found later in the order are still
            read.

    Returns:
        Every run by its setting, or only the runs saved so far when
        `max_runs` stopped the training.
    """
    device = torch.device(config.device)
    if device.type == "cuda":
        # Fail with an out-of-memory error instead of spilling into host
        # memory, which the Windows driver otherwise does silently.
        index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, index)
    data = load_data(config)
    options = training(config)
    runs: dict[Setting, Run] = {}
    trained = 0
    for setting in settings(config):
        path = None if cache_dir is None else cache_dir / setting.filename
        if resume and path is not None and path.exists():
            saved = Run.from_dict(json.loads(path.read_text(encoding="utf-8")))
            if saved.setting == setting and saved.epochs[-1] == config.epochs:
                runs[setting] = saved
                continue
        if max_runs is not None and trained >= max_runs:
            continue
        run_ = train(setting, data, seed_everything(setting.seed), options, device)
        trained += 1
        runs[setting] = run_
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(run_.to_dict()) + "\n", encoding="utf-8")
        print(
            f"finished {setting.filename} in {run_.seconds_per_epoch:.1f} s per epoch",
            flush=True,
        )
    return runs


def taus(config: Config) -> torch.Tensor:
    """Return the KL thresholds of the evaluation, float64."""
    return torch.linspace(0.0, config.tau_max, config.tau_points, dtype=torch.float64)


def final_shifted(run_: Run, thresholds: torch.Tensor, split: str) -> torch.Tensor:
    """Return the error after the last epoch under label shift, in percent.

    Args:
        run_: The run.
        thresholds: KL thresholds, shape `(T,)`.
        split: `"train"` or `"evaluation"`.

    Returns:
        Tensor of shape `(T,)`.
    """
    if split == "train":
        error, distribution = run_.train_error[-1], run_.train_distribution
    else:
        error, distribution = run_.evaluation_error[-1], run_.evaluation_distribution
    return 100.0 * shifted_error(error, distribution, thresholds)


def _find(config: Config, runs: dict[Setting, Run], setting: Setting) -> Run:
    if setting not in runs:
        raise ValueError(f"the claims need the run {setting.label}; check {config}")
    return runs[setting]


def _advshift(config: Config, seed: int, radius: float) -> Setting:
    return Setting(
        ADVSHIFT, seed, radius, config.adversary_step_sizes[0], config.stabilisers[0]
    )


def appendix_d() -> dict[str, Any]:
    """Solve the three-class example of Appendix D with Optora, in float64.

    Returns:
        The maximizer at the radius of c6 and its log-ratio, the worst-case
        expected loss on a grid of radii, and the KL divergence and
        expected loss of the solution that Appendix D reports.
    """
    losses = torch.tensor(APPENDIX_D_LOSSES, dtype=torch.float64)
    nominal = torch.full((3,), 1.0 / 3.0, dtype=torch.float64)
    maximizer = worst_case_distribution(losses, nominal, APPENDIX_D_RADIUS)
    radii = torch.linspace(
        0.0, 2.0 * APPENDIX_D_RADIUS, APPENDIX_D_POINTS, dtype=torch.float64
    )
    curve = optora.KLAmbiguitySet(nominal, radius=radii).worst_case_expectation(
        losses.expand(APPENDIX_D_POINTS, 3)
    )
    reported = torch.tensor(APPENDIX_D_SOLUTION, dtype=torch.float64)
    return {
        "radius": APPENDIX_D_RADIUS,
        "maximizer": maximizer.tolist(),
        "maximizer_value": float(maximizer @ losses),
        "log_ratio": log_ratio(maximizer),
        "radii": radii.tolist(),
        "worst_case": curve.tolist(),
        "reported": reported.tolist(),
        "reported_divergence": float(optora.KLDivergence()(reported, nominal)),
        "reported_value": float(reported @ losses),
        "reported_log_ratio": log_ratio(reported),
    }


def claim_values(config: Config, runs: dict[Setting, Run]) -> list[list[float]]:
    """Compute the per-seed values of every claim, in the order of `CLAIMS`.

    Each of c1 to c5 is a difference of two models trained with the same
    seed. c6 does not depend on training and has one value.
    """
    points = torch.tensor([C1_TAU, WORST_CLASS_TAU], dtype=torch.float64)

    def shifted(setting: Setting, split: str) -> torch.Tensor:
        return final_shifted(_find(config, runs, setting), points, split)

    c1, c2, c3, c4, c5 = [], [], [], [], []
    for seed in config.seeds:
        erm_test = shifted(Setting(ERM, seed), "evaluation")
        robust_test = shifted(_advshift(config, seed, CLAIM_RADIUS), "evaluation")
        large = shifted(_advshift(config, seed, LARGE_RADIUS), "evaluation")
        small = shifted(_advshift(config, seed, SMALL_RADIUS), "evaluation")
        agnostic = shifted(
            Setting(AGNOSTIC, seed, step_size=AGNOSTIC_STEP_SIZE), "evaluation"
        )
        train_gap = shifted(_advshift(config, seed, CLAIM_RADIUS), "train") - shifted(
            Setting(ERM, seed), "train"
        )
        c1.append(float(robust_test[0] - erm_test[0]))
        c2.append(float(robust_test[1] - erm_test[1]))
        c3.append(float(train_gap[1]))
        c4.append(float(agnostic[1] - large[1]))
        c5.append(float(robust_test[1] - small[1]))
    return [c1, c2, c3, c4, c5, [appendix_d()["log_ratio"]]]


def claim_seeds(config: Config) -> list[tuple[int, ...]]:
    """Return the seeds behind each claim, in the order of `CLAIMS`."""
    return [config.seeds] * 5 + [config.seeds[:1]]


def _labels(config: Config) -> list[Setting]:
    """Return the settings of the first seed, one per method and parameter."""
    first = config.seeds[0]
    return [setting for setting in settings(config) if setting.seed == first]


def _same_except_seed(setting: Setting, seed: int) -> Setting:
    return Setting(
        setting.method, seed, setting.radius, setting.step_size, setting.stabiliser
    )


def table(config: Config, runs: dict[Setting, Run]) -> str:
    """Return a Markdown table of the mean errors over seeds, in percent."""
    thresholds = torch.tensor(REPORT_TAUS, dtype=torch.float64)
    header = (
        "| method | train error | train, tau 5 | test error | "
        + " | ".join(f"test, tau {tau:g}" for tau in REPORT_TAUS)
        + " | s per epoch |"
    )
    lines = [header, "| " + " | ".join(["---"] * (5 + len(REPORT_TAUS))) + " |"]
    zero = torch.tensor([0.0, WORST_CLASS_TAU], dtype=torch.float64)
    for first in _labels(config):
        group = [runs[_same_except_seed(first, seed)] for seed in config.seeds]
        train_values = torch.stack([final_shifted(r, zero, "train") for r in group])
        test_zero = torch.stack([final_shifted(r, zero, "evaluation") for r in group])
        test_values = torch.stack(
            [final_shifted(r, thresholds, "evaluation") for r in group]
        )
        cells = [
            first.label,
            *(f"{float(value):.2f}" for value in train_values.mean(dim=0)),
            f"{float(test_zero.mean(dim=0)[0]):.2f}",
            *(f"{float(value):.2f}" for value in test_values.mean(dim=0)),
            f"{statistics.fmean(r.seconds_per_epoch for r in group):.3g}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def curve_record(config: Config, runs: dict[Setting, Run]) -> dict[str, Any]:
    """Return the series behind the figures of the report.

    Args:
        config: Settings of the run.
        runs: Every run by its setting.

    Returns:
        The KL thresholds; for each method and parameter, its settings and,
        one list per seed, the training and evaluation error under label
        shift at every threshold, in percent, and the class weights after
        training in decreasing order; and the Appendix D example.
    """
    thresholds = taus(config)
    methods: dict[str, Any] = {}
    for first in _labels(config):
        group = [runs[_same_except_seed(first, seed)] for seed in config.seeds]
        methods[first.label] = {
            "method": first.method,
            "radius": first.radius,
            "step_size": first.step_size,
            "stabiliser": first.stabiliser,
            "train": [final_shifted(r, thresholds, "train").tolist() for r in group],
            "evaluation": [
                final_shifted(r, thresholds, "evaluation").tolist() for r in group
            ],
            "weights": [
                torch.sort(r.weights, descending=True).values.tolist() for r in group
            ],
        }
    return {"taus": thresholds.tolist(), "methods": methods, "appendix_d": appendix_d()}


def results(config: Config, runs: dict[Setting, Run]) -> list[ClaimResult]:
    """Build one record per claim from the runs."""
    return [
        make_result(PAPER_ID, claim, seeds, values, config.device)
        for claim, seeds, values in zip(
            CLAIMS, claim_seeds(config), claim_values(config, runs), strict=True
        )
    ]


def run(config: Config, cache_dir: Path | None = None) -> list[ClaimResult]:
    """Measure and build one record per claim.

    Args:
        config: Settings of the run.
        cache_dir: Folder of the saved runs, or `None` to keep nothing.

    Returns:
        One record per entry of `CLAIMS`, in the same order.
    """
    return results(config, measure(config, cache_dir))


def add_max_runs(parser: argparse.ArgumentParser) -> None:
    """Add the `--max-runs` option that splits a run into sessions."""
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="train at most this many unsaved runs, then stop",
    )


def complete(config: Config, runs: dict[Setting, Run], cache_dir: Path) -> bool:
    """Return whether every run of `config` is saved, and say how far it is if not."""
    total = len(settings(config))
    if len(runs) == total:
        return True
    print(
        f"{len(runs)} of {total} runs saved in {cache_dir}; run the same "
        "command with --resume to continue",
        flush=True,
    )
    return False


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, run, and write the records, table and curves.

    Args:
        argv: Command-line arguments without the program name.
    """
    parser = argparse.ArgumentParser(description="Run the reproduction.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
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
    write_curves(PAPER_ID, curve_record(config, runs), args.output_dir)
    for result in results(config, runs):
        path = write_result(result, args.output_dir)
        status = "within" if result.within_tolerance else "outside"
        print(
            f"{result.claim.claim_id}: mean {result.mean:.6g}, std {result.std:.3g} "
            f"({status} tolerance) -> {path}"
        )


if __name__ == "__main__":
    main()

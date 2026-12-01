r"""Run the reproduction and write the claim records and the curve record.

For every network the run computes the bounds of Section 5 from W-FGSM,
checks the clean accuracy against the paper, then runs every W-PGD attack
of the network's tables. Each network is saved under `runs/` as soon as it
finishes, so `--resume` continues an interrupted run.

Usage::

    python -m papers.bai2023_wasserstein_robustness.run \
        --config papers/bai2023_wasserstein_robustness/configs/full.toml
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import torch
from torch import nn

from optora_reproductions.config import load_config
from optora_reproductions.results import make_result, write_curves, write_result
from optora_reproductions.seeding import seed_everything

from . import PAPER_ID
from .attacks import (
    DISTRIBUTIONAL_L2,
    DISTRIBUTIONAL_LINF,
    POINTWISE_L2,
    POINTWISE_LINF,
    STEP_RATIO,
    Attack,
    ThreatModel,
    w_fgsm,
    w_pgd,
)
from .claims import CLAIMS
from .config import Config
from .data import Split, load_cifar10_test, random_images
from .evaluate import (
    BoundInputs,
    Bounds,
    Statistic,
    bootstrap,
    bounds,
    ratio,
    unit_weights,
    weighted_mean,
)
from .model import load_robustbench, random_network
from .paper_values import (
    TABLE_3,
    TABLE_4,
    TABLE_5,
    TABLE_6,
    TABLE_7,
    TABLE_8,
    AccuracyTable,
    BoundTable,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
RUNS_DIR = Path(__file__).resolve().parents[2] / "runs" / PAPER_ID
SEED = 42
"""Seed of the authors' `main.py`, used here for the data of the smoke run
and for the bootstrap. The attacks themselves draw no random numbers."""
CLEAN_GATE = 0.05
"""Largest accepted difference from the paper's clean accuracy, in points."""


def _pointwise_and_distributional(
    pointwise: ThreatModel, distributional: ThreatModel, dts: Sequence[int]
) -> tuple[Attack, ...]:
    return (
        *(Attack(pointwise, loss, dt) for dt in (4, 8) for loss in ("ce", "dlr")),
        *(Attack(distributional, "redlr", dt) for dt in dts),
    )


ATTACKS: Mapping[str, tuple[Attack, ...]] = {
    "linf": (
        *_pointwise_and_distributional(
            POINTWISE_LINF, DISTRIBUTIONAL_LINF, (1, 2, 4, 8, 16)
        ),
        Attack(DISTRIBUTIONAL_LINF, "ce", 16),
        Attack(DISTRIBUTIONAL_LINF, "dlr", 16),
    ),
    "l2": _pointwise_and_distributional(
        POINTWISE_L2, DISTRIBUTIONAL_L2, (1, 2, 4, 8, 16)
    ),
}
"""W-PGD attacks of each family: the pointwise references at the two small
budgets (CE and DLR, combined per image) and the W-PGD-ReDLR references at
every budget of Tables 3, 4, 6 and 8, plus the CE and DLR variants of
Table 1 for the l_inf networks."""

BOUNDS: Mapping[str, tuple[Attack, ...]] = {
    "linf": (
        Attack(POINTWISE_LINF, "ce", 4),
        Attack(POINTWISE_LINF, "ce", 8),
        Attack(DISTRIBUTIONAL_LINF, "redlr", 1),
        Attack(DISTRIBUTIONAL_LINF, "redlr", 2),
    ),
    "l2": (
        Attack(POINTWISE_L2, "ce", 4),
        Attack(POINTWISE_L2, "ce", 8),
        Attack(DISTRIBUTIONAL_L2, "redlr", 1),
        Attack(DISTRIBUTIONAL_L2, "redlr", 2),
    ),
}
"""Bounds of each family, those of Tables 7 and 8 and of Tables 5 and 6."""

ACCURACY_TABLES: Mapping[str, AccuracyTable] = {"linf": TABLE_4, "l2": TABLE_3}
BOUND_TABLES: Mapping[str, tuple[BoundTable, ...]] = {
    "linf": (TABLE_7, TABLE_8),
    "l2": (TABLE_5, TABLE_6),
}
TIMED_BOUND = Attack(POINTWISE_LINF, "ce", 8)
"""Bound timed for claim c6, against the four pointwise PGD-50 attacks of the
same network, which all cost the same."""
REPEATED: tuple[Attack, ...] = (
    Attack(POINTWISE_LINF, "ce", 8),
    Attack(DISTRIBUTIONAL_LINF, "redlr", 8),
)
"""Attacks run a second time on the repeat network, one per threat model of
the claims, to measure the run-to-run spread of the GPU."""


@dataclass(frozen=True)
class AttackRecord:
    """Saved outcome of one W-PGD attack.

    Attributes:
        correct: Correctness of each image after each step, `(T, n)`.
        mean_loss: Mean loss after each step, `(T,)`.
        seconds: Wall-clock time of the attack.
    """

    correct: torch.Tensor
    mean_loss: torch.Tensor
    seconds: float

    @property
    def accuracy(self) -> float:
        """Smallest accuracy over the steps."""
        return float(self.correct.to(torch.float64).mean(1).min())

    @property
    def best_correct(self) -> torch.Tensor:
        """Correctness at the first step of smallest accuracy, `(n,)`."""
        return self.correct[self.correct.to(torch.float64).mean(1).argmin()]


@dataclass(frozen=True)
class NetworkRecord:
    """Everything measured on one network.

    Attributes:
        name: RobustBench name.
        family: `"linf"` or `"l2"`.
        settings: Settings the record was measured with.
        clean_correct: Correctness of each clean image, `(n,)`.
        attacks: W-PGD outcomes by attack key.
        bounds: Inputs of the bounds by attack key.
        bound_seconds: Wall-clock times of the bounds by attack key.
    """

    name: str
    family: str
    settings: dict[str, Any]
    clean_correct: torch.Tensor
    attacks: dict[str, AttackRecord]
    bounds: dict[str, BoundInputs]
    bound_seconds: dict[str, tuple[float, ...]]

    @property
    def clean_accuracy(self) -> float:
        """Clean accuracy."""
        return float(self.clean_correct.to(torch.float64).mean())

    def pointwise_correct(self, threat: ThreatModel, dt: int) -> torch.Tensor:
        """Images that survive both pointwise PGD-50 attacks (CE and DLR)."""
        return (
            self.attacks[Attack(threat, "ce", dt).key].best_correct
            & self.attacks[Attack(threat, "dlr", dt).key].best_correct
        )

    def reference_correct(self, attack: Attack) -> torch.Tensor:
        """Images that survive the reference attack behind the ratio $R$."""
        if attack.threat.order == math.inf:
            return self.pointwise_correct(attack.threat, attack.dt)
        return self.attacks[Attack(attack.threat, "redlr", attack.dt).key].best_correct

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain types and tensors, for `torch.save`."""
        return {
            "name": self.name,
            "family": self.family,
            "settings": self.settings,
            "clean_correct": self.clean_correct,
            "attacks": {
                key: dataclasses.asdict(record) for key, record in self.attacks.items()
            },
            "bounds": {
                key: dataclasses.asdict(inputs) for key, inputs in self.bounds.items()
            },
            "bound_seconds": {
                key: list(times) for key, times in self.bound_seconds.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NetworkRecord:
        """Rebuild a record written by `to_dict`."""
        return cls(
            name=data["name"],
            family=data["family"],
            settings=dict(data["settings"]),
            clean_correct=data["clean_correct"],
            attacks={
                key: AttackRecord(**value) for key, value in data["attacks"].items()
            },
            bounds={key: BoundInputs(**value) for key, value in data["bounds"].items()},
            bound_seconds={
                key: tuple(times) for key, times in data["bound_seconds"].items()
            },
        )


def settings_of(config: Config) -> dict[str, Any]:
    """Return the settings that a saved network must share to be reused."""
    return {
        "data": config.data,
        "num_examples": config.num_examples,
        "steps": config.steps,
        "batch_size": config.batch_size,
        "timing_repeats": config.timing_repeats,
    }


def load_data(config: Config, generator: torch.Generator) -> Split:
    """Load the images that the configuration names."""
    if config.data == "cifar10":
        return load_cifar10_test().head(config.num_examples)
    return random_images(config.num_examples, generator)


def load_network(
    config: Config, name: str, family: str, device: torch.device
) -> nn.Module:
    """Load the network that the configuration names."""
    if config.data == "cifar10":
        return load_robustbench(name, family, device)
    return random_network(f"{family}/{name}", device)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


T = TypeVar("T")


def _timed(function: Callable[[], T], device: torch.device) -> tuple[T, float]:
    """Run `function` and return its value and its wall-clock time.

    The device is synchronized before and after, so the time covers the
    queued kernels. This is the only place the run waits for the device.
    """
    _synchronize(device)
    start = time.perf_counter()
    value = function()
    _synchronize(device)
    return value, time.perf_counter() - start


def check_clean_accuracy(
    config: Config, name: str, family: str, accuracy: float
) -> None:
    """Stop the run if a clean accuracy differs from the paper's.

    Raises:
        RuntimeError: If the gate is on, the run uses the paper's test set,
            and the difference exceeds `CLEAN_GATE` points.
    """
    paper = ACCURACY_TABLES[family]
    if not (config.clean_gate and config.data == "cifar10" and name in paper.rows):
        return
    difference = 100.0 * accuracy - paper.clean(name)
    if abs(difference) > CLEAN_GATE:
        raise RuntimeError(
            f"{name}: clean accuracy {100.0 * accuracy:.2f}% differs from the "
            f"paper's {paper.clean(name):.2f}% by {difference:+.2f} points, more "
            f"than the pre-registered {CLEAN_GATE} points. Find the cause before "
            "running the attacks."
        )


def measure_network(
    config: Config,
    name: str,
    family: str,
    data: Split,
    device: torch.device,
    timing: bool = True,
    attack_plan: Sequence[Attack] | None = None,
) -> NetworkRecord:
    """Compute the bounds and run the attacks on one network.

    Args:
        config: Settings of the run.
        name: RobustBench name.
        family: `"linf"` or `"l2"`.
        data: Test images on `device`.
        device: Device of the run.
        timing: Whether to repeat the timed bound for claim c6.
        attack_plan: Attacks to run, by default every attack of the family.

    Returns:
        The record, on the host.
    """
    network = load_network(config, name, family, device)
    inputs, labels = data.inputs, data.labels
    bound_inputs: dict[str, BoundInputs] = {}
    bound_seconds: dict[str, tuple[float, ...]] = {}
    for attack in BOUNDS[family]:
        repeats = config.timing_repeats if timing and attack == TIMED_BOUND else 1
        times = []
        for _ in range(repeats):
            trajectory, seconds = _timed(
                functools.partial(
                    w_fgsm, network, inputs, labels, attack, config.batch_size
                ),
                device,
            )
            times.append(seconds)
        trajectory = trajectory.cpu()
        bound_seconds[attack.key] = tuple(times)
        bound_inputs[attack.key] = BoundInputs(
            clean_correct=trajectory.clean_correct,
            clean_loss=trajectory.clean_loss,
            gradient_norm=trajectory.gradient_norm,
            step_correct=trajectory.correct[0],
            step_loss=trajectory.loss[0],
            radius=attack.radius,
            order=attack.threat.order,
        )
    clean_correct = next(iter(bound_inputs.values())).clean_correct
    check_clean_accuracy(
        config, name, family, float(clean_correct.to(torch.float64).mean())
    )
    attacks: dict[str, AttackRecord] = {}
    for attack in ATTACKS[family] if attack_plan is None else attack_plan:
        trajectory, seconds = _timed(
            functools.partial(
                w_pgd,
                network,
                inputs,
                labels,
                attack,
                config.steps,
                STEP_RATIO,
                config.batch_size,
            ),
            device,
        )
        trajectory = trajectory.cpu()
        attacks[attack.key] = AttackRecord(
            correct=trajectory.correct,
            mean_loss=trajectory.loss.to(torch.float64).mean(1),
            seconds=seconds,
        )
        print(
            f"  {name} {attack.key}: accuracy "
            f"{100.0 * attacks[attack.key].accuracy:.2f}% ({seconds:.1f} s)",
            flush=True,
        )
    return NetworkRecord(
        name=name,
        family=family,
        settings=settings_of(config),
        clean_correct=clean_correct,
        attacks=attacks,
        bounds=bound_inputs,
        bound_seconds=bound_seconds,
    )


def _networks(config: Config) -> list[tuple[str, str]]:
    return [("linf", name) for name in config.linf_networks] + [
        ("l2", name) for name in config.l2_networks
    ]


def measure(
    config: Config, cache_dir: Path | None = None, resume: bool = False
) -> tuple[dict[tuple[str, str], NetworkRecord], NetworkRecord | None]:
    """Measure every network, and the `REPEATED` attacks of the repeat network again.

    Args:
        config: Settings of the run.
        cache_dir: Folder of the saved networks, or `None` to keep nothing.
        resume: Whether to reuse saved networks whose settings match.

    Returns:
        The records by (family, name), and the repeated record or `None`.
    """
    generator = seed_everything(SEED, deterministic=False)
    device = torch.device(config.device)
    data = load_data(config, generator).to(device)
    records: dict[tuple[str, str], NetworkRecord] = {}
    jobs = [(family, name, name, True) for family, name in _networks(config)]
    if config.repeat_network:
        name = config.repeat_network
        jobs.append(("linf", name, f"{name}_repeat", False))
    repeated = None
    for family, name, stem, timing in jobs:
        path = None if cache_dir is None else cache_dir / family / f"{stem}.pt"
        record = None
        if resume and path is not None and path.exists():
            saved = NetworkRecord.from_dict(torch.load(path, weights_only=True))
            if saved.settings == settings_of(config):
                record = saved
        if record is None:
            print(f"{family} {stem}", flush=True)
            record = measure_network(
                config, name, family, data, device, timing, None if timing else REPEATED
            )
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(record.to_dict(), path)
        if stem == name:
            records[(family, name)] = record
        else:
            repeated = record
    return records, repeated


def _accuracy(correct: torch.Tensor) -> Statistic:
    return lambda weights: weighted_mean(correct, weights)


def _bounds(record: NetworkRecord, attack: Attack) -> Callable[[torch.Tensor], Bounds]:
    return lambda weights: bounds(record.bounds[attack.key], weights)


def _upper(
    record: NetworkRecord, attack: Attack, weights: torch.Tensor
) -> torch.Tensor:
    return bounds(record.bounds[attack.key], weights).upper


def _lower(
    record: NetworkRecord, attack: Attack, weights: torch.Tensor
) -> torch.Tensor:
    return bounds(record.bounds[attack.key], weights).lower


def _ratio(record: NetworkRecord, attack: Attack) -> Statistic:
    return lambda weights: ratio(
        record.reference_correct(attack), record.clean_correct, weights
    )


def claim_statistics(records: Sequence[NetworkRecord]) -> dict[str, Statistic]:
    """Return the statistic of every claim but c6, over the `l_inf` networks.

    Each statistic maps image weights to the claim's value, so the same code
    gives the value on the test set and on every bootstrap resample.

    Args:
        records: Records of the `l_inf` networks.

    Returns:
        Statistics by claim id.
    """
    pointwise = [record.pointwise_correct(POINTWISE_LINF, 8) for record in records]

    def distributional(loss: str, dt: int) -> list[torch.Tensor]:
        key = Attack(DISTRIBUTIONAL_LINF, loss, dt).key
        return [record.attacks[key].best_correct for record in records]

    def mean_accuracy(
        correct: Sequence[torch.Tensor], weights: torch.Tensor
    ) -> torch.Tensor:
        return 100.0 * torch.stack([weighted_mean(c, weights) for c in correct]).mean(0)

    def c1(weights: torch.Tensor) -> torch.Tensor:
        return mean_accuracy(pointwise, weights) - mean_accuracy(
            distributional("redlr", 8), weights
        )

    def c2(weights: torch.Tensor) -> torch.Tensor:
        return mean_accuracy(distributional("redlr", 16), weights)

    def c3(weights: torch.Tensor) -> torch.Tensor:
        redlr, ce, dlr = (
            mean_accuracy(distributional(loss, 16), weights)
            for loss in ("redlr", "ce", "dlr")
        )
        return ((redlr < ce) & (ce < dlr)).to(weights.dtype)

    def c4(weights: torch.Tensor) -> torch.Tensor:
        inside = []
        for record in records:
            for dt in (4, 8):
                attack = Attack(POINTWISE_LINF, "ce", dt)
                value = _ratio(record, attack)(weights)
                bound = _bounds(record, attack)(weights)
                inside.append((bound.lower <= value) & (value <= bound.upper))
        return torch.stack(inside).to(weights.dtype).mean(0)

    def gaps(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        upper, lower = [], []
        for record in records:
            value = _ratio(record, TIMED_BOUND)(weights)
            bound = _bounds(record, TIMED_BOUND)(weights)
            upper.append(bound.upper - value)
            lower.append(value - bound.lower)
        return torch.stack(upper).mean(0), torch.stack(lower).mean(0)

    return {
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "c5a": lambda weights: gaps(weights)[0],
        "c5b": lambda weights: gaps(weights)[1],
    }


def speedup(record: NetworkRecord) -> float:
    """Return $\\log_{10}$ of the PGD-50 time over the bound time (claim c6).

    The PGD-50 time is the median of the four pointwise attacks, which cost
    the same, and the bound time the median of its timed repeats.
    """
    attack_seconds = statistics.median(
        record.attacks[Attack(POINTWISE_LINF, loss, dt).key].seconds
        for loss in ("ce", "dlr")
        for dt in (4, 8)
    )
    bound_seconds = statistics.median(record.bound_seconds[TIMED_BOUND.key])
    return math.log10(attack_seconds / bound_seconds)


def _value(statistic: Statistic, num_examples: int) -> float:
    return float(statistic(unit_weights(num_examples))[0])


def claim_values(records: Sequence[NetworkRecord]) -> list[float]:
    """Compute the value of every claim, in the order of `CLAIMS`."""
    num_examples = int(records[0].clean_correct.shape[0])
    values = {
        claim_id: _value(statistic, num_examples)
        for claim_id, statistic in claim_statistics(records).items()
    }
    values["c6"] = statistics.fmean(speedup(record) for record in records)
    return [values[claim.claim_id] for claim in CLAIMS]


def _network_statistics(record: NetworkRecord) -> dict[str, Statistic]:
    """Per-network statistics shown in the report, with their intervals."""
    named: dict[str, Statistic] = {"clean": _accuracy(record.clean_correct)}
    pointwise = POINTWISE_LINF if record.family == "linf" else POINTWISE_L2
    for dt in (4, 8):
        named[f"{pointwise.name}_{dt}"] = _accuracy(
            record.pointwise_correct(pointwise, dt)
        )
    for key, attack_record in record.attacks.items():
        named[key] = _accuracy(attack_record.best_correct)
    for attack in BOUNDS[record.family]:
        named[f"{attack.key}/ratio"] = _ratio(record, attack)
        named[f"{attack.key}/upper"] = functools.partial(_upper, record, attack)
        named[f"{attack.key}/lower"] = functools.partial(_lower, record, attack)
    return named


def _paper_value(record: NetworkRecord, name: str) -> float | None:
    """Return the paper's value of a per-network statistic, if it prints one."""
    table = ACCURACY_TABLES[record.family]
    if record.name not in table.rows:
        return None
    if name == "clean":
        return table.clean(record.name) / 100.0
    if "/" in name:
        key, part = name.split("/")
        for bound_table in BOUND_TABLES[record.family]:
            for dt in bound_table.budgets:
                threat = ThreatModel(bound_table.order, bound_table.ground)
                if Attack(threat, bound_table.loss, dt).key == key:
                    value = bound_table.ratio(record.name, dt)
                    if part == "upper":
                        return value + bound_table.upper_gap(record.name, dt)
                    if part == "lower":
                        return value - bound_table.lower_gap(record.name, dt)
                    return value
        return None
    *threat_name, last = name.split("_")
    dt = int(last)
    if dt not in table.budgets:
        return None
    if len(threat_name) == 2 and threat_name[0] == "winf":
        return table.pointwise(record.name, dt) / 100.0
    if len(threat_name) == 3 and threat_name[0] == "w2" and threat_name[2] == "redlr":
        return table.distributional(record.name, dt) / 100.0
    return None


def curve_record(
    config: Config,
    records: Mapping[tuple[str, str], NetworkRecord],
    repeated: NetworkRecord | None,
) -> dict[str, Any]:
    """Collect the series of the figures and the intervals of the report.

    Args:
        config: Settings of the run.
        records: Records by (family, name).
        repeated: Second record of the repeat network, or `None`.

    Returns:
        The curve record, plain JSON types.
    """
    linf = [records[("linf", name)] for name in config.linf_networks]
    num_examples = int(linf[0].clean_correct.shape[0])
    statistics_by_name: dict[str, Statistic] = {
        f"claim/{claim_id}": statistic
        for claim_id, statistic in claim_statistics(linf).items()
    }
    for record in records.values():
        for name, statistic in _network_statistics(record).items():
            statistics_by_name[f"{record.family}/{record.name}/{name}"] = statistic
    intervals = bootstrap(
        statistics_by_name, num_examples, config.bootstrap_resamples, SEED
    )
    networks: dict[str, Any] = {}
    for record in records.values():
        entries = {}
        for name, statistic in _network_statistics(record).items():
            low, high = intervals[f"{record.family}/{record.name}/{name}"]
            entries[name] = {
                "ours": _value(statistic, num_examples),
                "low": low,
                "high": high,
                "paper": _paper_value(record, name),
            }
        networks[f"{record.family}/{record.name}"] = {
            "family": record.family,
            "name": record.name,
            "statistics": entries,
            "speedup": speedup(record) if record.family == "linf" else None,
        }
    claims = dict(
        zip((claim.claim_id for claim in CLAIMS), claim_values(linf), strict=True)
    )
    repeat = None
    if repeated is not None:
        first = records[("linf", repeated.name)]
        changes = [
            abs(first.attacks[key].accuracy - repeated.attacks[key].accuracy)
            for key in repeated.attacks
        ]
        flipped = [
            int(
                (
                    first.attacks[key].best_correct
                    != repeated.attacks[key].best_correct
                ).sum()
            )
            for key in repeated.attacks
        ]
        repeat = {
            "network": repeated.name,
            "max_accuracy_change": max(changes),
            "max_changed_images": max(flipped),
        }
    return {
        "networks": networks,
        "claims": {
            claim_id: {
                "value": value,
                "low": intervals[f"claim/{claim_id}"][0]
                if f"claim/{claim_id}" in intervals
                else None,
                "high": intervals[f"claim/{claim_id}"][1]
                if f"claim/{claim_id}" in intervals
                else None,
            }
            for claim_id, value in claims.items()
        },
        "repeat": repeat,
        "settings": dataclasses.asdict(config),
        "precision": {
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
    }


def table(curves: Mapping[str, Any]) -> str:
    """Format the per-network results and the claims as a Markdown table."""
    lines = [
        "| Network | Statistic | Ours | 95% interval | Paper |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, network in curves["networks"].items():
        for name, entry in network["statistics"].items():
            paper = "" if entry["paper"] is None else f"{entry['paper']:.4f}"
            lines.append(
                f"| {key} | {name} | {entry['ours']:.4f} | "
                f"[{entry['low']:.4f}, {entry['high']:.4f}] | {paper} |"
            )
    lines += ["", "| Claim | Ours | 95% interval |", "| --- | --- | --- |"]
    for claim_id, entry in curves["claims"].items():
        interval = (
            "" if entry["low"] is None else f"[{entry['low']:.4f}, {entry['high']:.4f}]"
        )
        lines.append(f"| {claim_id} | {entry['value']:.4f} | {interval} |")
    if curves["repeat"] is not None:
        repeat = curves["repeat"]
        lines += [
            "",
            f"Repeat of {repeat['network']}: largest accuracy change "
            f"{repeat['max_accuracy_change']:.6f}, at most "
            f"{repeat['max_changed_images']} images changed.",
        ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line, run, and write the records and the table.

    Args:
        argv: Command-line arguments without the program name.
    """
    parser = argparse.ArgumentParser(description="Run the reproduction.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--table-dir", type=Path, default=RUNS_DIR)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse the networks saved by an earlier call",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config, Config)

    records, repeated = measure(config, args.table_dir / args.config.stem, args.resume)
    curves = curve_record(config, records, repeated)
    summary = table(curves)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    (args.table_dir / f"{args.config.stem}_table.md").write_text(
        summary + "\n", encoding="utf-8"
    )
    print(summary)
    write_curves(PAPER_ID, curves, args.output_dir)
    for claim in CLAIMS:
        result = make_result(
            PAPER_ID,
            claim,
            (SEED,),
            (curves["claims"][claim.claim_id]["value"],),
            config.device,
        )
        path = write_result(result, args.output_dir)
        status = "within" if result.within_tolerance else "outside"
        print(f"{claim.claim_id}: {result.mean:.6g} ({status} tolerance) -> {path}")


if __name__ == "__main__":
    main()

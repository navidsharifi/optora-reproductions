from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from ..attacks import DISTRIBUTIONAL_LINF, POINTWISE_LINF, Attack
from ..claims import CLAIMS
from ..config import Config
from ..evaluate import BoundInputs, bounds, unit_weights
from ..run import (
    ATTACKS,
    BOUNDS,
    TIMED_BOUND,
    AttackRecord,
    NetworkRecord,
    _paper_value,
    check_clean_accuracy,
    claim_statistics,
    claim_values,
    speedup,
)

N = 20


def _correct(count: int) -> torch.Tensor:
    """The first `count` of `N` images correct."""
    return torch.arange(N) < count


def _attack(count: int, seconds: float = 2.0) -> AttackRecord:
    """An attack whose smallest accuracy leaves `count` images correct."""
    correct = torch.stack([_correct(count + 2), _correct(count), _correct(count + 1)])
    return AttackRecord(correct, torch.zeros(3, dtype=torch.float64), seconds)


def _bound(attack: Attack, clean: int, step: int) -> BoundInputs:
    return BoundInputs(
        clean_correct=_correct(clean),
        clean_loss=torch.where(_correct(clean), 0.1, 2.0),
        gradient_norm=torch.ones(N),
        step_correct=_correct(step),
        step_loss=torch.where(_correct(step), 0.3, 2.0),
        radius=attack.radius,
        order=attack.threat.order,
    )


def _record(name: str = "net", family: str = "linf") -> NetworkRecord:
    """A record whose accuracies are fixed fractions of 20 images.

    Clean 18, pointwise 12 (CE) and 13 (DLR) at every budget, W_2 ReDLR 8,
    CE 11 and DLR 15, and every W-FGSM step leaves 14.
    """
    attacks = {}
    for attack in ATTACKS[family]:
        if attack.threat.order == math.inf:
            count = 12 if attack.loss == "ce" else 13
        else:
            count = {"redlr": 8, "ce": 11, "dlr": 15}[attack.loss]
        attacks[attack.key] = _attack(count)
    return NetworkRecord(
        name=name,
        family=family,
        settings={},
        clean_correct=_correct(18),
        attacks=attacks,
        bounds={attack.key: _bound(attack, 18, 14) for attack in BOUNDS[family]},
        bound_seconds={attack.key: (0.1, 0.3, 0.2) for attack in BOUNDS[family]},
    )


def test_every_reference_of_the_bounds_and_claims_is_attacked() -> None:
    for family in ("linf", "l2"):
        record = _record(family=family)
        for attack in BOUNDS[family]:
            record.reference_correct(attack)
    keys = {attack.key for attack in ATTACKS["linf"]}
    for loss in ("redlr", "ce", "dlr"):
        assert Attack(DISTRIBUTIONAL_LINF, loss, 16).key in keys
    assert TIMED_BOUND in BOUNDS["linf"]


def test_attack_record_reads_the_first_step_of_smallest_accuracy() -> None:
    record = _attack(5)

    assert record.accuracy == 5 / N
    torch.testing.assert_close(record.best_correct, _correct(5))


def test_pointwise_correct_combines_ce_and_dlr_per_image() -> None:
    record = _record()
    record.attacks[Attack(POINTWISE_LINF, "dlr", 8).key] = AttackRecord(
        (torch.arange(N) >= 5).unsqueeze(0), torch.zeros(1, dtype=torch.float64), 1.0
    )

    combined = record.pointwise_correct(POINTWISE_LINF, 8)

    torch.testing.assert_close(combined, (torch.arange(N) >= 5) & _correct(12))


def test_record_round_trips_through_torch_save(tmp_path: Path) -> None:
    record = _record()
    path = tmp_path / "net.pt"

    torch.save(record.to_dict(), path)
    loaded = NetworkRecord.from_dict(torch.load(path, weights_only=True))

    assert loaded.name == record.name and loaded.family == record.family
    assert loaded.attacks.keys() == record.attacks.keys()
    for key in record.attacks:
        torch.testing.assert_close(
            loaded.attacks[key].correct, record.attacks[key].correct
        )
    assert loaded.bounds.keys() == record.bounds.keys()
    assert loaded.bound_seconds == record.bound_seconds


def test_claim_values_of_known_records() -> None:
    records = [_record("a"), _record("b")]

    values = dict(
        zip((claim.claim_id for claim in CLAIMS), claim_values(records), strict=True)
    )

    assert values["c1"] == pytest.approx(100.0 * (12 - 8) / N)
    assert values["c2"] == pytest.approx(100.0 * 8 / N)
    assert values["c3"] == 1.0
    reference = 12 / 18
    bound = bounds(records[0].bounds[TIMED_BOUND.key], unit_weights(N))
    inside = float(bound.lower[0]) <= reference <= float(bound.upper[0])
    assert values["c4"] == float(inside)
    assert values["c5a"] == pytest.approx(float(bound.upper[0]) - reference)
    assert values["c5b"] == pytest.approx(reference - float(bound.lower[0]))
    assert values["c6"] == pytest.approx(math.log10(2.0 / 0.2))


def test_c3_is_zero_when_the_losses_are_out_of_order() -> None:
    record = _record()
    record.attacks[Attack(DISTRIBUTIONAL_LINF, "ce", 16).key] = _attack(16)

    value = claim_statistics([record])["c3"](unit_weights(N))

    assert float(value[0]) == 0.0


def test_speedup_uses_medians() -> None:
    record = _record()
    record.attacks[Attack(POINTWISE_LINF, "ce", 4).key] = _attack(12, seconds=100.0)

    assert speedup(record) == pytest.approx(math.log10(2.0 / 0.2))


def test_paper_values_of_a_known_network() -> None:
    record = _record("Wong2020Fast")

    assert _paper_value(record, "clean") == pytest.approx(0.8334)
    assert _paper_value(record, "winf_linf_8") == pytest.approx(0.6723)
    assert _paper_value(record, "w2_linf_redlr_16") == pytest.approx(0.3696)
    assert _paper_value(record, "winf_linf_ce_8/ratio") == pytest.approx(0.8068)
    assert _paper_value(record, "winf_linf_ce_8/upper") == pytest.approx(
        0.8068 + 0.0301
    )
    assert _paper_value(record, "winf_linf_ce_8/lower") == pytest.approx(
        0.8068 - 0.0608
    )
    assert _paper_value(record, "w2_linf_redlr_1/ratio") == pytest.approx(0.9674)
    assert _paper_value(record, "w2_linf_ce_16") is None
    assert _paper_value(record, "w2_linf_redlr_1") is None
    assert _paper_value(_record("unknown"), "clean") is None


def test_paper_values_of_an_l2_network() -> None:
    record = _record("Sehwag2021Proxy_R18", "l2")

    assert _paper_value(record, "winf_l2_8") == pytest.approx(0.8387)
    assert _paper_value(record, "w2_l2_redlr_16") == pytest.approx(0.6502)
    assert _paper_value(record, "w2_l2_redlr_2/upper") == pytest.approx(0.9789 + 0.0097)


def _config(gate: bool = True) -> Config:
    return Config(data="cifar10", linf_networks=("Wong2020Fast",), clean_gate=gate)


def test_clean_gate_accepts_the_paper_accuracy_and_stops_on_a_gap() -> None:
    check_clean_accuracy(_config(), "Wong2020Fast", "linf", 0.8334)
    check_clean_accuracy(_config(), "Wong2020Fast", "linf", 0.8338)
    check_clean_accuracy(_config(gate=False), "Wong2020Fast", "linf", 0.5)
    check_clean_accuracy(_config(), "unknown", "linf", 0.5)
    with pytest.raises(RuntimeError, match="pre-registered"):
        check_clean_accuracy(_config(), "Wong2020Fast", "linf", 0.8344)

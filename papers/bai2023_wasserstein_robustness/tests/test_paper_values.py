from __future__ import annotations

import math

import pytest

from ..claims import CLAIMS
from ..paper_values import (
    LINF_NETWORKS,
    TABLE_3,
    TABLE_4,
    TABLE_5,
    TABLE_6,
    TABLE_7,
    TABLE_8,
    AccuracyTable,
    BoundTable,
    budget,
)


def test_claim_values_are_the_means_of_the_transcribed_rows() -> None:
    values = {claim.claim_id: claim.paper_value for claim in CLAIMS}

    assert values["c1"] == pytest.approx(82.84 / 9)
    assert values["c2"] == pytest.approx(384.95 / 9)
    assert values["c3"] == 1.0
    assert values["c4"] == 1.0
    assert values["c5a"] == pytest.approx(0.2368 / 9)
    assert values["c5b"] == pytest.approx(0.3604 / 9)
    assert values["c6"] == pytest.approx(math.log10(50.0))


def test_claim_ids_are_unique_and_tolerances_positive_where_continuous() -> None:
    ids = [claim.claim_id for claim in CLAIMS]
    assert len(set(ids)) == len(ids)
    for claim in CLAIMS:
        if claim.claim_id not in ("c3", "c4"):
            assert claim.tolerance > 0


def test_every_table_lists_the_networks_of_its_family() -> None:
    for table in (TABLE_4, TABLE_7, TABLE_8):
        assert tuple(table.rows) == LINF_NETWORKS
    for table in (TABLE_3, TABLE_5, TABLE_6):
        assert len(table.rows) == 3


def test_table_7_ratio_is_the_table_4_pointwise_over_clean_accuracy() -> None:
    for name in LINF_NETWORKS:
        for dt in TABLE_7.budgets:
            implied = TABLE_4.pointwise(name, dt) / TABLE_4.clean(name)
            # Rebuffi2021Fixing_R18_ddpm at 4/255 is off by 3e-4 in the paper.
            assert TABLE_7.ratio(name, dt) == pytest.approx(implied, abs=4e-4)


def test_every_printed_bound_brackets_its_ratio() -> None:
    for table in (TABLE_5, TABLE_6, TABLE_7, TABLE_8):
        for name in table.rows:
            for dt in table.budgets:
                assert table.upper_gap(name, dt) > 0
                assert table.lower_gap(name, dt) > 0


def test_budgets_follow_the_authors_main() -> None:
    assert budget(4, math.inf) == pytest.approx(2 / 255)
    assert budget(1, math.inf) == 1 / 510
    assert budget(16, 2.0) == 0.5
    assert budget(1, 2.0) == 1 / 32


def test_rows_of_the_wrong_length_are_rejected() -> None:
    with pytest.raises(ValueError, match="row has"):
        AccuracyTable("T", math.inf, (4,), {"a": (1.0, 2.0)})
    with pytest.raises(ValueError, match="row has"):
        BoundTable("T", math.inf, math.inf, "ce", (4,), {"a": (1.0, 2.0)})

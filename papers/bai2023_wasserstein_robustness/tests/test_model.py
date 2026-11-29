from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from ..model import load_robustbench, random_network


def test_random_network_is_frozen_and_seeded_by_its_name() -> None:
    first = random_network("a", torch.device("cpu"))
    again = random_network("a", torch.device("cpu"))
    other = random_network("b", torch.device("cpu"))
    images = torch.rand(2, 3, 32, 32)

    assert not first.training
    assert not any(parameter.requires_grad for parameter in first.parameters())
    torch.testing.assert_close(first(images), again(images))
    assert not torch.equal(first(images), other(images))
    assert first(images).shape == (2, 10)


def test_random_network_leaves_the_global_generator_alone() -> None:
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)

    random_network("a", torch.device("cpu"))

    torch.testing.assert_close(torch.rand(3), expected)


def test_load_robustbench_names_the_threat_model_and_freezes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    def load_model(**kwargs: Any) -> nn.Module:
        calls.append(kwargs)
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))

    utils = types.ModuleType("robustbench.utils")
    utils.load_model = load_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "robustbench", types.ModuleType("robustbench"))
    monkeypatch.setitem(sys.modules, "robustbench.utils", utils)

    network = load_robustbench("Wong2020Fast", "linf", torch.device("cpu"), tmp_path)

    assert calls == [
        {
            "model_name": "Wong2020Fast",
            "model_dir": str(tmp_path),
            "dataset": "cifar10",
            "threat_model": "Linf",
        }
    ]
    assert not network.training
    assert not any(parameter.requires_grad for parameter in network.parameters())


def test_load_robustbench_rejects_an_unknown_family() -> None:
    with pytest.raises(ValueError, match="family"):
        load_robustbench("Wong2020Fast", "l1", torch.device("cpu"))

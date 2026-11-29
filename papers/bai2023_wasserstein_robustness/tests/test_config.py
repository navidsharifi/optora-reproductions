from __future__ import annotations

from typing import Any

import pytest

from ..config import Config


def _config(**changes: Any) -> Config:
    settings: dict[str, Any] = {"data": "random", "linf_networks": ("a", "b")}
    settings.update(changes)
    return Config(**settings)


def test_defaults_follow_the_paper() -> None:
    config = _config()

    assert config.num_examples == 10_000
    assert config.steps == 50
    assert config.clean_gate


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"data": "mnist"}, "data must be one of"),
        ({"linf_networks": ()}, "at least one"),
        ({"linf_networks": ("a", "a")}, "linf_networks must not repeat"),
        ({"l2_networks": ("c", "c")}, "l2_networks must not repeat"),
        ({"repeat_network": "c"}, "repeat_network"),
        ({"steps": 0}, "steps must be at least 1"),
        ({"batch_size": 0}, "batch_size must be at least 1"),
        ({"bootstrap_resamples": 0}, "bootstrap_resamples"),
    ],
)
def test_invalid_settings_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**changes)

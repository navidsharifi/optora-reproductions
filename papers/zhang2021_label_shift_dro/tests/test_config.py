"""Tests of the settings and their validation."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from optora_reproductions.config import load_config

from ..config import METHODS, Config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def smoke() -> Config:
    return load_config(CONFIGS / "smoke.toml", Config)


def test_full_config_follows_figure_9_and_the_approved_choices() -> None:
    config = load_config(CONFIGS / "full.toml", Config)

    assert config.data == "cifar100" and config.seeds == (0, 1, 2)
    assert config.methods == METHODS
    assert config.radii == (0.01, 0.1, 0.3)
    assert config.agnostic_step_sizes == (0.001, 0.01, 0.1)
    assert len(config.adversary_step_sizes) == len(config.stabilisers) == 1
    assert config.held_out == 0 and config.widths == (16, 32, 64, 128)
    assert (config.loss_clip, config.ema_decay) == (2.0, 0.999)
    assert (config.tau_max, config.device) == (5.0, "cuda")


def test_pilot_holds_out_a_split_and_searches_every_pair() -> None:
    config = load_config(CONFIGS / "pilot.toml", Config)

    assert config.held_out == 50 and config.methods == ("advshift",)
    assert config.radii == (0.1,)
    assert config.adversary_step_sizes == (0.01, 0.1, 1.0)
    assert config.stabilisers == (0.0, 0.001)


def test_defaults_are_the_full_run_values() -> None:
    config = Config(data="synthetic", seeds=(0,))

    assert config.epochs == 200 and config.batch_size == 128
    assert config.precision == "bfloat16" and config.device == "cpu"


@pytest.mark.parametrize(
    "changes",
    [
        {"data": "imagenet"},
        {"seeds": ()},
        {"seeds": (0, 0)},
        {"methods": ()},
        {"methods": ("erm", "erm")},
        {"methods": ("balanced",)},
        {"radii": ()},
        {"radii": (0.1, 0.1)},
        {"radii": (0.0,)},
        {"agnostic_step_sizes": (-0.1,)},
        {"adversary_step_sizes": (0.0,)},
        {"stabilisers": (-1e-3,)},
        {"held_out": -1},
        {"epochs": 0},
        {"batch_size": 0},
        {"eval_interval": 0},
        {"synthetic_train": 0},
        {"synthetic_test": 0},
        {"learning_rate": 0.0},
        {"loss_clip": 0.0},
        {"tau_max": -1.0},
        {"momentum": 1.0},
        {"weight_decay": -1.0},
        {"ema_decay": 1.0},
        {"ema_decay": 0.0},
        {"widths": (16, 32, 64)},
        {"widths": (16, 32, 64, 0)},
        {"tau_points": 1},
        {"precision": "float16"},
    ],
)
def test_invalid_settings_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(smoke(), **changes)


def test_a_zero_stabiliser_is_accepted() -> None:
    dataclasses.replace(smoke(), stabilisers=(0.0, 0.001))

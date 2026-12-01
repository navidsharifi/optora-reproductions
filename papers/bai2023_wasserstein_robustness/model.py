"""The networks under attack: RobustBench checkpoints, or small random networks.

The full run loads the paper's networks from the RobustBench model zoo,
pinned in the `adversarial` extra. RobustBench is imported only when a
checkpoint is loaded, so the smoke run and the tests need only PyTorch.
Every network is returned in eval mode with frozen parameters, so the
attacks differentiate the inputs only and batch normalization uses its
running statistics, as in the authors' code.
"""

from __future__ import annotations

import importlib
import zlib
from pathlib import Path

import torch
from torch import nn

from .data import DATA_DIR, NUM_CLASSES

MODEL_DIR = DATA_DIR / "models"
THREAT_MODELS = {"linf": "Linf", "l2": "L2"}
"""RobustBench name of the threat model each family of networks was trained for."""


def freeze(network: nn.Module) -> nn.Module:
    """Put `network` in eval mode and stop gradients to its parameters."""
    network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return network


def load_robustbench(
    name: str, family: str, device: torch.device, model_dir: Path = MODEL_DIR
) -> nn.Module:
    """Load a CIFAR-10 network of the RobustBench model zoo.

    Args:
        name: RobustBench name, for example `"Wong2020Fast"`.
        family: `"linf"` or `"l2"`, the threat model it was trained for.
        device: Device of the returned network.
        model_dir: Folder of the cached checkpoints.

    Returns:
        The frozen network, which takes images with pixels in $[0, 1]$.

    Raises:
        ValueError: If `family` is unknown.
    """
    if family not in THREAT_MODELS:
        raise ValueError(f"family must be one of {sorted(THREAT_MODELS)}")
    utils = importlib.import_module("robustbench.utils")
    network: nn.Module = utils.load_model(
        model_name=name,
        model_dir=str(model_dir),
        dataset="cifar10",
        threat_model=THREAT_MODELS[family],
    )
    return freeze(network.to(device))


def random_network(name: str, device: torch.device) -> nn.Module:
    """Return a small convolutional network with weights drawn from its name.

    Args:
        name: Name the weights are seeded with, so that a network keeps its
            weights from run to run.
        device: Device of the returned network.

    Returns:
        The frozen network.
    """
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(zlib.crc32(name.encode()))
    try:
        network = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, NUM_CLASSES),
        )
    finally:
        torch.random.set_rng_state(generator_state)
    return freeze(network.to(device))

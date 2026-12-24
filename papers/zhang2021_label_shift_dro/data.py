r"""CIFAR-100, a class-stratified held-out split, and random images for smoke runs.

CIFAR-100 is read through `torchvision.datasets.CIFAR100`, which downloads
the archive once and checks its MD5 digest. Images stay as 8-bit tensors in
channels-first layout, so the whole training set fits on the GPU and the
augmentation runs there.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from . import PAPER_ID

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / PAPER_ID
NUM_CLASSES = 100
IMAGE_SHAPE = (3, 32, 32)


@dataclass(frozen=True)
class Split:
    """Images and integer labels of one split.

    Attributes:
        images: `uint8` images of shape `(n, 3, 32, 32)`.
        labels: Class of each image, of shape `(n,)`.
    """

    images: torch.Tensor
    labels: torch.Tensor

    def __post_init__(self) -> None:
        if self.images.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"got {self.images.shape[0]} images but {self.labels.shape[0]} labels"
            )

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def to(self, device: torch.device) -> Split:
        """Return the split on `device`."""
        return Split(self.images.to(device), self.labels.to(device))

    def label_distribution(self) -> torch.Tensor:
        """Return the proportion of each class, float64, of shape `(NUM_CLASSES,)`."""
        counts = torch.bincount(self.labels, minlength=NUM_CLASSES)
        return counts.double() / len(self)


@dataclass(frozen=True)
class Dataset:
    """The training split and the split the models are evaluated on.

    Attributes:
        train: Images the models are trained on.
        evaluation: Test set, or the held-out part of the training set.
    """

    train: Split
    evaluation: Split


def load_cifar100(data_dir: Path = DATA_DIR) -> tuple[Split, Split]:
    """Download CIFAR-100 once and return its training and test sets.

    Args:
        data_dir: Folder of the cached archive.

    Returns:
        The 50,000 training and 10,000 test images in the order of the
        archive.
    """
    from torchvision.datasets import CIFAR100

    splits = []
    for train in (True, False):
        dataset = CIFAR100(root=str(data_dir), train=train, download=True)
        images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()
        labels = torch.as_tensor(dataset.targets, dtype=torch.int64)
        splits.append(Split(images, labels))
    return splits[0], splits[1]


def hold_out(split: Split, per_class: int, generator: torch.Generator) -> Dataset:
    """Move `per_class` random images of every class into a held-out split.

    Args:
        split: Training set to divide.
        per_class: Images of each class to hold out.
        generator: CPU generator of the choice.

    Returns:
        The remaining images as the training split and the held-out images
        as the evaluation split, both in their original order.

    Raises:
        ValueError: If a class has no more than `per_class` images.
    """
    counts = torch.bincount(split.labels, minlength=NUM_CLASSES)
    if int(counts.min()) <= per_class:
        raise ValueError(f"every class needs more than {per_class} images")
    keys = torch.rand(len(split), generator=generator, dtype=torch.float64)
    order = torch.argsort(split.labels * 2.0 + keys)
    rank = torch.empty_like(order)
    starts = torch.cumsum(counts, dim=0) - counts
    rank[order] = torch.arange(len(split)) - starts[split.labels[order]]
    held = rank < per_class
    return Dataset(
        train=Split(split.images[~held], split.labels[~held]),
        evaluation=Split(split.images[held], split.labels[held]),
    )


def random_images(per_class: int, generator: torch.Generator) -> Split:
    """Draw random images with `per_class` images of every class, for a smoke run.

    Args:
        per_class: Images of each class.
        generator: CPU generator of the draws.

    Returns:
        `uint8` images of shape `(100 * per_class, 3, 32, 32)`, the classes
        in a random order.
    """
    size = NUM_CLASSES * per_class
    images = torch.randint(256, (size, *IMAGE_SHAPE), generator=generator)
    labels = torch.arange(NUM_CLASSES).repeat(per_class)
    order = torch.randperm(size, generator=generator)
    return Split(images.to(torch.uint8), labels[order])

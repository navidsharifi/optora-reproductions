"""Tests of the data loading, the held-out split and the smoke images."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ..data import (
    DATA_DIR,
    IMAGE_SHAPE,
    NUM_CLASSES,
    Split,
    hold_out,
    load_cifar100,
    random_images,
)


def test_random_images_hold_every_class_equally_often() -> None:
    split = random_images(3, torch.Generator().manual_seed(0))

    assert split.images.shape == (3 * NUM_CLASSES, *IMAGE_SHAPE)
    assert split.images.dtype == torch.uint8
    assert torch.equal(
        torch.bincount(split.labels, minlength=NUM_CLASSES),
        torch.full((NUM_CLASSES,), 3),
    )
    assert torch.allclose(
        split.label_distribution(),
        torch.full((NUM_CLASSES,), 0.01, dtype=torch.float64),
    )


def test_random_images_depend_only_on_the_generator() -> None:
    first = random_images(2, torch.Generator().manual_seed(5))
    second = random_images(2, torch.Generator().manual_seed(5))

    assert torch.equal(first.images, second.images)
    assert torch.equal(first.labels, second.labels)


def test_split_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        Split(torch.zeros(3, *IMAGE_SHAPE, dtype=torch.uint8), torch.zeros(2))


def test_split_moves_to_a_device() -> None:
    split = random_images(1, torch.Generator().manual_seed(0))

    moved = split.to(torch.device("cpu"))

    assert torch.equal(moved.labels, split.labels) and len(moved) == len(split)


def test_hold_out_takes_the_same_number_of_images_from_every_class() -> None:
    split = random_images(5, torch.Generator().manual_seed(1))

    data = hold_out(split, 2, torch.Generator().manual_seed(2))

    held = torch.bincount(data.evaluation.labels, minlength=NUM_CLASSES)
    kept = torch.bincount(data.train.labels, minlength=NUM_CLASSES)
    assert torch.equal(held, torch.full((NUM_CLASSES,), 2))
    assert torch.equal(kept, torch.full((NUM_CLASSES,), 3))


def test_hold_out_partitions_the_images() -> None:
    split = random_images(4, torch.Generator().manual_seed(3))

    data = hold_out(split, 1, torch.Generator().manual_seed(4))

    every = torch.cat([data.train.images, data.evaluation.images]).flatten(1)
    original = split.images.flatten(1)
    assert len(every) == len(original)
    assert torch.equal(
        torch.sort(every.sum(dim=1).long()).values,
        torch.sort(original.sum(dim=1).long()).values,
    )


def test_hold_out_depends_on_the_generator() -> None:
    split = random_images(6, torch.Generator().manual_seed(3))

    first = hold_out(split, 2, torch.Generator().manual_seed(0))
    second = hold_out(split, 2, torch.Generator().manual_seed(1))

    assert not torch.equal(first.evaluation.images, second.evaluation.images)


def test_hold_out_needs_images_left_for_training() -> None:
    split = random_images(2, torch.Generator().manual_seed(0))

    with pytest.raises(ValueError):
        hold_out(split, 2, torch.Generator().manual_seed(0))


@pytest.mark.skipif(
    not (Path(DATA_DIR) / "cifar-100-python").exists(),
    reason="CIFAR-100 is not downloaded",
)
def test_cifar100_has_the_published_sizes_and_balanced_classes() -> None:
    train, test = load_cifar100()

    assert train.images.shape == (50_000, *IMAGE_SHAPE)
    assert test.images.shape == (10_000, *IMAGE_SHAPE)
    assert torch.equal(
        torch.bincount(train.labels, minlength=NUM_CLASSES),
        torch.full((NUM_CLASSES,), 500),
    )
    assert torch.equal(
        torch.bincount(test.labels, minlength=NUM_CLASSES),
        torch.full((NUM_CLASSES,), 100),
    )

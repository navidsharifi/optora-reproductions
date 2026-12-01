from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision.transforms import functional

from .. import data
from ..data import IMAGE_SHAPE, Split, load_cifar10_test, random_images


def test_random_images_have_the_cifar_shape_and_range() -> None:
    split = random_images(5, torch.Generator().manual_seed(0))

    assert split.inputs.shape == (5, *IMAGE_SHAPE)
    assert 0.0 <= float(split.inputs.min()) <= float(split.inputs.max()) <= 1.0
    assert split.labels.dtype == torch.int64
    assert len(split) == 5


def test_random_images_are_reproducible() -> None:
    first = random_images(4, torch.Generator().manual_seed(3))
    second = random_images(4, torch.Generator().manual_seed(3))

    torch.testing.assert_close(first.inputs, second.inputs)
    torch.testing.assert_close(first.labels, second.labels)


def test_split_head_and_length_check() -> None:
    split = random_images(6, torch.Generator().manual_seed(0))

    head = split.head(2)

    torch.testing.assert_close(head.inputs, split.inputs[:2])
    with pytest.raises(ValueError, match="labels"):
        Split(split.inputs, split.labels[:3])


def test_cifar10_is_converted_like_to_tensor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pixels = np.random.default_rng(0).integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)

    class FakeCIFAR10:
        def __init__(self, root: str, train: bool, download: bool) -> None:
            assert not train and download
            self.data = pixels
            self.targets = [3, 1, 4]

    monkeypatch.setitem(
        __import__("sys").modules,
        "torchvision.datasets",
        types.SimpleNamespace(CIFAR10=FakeCIFAR10),
    )

    split = load_cifar10_test(tmp_path)

    expected = torch.stack([functional.to_tensor(image) for image in pixels])
    torch.testing.assert_close(split.inputs, expected)
    assert split.labels.tolist() == [3, 1, 4]
    assert data.TEST_SIZE == 10_000

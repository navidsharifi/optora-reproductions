r"""The CIFAR-10 test set as the authors loaded it, and random images for smoke runs.

The authors read CIFAR-10 through `torchvision.datasets.CIFAR10` with the
`ToTensor` transform and no normalization, since RobustBench networks
normalize their inputs themselves. The same archive is downloaded here, and
torchvision checks its MD5 digest. `ToTensor` divides the 8-bit pixels by
255 and moves the channels first, which is done here on the whole array.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from . import PAPER_ID

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / PAPER_ID
NUM_CLASSES = 10
IMAGE_SHAPE = (3, 32, 32)
TEST_SIZE = 10_000


@dataclass(frozen=True)
class Split:
    """Images and integer labels of the test set.

    Attributes:
        inputs: Images of shape `(n, 3, 32, 32)` with pixels in $[0, 1]$.
        labels: Class of each image, of shape `(n,)`.
    """

    inputs: torch.Tensor
    labels: torch.Tensor

    def __post_init__(self) -> None:
        if self.inputs.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"got {self.inputs.shape[0]} images but {self.labels.shape[0]} labels"
            )

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def head(self, size: int) -> Split:
        """Return the first `size` examples."""
        return Split(self.inputs[:size], self.labels[:size])

    def to(self, device: torch.device) -> Split:
        """Return the split on `device`."""
        return Split(self.inputs.to(device), self.labels.to(device))


def load_cifar10_test(data_dir: Path = DATA_DIR) -> Split:
    """Download the CIFAR-10 test set once and return it as tensors.

    Args:
        data_dir: Folder of the cached archive.

    Returns:
        The 10,000 test images in the order of the archive, float32.
    """
    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=str(data_dir), train=False, download=True)
    pixels = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
    inputs = pixels.to(torch.float32).div(255.0).contiguous()
    labels = torch.as_tensor(dataset.targets, dtype=torch.int64)
    return Split(inputs, labels)


def random_images(size: int, generator: torch.Generator) -> Split:
    """Draw uniform random images and labels for a smoke run.

    Args:
        size: Number of images.
        generator: CPU generator the draws come from.

    Returns:
        Images of shape `(size, 3, 32, 32)` and labels in `[0, 10)`.
    """
    inputs = torch.rand((size, *IMAGE_SHAPE), generator=generator)
    labels = torch.randint(NUM_CLASSES, (size,), generator=generator)
    return Split(inputs, labels)

"""Settings of the experiment, loaded from `configs/*.toml`.

The threat models, budgets, losses, step count and step size are the
paper's method and live in `run.py` and `attacks.py`. A configuration
chooses the data, the networks, the batch size of the passes, the timing
and bootstrap effort, and the device.
"""

from __future__ import annotations

from dataclasses import dataclass

_DATA = ("cifar10", "random")


@dataclass(frozen=True)
class Config:
    """Settings of one run.

    Attributes:
        data: `"cifar10"` for the paper's test set and RobustBench networks,
            or `"random"` for random images and small random networks, the
            smoke run.
        linf_networks: RobustBench names of the $\\ell_\\infty$ networks.
        l2_networks: RobustBench names of the $\\ell_2$ networks.
        num_examples: Test images used, from the start of the split. The
            paper uses all 10,000.
        steps: Steps of every W-PGD attack, 50 in the paper.
        batch_size: Images per forward and backward pass. Every pass runs
            the network in eval mode, so it changes rounding only.
        timing_repeats: Timed repeats of the bounds of claim c6.
        repeat_network: Network whose attacks run twice to measure the
            run-to-run spread of the GPU, or `""` for none.
        bootstrap_resamples: Resamples of the test images behind every
            interval.
        clean_gate: Whether to stop before the attacks when a clean
            accuracy differs from the paper's by more than 0.05 points.
        device: PyTorch device, for example `"cpu"` or `"cuda"`.
    """

    data: str
    linf_networks: tuple[str, ...]
    l2_networks: tuple[str, ...] = ()
    num_examples: int = 10_000
    steps: int = 50
    batch_size: int = 250
    timing_repeats: int = 5
    repeat_network: str = ""
    bootstrap_resamples: int = 2000
    clean_gate: bool = True
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.data not in _DATA:
            raise ValueError(f"data must be one of {_DATA}, got {self.data!r}")
        if not self.linf_networks:
            raise ValueError("at least one l_inf network is required")
        for name, networks in (
            ("linf_networks", self.linf_networks),
            ("l2_networks", self.l2_networks),
        ):
            if len(set(networks)) < len(networks):
                raise ValueError(f"{name} must not repeat")
        if self.repeat_network and self.repeat_network not in self.linf_networks:
            raise ValueError(
                f"repeat_network must be one of linf_networks, got "
                f"{self.repeat_network!r}"
            )
        for name in (
            "num_examples",
            "steps",
            "batch_size",
            "timing_repeats",
            "bootstrap_resamples",
        ):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")

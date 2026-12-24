"""Settings of the experiment, loaded from `configs/*.toml`."""

from __future__ import annotations

from dataclasses import dataclass

METHODS = ("erm", "agnostic", "advshift", "optora")
_DATA = ("cifar100", "synthetic")
_PRECISIONS = ("bfloat16", "float32")


def _check_nonempty(name: str, values: tuple[float, ...], positive: bool) -> None:
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be nonempty and distinct, got {values}")
    if any(value < 0.0 or (positive and value == 0.0) for value in values):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"every entry of {name} must be {bound}, got {values}")


@dataclass(frozen=True)
class Config:
    r"""Settings of the CIFAR-100 experiment of Appendix C.3.

    Every method trains the same network with the same SGD schedule and
    differs only in the weight of each class in the loss. Agnostic moves
    the class weights by exponentiated-gradient ascent with no constraint,
    AdvShift by the proximal mirror step of Algorithm 1 within the KL ball
    of radius $r$, and the Optora arm sets them to the exact worst case of
    that ball for a running estimate of the class losses.

    Attributes:
        data: `"cifar100"` for the paper's dataset or `"synthetic"` for the
            random images of the smoke run.
        seeds: Seeds of the independent runs.
        methods: Methods to train, a subset of `METHODS`.
        radii: KL radii $r$ of AdvShift and of the Optora arm.
        agnostic_step_sizes: Ascent step sizes of Agnostic.
        adversary_step_sizes: Step sizes $\eta_\pi$ of AdvShift.
        stabilisers: Constants $\epsilon$ that AdvShift adds to every class
            weight after each step.
        held_out: Training images per class held out as the validation
            split, or 0 to train on the whole training set and validate on
            the test set.
        epochs: Training epochs.
        batch_size: Examples per SGD step.
        learning_rate: Initial learning rate of the cosine schedule.
        momentum: SGD momentum.
        weight_decay: SGD weight decay on every parameter.
        widths: Channels of the four stages of the ResNet-18.
        loss_clip: Largest per-example loss the class weights see.
        ema_decay: Decay of the moving averages of the label distribution
            and of the class losses.
        eval_interval: Epochs between evaluations.
        tau_max: Largest KL threshold of the evaluation.
        tau_points: Points of the grid of KL thresholds on `[0, tau_max]`.
        synthetic_train: Training images per class of the synthetic data.
        synthetic_test: Test images per class of the synthetic data.
        precision: `"bfloat16"` for bfloat16 autocast in channels-last
            memory format, or `"float32"`.
        device: PyTorch device.
    """

    data: str
    seeds: tuple[int, ...]
    methods: tuple[str, ...] = METHODS
    radii: tuple[float, ...] = (0.01, 0.1, 0.3)
    agnostic_step_sizes: tuple[float, ...] = (0.001, 0.01, 0.1)
    adversary_step_sizes: tuple[float, ...] = (0.1,)
    stabilisers: tuple[float, ...] = (0.0,)
    held_out: int = 0
    epochs: int = 200
    batch_size: int = 128
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    widths: tuple[int, ...] = (16, 32, 64, 128)
    loss_clip: float = 2.0
    ema_decay: float = 0.999
    eval_interval: int = 10
    tau_max: float = 5.0
    tau_points: int = 51
    synthetic_train: int = 4
    synthetic_test: int = 2
    precision: str = "bfloat16"
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.data not in _DATA:
            raise ValueError(f"data must be one of {_DATA}, got {self.data!r}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be nonempty and distinct, got {self.seeds}")
        if not self.methods or not set(self.methods) <= set(METHODS):
            raise ValueError(f"methods must be a nonempty subset of {METHODS}")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError(f"methods must not repeat, got {self.methods}")
        for name in ("radii", "agnostic_step_sizes", "adversary_step_sizes"):
            _check_nonempty(name, getattr(self, name), positive=True)
        _check_nonempty("stabilisers", self.stabilisers, positive=False)
        if self.held_out < 0:
            raise ValueError(f"held_out must be nonnegative, got {self.held_out}")
        for name in (
            "epochs",
            "batch_size",
            "eval_interval",
            "synthetic_train",
            "synthetic_test",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in ("learning_rate", "loss_clip", "tau_max"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.momentum < 1.0 or self.weight_decay < 0.0:
            raise ValueError("momentum must be in [0, 1) and weight_decay >= 0")
        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), got {self.ema_decay}")
        if len(self.widths) != 4 or min(self.widths) < 1:
            raise ValueError(f"widths must be four positive ints, got {self.widths}")
        if self.tau_points < 2:
            raise ValueError("tau_points must be at least 2")
        if self.precision not in _PRECISIONS:
            raise ValueError(
                f"precision must be one of {_PRECISIONS}, got {self.precision!r}"
            )

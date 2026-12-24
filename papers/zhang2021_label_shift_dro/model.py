r"""Training under adversarial label shift, Zhang et al. (2021), Algorithm 1.

Every method minimizes the importance-weighted loss of Section 3.1,

$$
\frac{1}{b} \sum_{i=1}^{b} \frac{\pi(y_i)}{p_{\mathrm{emp}}(y_i)}\,
    \ell(x_i, y_i, \theta),
$$

with SGD, and the methods differ only in the class weights $\pi$. ERM keeps
$\pi = p_{\mathrm{emp}}$. After each SGD step the robust methods read the
class losses of the minibatch through the unbiased estimate of step 7,
$g(k) = \frac1b \sum_j \mathbb 1\{y_j = k\} \min(\ell_j, c) / p_{\mathrm{emp}}(k)$,
with the clip $c = 2$ of Section 3.5, and move $\pi$.

- Agnostic plays exponentiated-gradient ascent with no constraint, the
  minimax risk of Eq. (2), through `optora.OnlineGroupDRO`.
- AdvShift takes the proximal mirror step of Lemma 2 for the KL ball of
  radius $r$, with $2\gamma_c\lambda = 1$ as in Appendix B, so
  $\pi \leftarrow (\pi\, p_{\mathrm{emp}}^{\alpha})^{1/(1+\alpha)}
  e^{\eta_\pi g} / C$ with $\alpha = 1$ outside the ball and $0$ inside,
  then adds the constant $\epsilon$ of Section 3.5 to every weight.
- The Optora arm sets $\pi$ to the exact maximizer of
  $\mathbb E_\pi[\bar g]$ over the same ball, where $\bar g$ is a moving
  average of $g$. The maximizer is the gradient of
  `optora.KLAmbiguitySet.worst_case_expectation` with respect to the
  losses.

Appendix B estimates $p_{\mathrm{emp}}$ online by a moving average of the
minibatch label distributions with decay 0.999, which every robust method
uses. The class losses of step 7 are taken at the parameters before the SGD
step rather than after it, which saves a second forward pass.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

import optora
import torch
import torch.nn.functional as F
from torch import nn

from .data import IMAGE_SHAPE, NUM_CLASSES, Dataset, Split

ERM = "erm"
AGNOSTIC = "agnostic"
ADVSHIFT = "advshift"
OPTORA = "optora"
PADDING = 4
EVAL_BATCH_SIZE = 1000
CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)


@dataclass(frozen=True)
class Setting:
    r"""One training run.

    Attributes:
        method: `ERM`, `AGNOSTIC`, `ADVSHIFT` or `OPTORA`.
        seed: Seed of the initialization and of the sampling.
        radius: KL radius $r$ of AdvShift and of the Optora arm, else 0.
        step_size: Ascent step size of Agnostic and AdvShift, else 0.
        stabiliser: Constant $\epsilon$ of AdvShift, else 0.
    """

    method: str
    seed: int
    radius: float = 0.0
    step_size: float = 0.0
    stabiliser: float = 0.0

    @property
    def label(self) -> str:
        """Name of the method and its parameters, without the seed."""
        if self.method == ERM:
            return ERM
        if self.method == AGNOSTIC:
            return f"{AGNOSTIC}_{self.step_size:g}"
        if self.method == OPTORA:
            return f"{OPTORA}_{self.radius:g}"
        return f"{ADVSHIFT}_{self.radius:g}_{self.step_size:g}_{self.stabiliser:g}"

    @property
    def filename(self) -> str:
        """Name of the file a finished run is saved in."""
        return f"{self.label}_seed{self.seed}.json"


@dataclass(frozen=True)
class Training:
    """Optimization settings shared by every method.

    Attributes:
        epochs: Training epochs.
        batch_size: Examples per SGD step.
        learning_rate: Initial learning rate of the cosine schedule.
        momentum: SGD momentum.
        weight_decay: SGD weight decay on every parameter.
        widths: Channels of the four stages of the ResNet-18.
        loss_clip: Largest per-example loss the class weights see.
        ema_decay: Decay of the moving averages.
        eval_interval: Epochs between evaluations.
        precision: `"bfloat16"` or `"float32"`.
    """

    epochs: int
    batch_size: int
    learning_rate: float
    momentum: float
    weight_decay: float
    widths: tuple[int, ...]
    loss_clip: float
    ema_decay: float
    eval_interval: int
    precision: str


@dataclass(frozen=True)
class Run:
    """Result of one training run.

    Attributes:
        setting: The run.
        epochs: Epochs after which the model was evaluated, the last one
            included.
        train_error: Error of each class on the training split, without
            augmentation, after each entry of `epochs`, shape `(E, 100)`.
        evaluation_error: Error of each class on the evaluation split,
            shape `(E, 100)`.
        train_distribution: Label distribution of the training split.
        evaluation_distribution: Label distribution of the evaluation split.
        weights: Class weights after the last step, shape `(100,)`. ERM
            keeps the label distribution of the training split.
        seconds_per_epoch: Wall-clock training time per epoch, evaluation
            excluded.
    """

    setting: Setting
    epochs: tuple[int, ...]
    train_error: torch.Tensor
    evaluation_error: torch.Tensor
    train_distribution: torch.Tensor
    evaluation_distribution: torch.Tensor
    weights: torch.Tensor
    seconds_per_epoch: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable form of the run."""
        return {
            "method": self.setting.method,
            "seed": self.setting.seed,
            "radius": self.setting.radius,
            "step_size": self.setting.step_size,
            "stabiliser": self.setting.stabiliser,
            "epochs": list(self.epochs),
            "train_error": self.train_error.tolist(),
            "evaluation_error": self.evaluation_error.tolist(),
            "train_distribution": self.train_distribution.tolist(),
            "evaluation_distribution": self.evaluation_distribution.tolist(),
            "weights": self.weights.tolist(),
            "seconds_per_epoch": self.seconds_per_epoch,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Run:
        """Rebuild a run from the output of `to_dict`."""
        setting = Setting(
            data["method"],
            data["seed"],
            data["radius"],
            data["step_size"],
            data["stabiliser"],
        )
        tensor = {
            name: torch.tensor(data[name], dtype=torch.float64)
            for name in (
                "train_error",
                "evaluation_error",
                "train_distribution",
                "evaluation_distribution",
                "weights",
            )
        }
        return cls(
            setting=setting,
            epochs=tuple(data["epochs"]),
            seconds_per_epoch=data["seconds_per_epoch"],
            **tensor,
        )


class _Block(nn.Module):
    """Basic residual block of two 3 by 3 convolutions (He et al. 2016)."""

    def __init__(self, inputs: int, outputs: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or inputs != outputs:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class ResNet18(nn.Module):
    """ResNet-18 for 32 by 32 images, with a 3 by 3 stem and no max pooling.

    Four stages of two basic blocks each, the last three halving the
    resolution, then global average pooling and a linear classifier. The
    widths `(64, 128, 256, 512)` give the usual CIFAR ResNet-18.

    Args:
        widths: Channels of the four stages.
        num_classes: Outputs of the classifier.
    """

    def __init__(self, widths: tuple[int, ...], num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(IMAGE_SHAPE[0], widths[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(),
        )
        blocks: list[nn.Module] = []
        channels = widths[0]
        for stage, width in enumerate(widths):
            for index in range(2):
                stride = 2 if stage > 0 and index == 0 else 1
                blocks.append(_Block(channels, width, stride))
                channels = width
        self.blocks = nn.Sequential(*blocks)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.blocks(self.stem(x))
        logits: torch.Tensor = self.classifier(
            torch.flatten(F.adaptive_avg_pool2d(features, 1), 1)
        )
        return logits


class Inputs:
    """Normalization, autocast type and memory format on one device.

    Args:
        precision: `"bfloat16"` for bfloat16 autocast in channels-last
            memory format, or `"float32"`.
        device: Device of the model.
    """

    def __init__(self, precision: str, device: torch.device) -> None:
        self.device = device
        bfloat16 = precision == "bfloat16"
        self.autocast = torch.bfloat16 if bfloat16 else None
        self.memory_format = (
            torch.channels_last if bfloat16 else torch.contiguous_format
        )
        self.mean = torch.tensor(CIFAR100_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR100_STD, device=device).view(1, 3, 1, 1)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Scale `uint8` images to `[0, 1]` and standardize each channel."""
        scaled = (images.float() / 255.0 - self.mean) / self.std
        return scaled.contiguous(memory_format=self.memory_format)

    def context(self) -> contextlib.AbstractContextManager[Any]:
        """Return the autocast context of a forward pass."""
        if self.autocast is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.autocast)


def augment(
    images: torch.Tensor, shifts: torch.Tensor, flips: torch.Tensor
) -> torch.Tensor:
    """Crop each zero-padded image at its own offset and mirror some of them.

    This is the standard CIFAR augmentation, a random 32 by 32 crop of the
    image padded by 4 pixels and a horizontal flip with probability one
    half, done as one gather on the device of the images.

    Args:
        images: Images of shape `(b, c, h, w)`.
        shifts: Row and column offset of each crop in `[0, 2 * PADDING]`,
            shape `(b, 2)`.
        flips: Whether to mirror each image, shape `(b,)`.

    Returns:
        The augmented images, of the shape and dtype of `images`.
    """
    batch, _, height, width = images.shape
    padded = F.pad(images, (PADDING, PADDING, PADDING, PADDING))
    rows = shifts[:, :1] + torch.arange(height, device=images.device)
    columns = torch.arange(width, device=images.device)
    columns = torch.where(flips[:, None], width - 1 - columns, columns)
    columns = shifts[:, 1:] + columns
    index = torch.arange(batch, device=images.device)[:, None, None]
    cropped = padded[index, :, rows[:, :, None], columns[:, None, :]]
    return cropped.permute(0, 3, 1, 2)


def class_mean(
    values: torch.Tensor, labels: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    r"""Return $\frac1b \sum_j \mathbb 1\{y_j = k\}\, v_j / s(k)$ for every class $k$.

    With `scale` the label distribution this is an unbiased estimate of the
    mean of `values` in each class. A one-hot product keeps the sum
    deterministic on the GPU.

    Args:
        values: Value of each example, shape `(b,)`.
        labels: Class of each example, shape `(b,)`.
        scale: Positive divisor of each class, shape `(L,)`.

    Returns:
        Tensor of shape `(L,)` in the dtype of `values`.
    """
    one_hot = F.one_hot(labels, scale.shape[-1]).to(values.dtype)
    return (values @ one_hot) / (labels.shape[0] * scale.to(values.dtype))


class ClassWeights(Protocol):
    """Rule that sets the class weights $\\pi$ of the importance-weighted loss."""

    def weights(self, label_distribution: torch.Tensor) -> torch.Tensor:
        """Return the current class weights, shape `(L,)`."""
        ...

    def update(self, estimate: torch.Tensor, label_distribution: torch.Tensor) -> None:
        """Move the weights after seeing the class-loss estimate `estimate`."""
        ...


class EmpiricalWeights:
    """ERM, whose class weights are the label distribution itself."""

    def weights(self, label_distribution: torch.Tensor) -> torch.Tensor:
        """Return `label_distribution`, so every importance weight is one."""
        return label_distribution

    def update(self, estimate: torch.Tensor, label_distribution: torch.Tensor) -> None:
        """Leave the weights unchanged."""


class AgnosticWeights:
    """Exponentiated-gradient ascent with no constraint, by `optora.OnlineGroupDRO`.

    Args:
        step_size: Ascent step size.
        num_classes: Number of classes.
        device: Device of the weights.
    """

    def __init__(
        self, step_size: float, num_classes: int, device: torch.device
    ) -> None:
        uniform = torch.full((num_classes,), 1.0 / num_classes, device=device)
        self.adversary = optora.OnlineGroupDRO(uniform, step_size=step_size)

    def weights(self, label_distribution: torch.Tensor) -> torch.Tensor:
        """Return the weights of the ascent, which ignore the label distribution."""
        return self.adversary.weights

    def update(self, estimate: torch.Tensor, label_distribution: torch.Tensor) -> None:
        """Take one ascent step on the class losses."""
        self.adversary.step(estimate)


class AdvShiftWeights:
    r"""Proximal mirror ascent within a KL ball, Algorithm 1 steps 6 to 8.

    Args:
        radius: KL radius $r$.
        step_size: Step size $\eta_\pi$.
        stabiliser: Constant $\epsilon$ added to every weight after each
            step, before the weights are normalized again.
        num_classes: Number of classes.
        device: Device of the weights.
    """

    def __init__(
        self,
        radius: float,
        step_size: float,
        stabiliser: float,
        num_classes: int,
        device: torch.device,
    ) -> None:
        self.radius = radius
        self.step_size = step_size
        self.stabiliser = stabiliser
        self.divergence = optora.KLDivergence()
        self.current = torch.full(
            (num_classes,), 1.0 / num_classes, dtype=torch.float64, device=device
        )

    def weights(self, label_distribution: torch.Tensor) -> torch.Tensor:
        """Return the current weights."""
        return self.current.to(label_distribution.dtype)

    def update(self, estimate: torch.Tensor, label_distribution: torch.Tensor) -> None:
        r"""Take the step of Lemma 2, with $\alpha = 2\gamma_c\lambda = 1$ outside."""
        nominal = label_distribution.to(self.current.dtype)
        outside = self.divergence(self.current, nominal) > self.radius
        alpha = outside.to(self.current.dtype)
        logits = (torch.log(self.current) + alpha * torch.log(nominal)) / (
            1.0 + alpha
        ) + self.step_size * estimate.to(self.current.dtype)
        weights = torch.softmax(logits, dim=-1)
        size = weights.shape[-1]
        self.current = (weights + self.stabiliser) / (1.0 + size * self.stabiliser)


class WorstCaseWeights:
    r"""Exact worst case of the KL ball for a moving average of the class losses.

    The worst case is solved in float32, the precision of the losses, which
    keeps the solve of every step cheap.

    Args:
        radius: KL radius $r$.
        decay: Decay of the moving average of the class-loss estimates.
        num_classes: Number of classes.
        device: Device of the weights.
    """

    def __init__(
        self, radius: float, decay: float, num_classes: int, device: torch.device
    ) -> None:
        self.radius = radius
        self.decay = decay
        self.risk = torch.zeros(num_classes, device=device)

    def weights(self, label_distribution: torch.Tensor) -> torch.Tensor:
        """Return the maximizer of the expected class risk over the KL ball."""
        nominal = label_distribution.to(self.risk.dtype)
        return worst_case_distribution(self.risk, nominal, self.radius).to(
            label_distribution.dtype
        )

    def update(self, estimate: torch.Tensor, label_distribution: torch.Tensor) -> None:
        """Fold the class-loss estimate into the moving average."""
        self.risk = self.decay * self.risk + (1.0 - self.decay) * estimate.to(
            self.risk.dtype
        )


def worst_case_distribution(
    loss: torch.Tensor, nominal: torch.Tensor, radius: float | torch.Tensor
) -> torch.Tensor:
    r"""Return the distribution that attains the KL worst case of `loss`.

    The worst case $\sup_q \mathbb E_q[\ell]$ over
    $D_{\mathrm{KL}}(q \,\|\, \mathrm{nominal}) \le r$ is linear in $\ell$
    for a fixed $q$, so by the envelope theorem its gradient with respect
    to $\ell$ is the maximizing $q$.

    Args:
        loss: Loss of each scenario, shape `(..., n)`.
        nominal: Reference distribution, shape `(n,)`.
        radius: KL radius, a float or a tensor broadcasting against the
            batch shape of `loss`.

    Returns:
        The maximizer, of the shape of `loss`.
    """
    with torch.enable_grad():
        free = loss.detach().clone().requires_grad_(True)
        value = optora.KLAmbiguitySet(nominal, radius).worst_case_expectation(free)
        (gradient,) = torch.autograd.grad(value.sum(), free)
    return gradient


def shifted_error(
    class_error: torch.Tensor, distribution: torch.Tensor, taus: torch.Tensor
) -> torch.Tensor:
    r"""Return the largest error over label distributions within KL threshold tau.

    This is the evaluation of Section 4.1. For each threshold $\tau$ it is
    $\max_q \sum_k q_k e_k$ over $D_{\mathrm{KL}}(q \,\|\, p) \le \tau$,
    where $e$ is the error of each class and $p$ the label distribution of
    the split, so $\tau = 0$ gives the error on the split and a threshold
    above $\log(1 / p_{\min})$ the error of the worst class.

    Args:
        class_error: Error of each class, shape `(..., L)`.
        distribution: Label distribution of the split, shape `(L,)`.
        taus: Thresholds, shape `(T,)`.

    Returns:
        Tensor of shape `(..., T)`.
    """
    ambiguity_set = optora.KLAmbiguitySet(distribution, radius=taus)
    expanded = class_error.unsqueeze(-2).expand(
        *class_error.shape[:-1], taus.shape[0], class_error.shape[-1]
    )
    return ambiguity_set.worst_case_expectation(expanded)


def log_ratio(distribution: torch.Tensor) -> float:
    r"""Return $(\log p_a - \log p_c) / (\log p_b - \log p_c)$ of Appendix D."""
    logs = torch.log(distribution.double())
    return float((logs[0] - logs[2]) / (logs[1] - logs[2]))


def build_weights(
    setting: Setting, ema_decay: float, num_classes: int, device: torch.device
) -> ClassWeights:
    """Return the class-weight rule of `setting`."""
    if setting.method == AGNOSTIC:
        return AgnosticWeights(setting.step_size, num_classes, device)
    if setting.method == ADVSHIFT:
        return AdvShiftWeights(
            setting.radius, setting.step_size, setting.stabiliser, num_classes, device
        )
    if setting.method == OPTORA:
        return WorstCaseWeights(setting.radius, ema_decay, num_classes, device)
    return EmpiricalWeights()


def class_error(
    model: nn.Module, split: Split, inputs: Inputs, num_classes: int = NUM_CLASSES
) -> torch.Tensor:
    """Return the error of each class of `split`, without augmentation, float64."""
    device = inputs.device
    wrong = torch.zeros(num_classes, dtype=torch.float64, device=device)
    for start in range(0, len(split), EVAL_BATCH_SIZE):
        images = split.images[start : start + EVAL_BATCH_SIZE].to(device)
        labels = split.labels[start : start + EVAL_BATCH_SIZE].to(device)
        with torch.no_grad(), inputs.context():
            predictions = model(inputs(images)).argmax(dim=1)
        one_hot = F.one_hot(labels, num_classes).to(torch.float64)
        wrong += (predictions != labels).to(torch.float64) @ one_hot
    counts = torch.bincount(split.labels, minlength=num_classes).to(device)
    return (wrong / counts.clamp(min=1)).cpu()


class _Trainer:
    """Network, optimizer, class weights and label-distribution estimate of one run."""

    def __init__(
        self,
        setting: Setting,
        training: Training,
        train: Split,
        inputs: Inputs,
    ) -> None:
        self.training = training
        self.train = train
        self.inputs = inputs
        self.model = ResNet18(training.widths).to(inputs.device)
        self.model = self.model.to(memory_format=inputs.memory_format)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=training.learning_rate,
            momentum=training.momentum,
            weight_decay=training.weight_decay,
        )
        steps = training.epochs * math.ceil(len(train) / training.batch_size)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=steps
        )
        self.erm = setting.method == ERM
        self.rule = build_weights(
            setting, training.ema_decay, NUM_CLASSES, inputs.device
        )
        self.label_distribution = torch.full(
            (NUM_CLASSES,), 1.0 / NUM_CLASSES, device=inputs.device
        )

    def step(
        self, index: torch.Tensor, shifts: torch.Tensor, flips: torch.Tensor
    ) -> None:
        """Take one SGD step on the training examples `index`, then move the weights."""
        labels = self.train.labels[index]
        images = augment(self.train.images[index], shifts, flips)
        with self.inputs.context():
            logits = self.model(self.inputs(images))
        losses = F.cross_entropy(logits.float(), labels, reduction="none")
        self.optimizer.zero_grad(set_to_none=True)
        if self.erm:
            torch.autograd.backward(losses.mean())
        else:
            decay = self.training.ema_decay
            batch = class_mean(
                torch.ones_like(losses),
                labels,
                torch.ones_like(self.label_distribution),
            )
            self.label_distribution = (
                decay * self.label_distribution + (1 - decay) * batch
            )
            weights = self.rule.weights(self.label_distribution)
            importance = (weights / self.label_distribution)[labels]
            torch.autograd.backward((importance * losses).mean())
        self.optimizer.step()
        self.schedule.step()
        if not self.erm:
            clipped = losses.detach().clamp(max=self.training.loss_clip)
            estimate = class_mean(clipped, labels, self.label_distribution)
            self.rule.update(estimate, self.label_distribution)

    def final_weights(self, data: Dataset) -> torch.Tensor:
        """Return the class weights after training, float64 on the CPU."""
        if self.erm:
            return data.train.label_distribution()
        return self.rule.weights(self.label_distribution).double().cpu()


def train(
    setting: Setting,
    data: Dataset,
    generator: torch.Generator,
    training: Training,
    device: torch.device,
) -> Run:
    """Train one network and evaluate it along the way and after the last epoch.

    Args:
        setting: The run.
        data: Training and evaluation splits on the CPU.
        generator: CPU generator of the sampling, seeded by the caller.
        training: Optimization settings.
        device: Device of the network and of the training images.

    Returns:
        The class errors along the way and the timing of the run.
    """
    inputs = Inputs(training.precision, device)
    trainer = _Trainer(setting, training, data.train.to(device), inputs)
    size = len(data.train)
    epochs: list[int] = []
    train_error: list[torch.Tensor] = []
    evaluation_error: list[torch.Tensor] = []
    elapsed = 0.0
    for epoch in range(1, training.epochs + 1):
        trainer.model.train()
        order = torch.randperm(size, generator=generator).to(device)
        shifts = torch.randint(2 * PADDING + 1, (size, 2), generator=generator)
        flips = torch.rand(size, generator=generator) < 0.5
        shifts, flips = shifts.to(device), flips.to(device)
        _synchronize(device)
        start = time.perf_counter()
        for batch in torch.split(
            torch.arange(size, device=device), training.batch_size
        ):
            trainer.step(order[batch], shifts[batch], flips[batch])
        _synchronize(device)
        elapsed += time.perf_counter() - start
        if epoch % training.eval_interval == 0 or epoch == training.epochs:
            trainer.model.eval()
            epochs.append(epoch)
            train_error.append(class_error(trainer.model, trainer.train, inputs))
            evaluation_error.append(class_error(trainer.model, data.evaluation, inputs))
    return Run(
        setting=setting,
        epochs=tuple(epochs),
        train_error=torch.stack(train_error),
        evaluation_error=torch.stack(evaluation_error),
        train_distribution=data.train.label_distribution(),
        evaluation_distribution=data.evaluation.label_distribution(),
        weights=trainer.final_weights(data),
        seconds_per_epoch=elapsed / training.epochs,
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

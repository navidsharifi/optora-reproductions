from __future__ import annotations

import math

import pytest
import torch
from optora.dro import project_ball, wasserstein_distance
from torch import nn

from ..attacks import (
    DISTRIBUTIONAL_L2,
    DISTRIBUTIONAL_LINF,
    POINTWISE_L2,
    POINTWISE_LINF,
    Attack,
    ThreatModel,
    authors_projection,
    w_fgsm,
    w_pgd,
)
from ..losses import LOSSES
from ..model import freeze

THREATS = [POINTWISE_LINF, POINTWISE_L2, DISTRIBUTIONAL_LINF, DISTRIBUTIONAL_L2]
EPS = 1e-8
EXACT_GUARD = 1e-30


def _network(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    network = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.Tanh(),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 10),
    ).to(torch.float64)
    return freeze(network)


def _data(n: int = 24, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Images labelled by the network itself, with three labels changed.

    The clean accuracy is then 21 / 24, so the attacks have correct images
    to break.
    """
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(n, 3, 4, 4, generator=generator, dtype=torch.float64)
    with torch.no_grad():
        labels = _network()(inputs).argmax(1)
    labels[:3] = (labels[:3] + 1) % 10
    return inputs, labels


class _AuthorsAttacker:
    """`Attacker` of the authors' `attacker.py` (commit 1cf1c4c), on one device.

    The structure, the operators and the order of the updates are copied;
    only the CPU round trips and the data loaders are dropped. The guard of
    the norms in `adv_dir` is a parameter, `EPS` in the authors' code.
    `optora.dro.steepest_ascent` computes the direction of Eq. (11) without
    a guard, so the two differ for gradients with a norm near `EPS`, and the
    attack is compared with a guard of `EXACT_GUARD`, which only keeps a
    zero gradient at zero.
    """

    def __init__(
        self,
        q: int,
        s: int,
        delta: float,
        ratio: float,
        itr: int,
        guard: float = EPS,
    ) -> None:
        self.q, self.s, self.delta, self.itr = q, s, delta, itr
        self.step_size = ratio * delta / itr
        self.guard = guard

    def data_dist(self, first: torch.Tensor | int, second: torch.Tensor) -> float:
        r = float("inf") if self.s == 1 else 2
        p = float("inf") if self.q == 1 else 2
        norm = (first - second).norm(p=r, dim=(1, 2, 3))
        return float(norm.pow(p).mean().pow(1 / p).item())

    def proj(self, x_cur: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if self.q == 1:
            if self.s == 1:
                return x + (x_cur - x).clamp(-self.delta, self.delta)
            lengths: torch.Tensor = (x_cur - x).norm(p=2, dim=(1, 2, 3))
            return x + (x_cur - x) * self.delta / (lengths + EPS).reshape(-1, 1, 1, 1)
        dist = self.data_dist(x_cur, x)
        r = min(1.0, self.delta / (dist + EPS))
        img_dist: torch.Tensor = (
            (x_cur - x).norm(p=float("inf"), dim=(1, 2, 3)).reshape(-1, 1, 1, 1)
        )
        if self.s == 1:
            return x + (x_cur - x).clamp(-r * img_dist, r * img_dist)
        return x + (x_cur - x) * r

    def adv_dir(self, grad: torch.Tensor) -> torch.Tensor:
        grad_norm: torch.Tensor = grad.norm(p=self.s, dim=(1, 2, 3)).reshape(
            (-1, 1, 1, 1)
        )
        direction = (
            torch.sign(grad)
            * torch.abs(grad).pow(self.s - 1)
            * (grad_norm + self.guard).pow(self.q - self.s)
        )
        if self.q == 1:
            return direction
        return direction / (self.data_dist(0, direction) + self.guard)

    def attack(
        self, network: nn.Module, x: torch.Tensor, y: torch.Tensor, loss: str
    ) -> tuple[list[float], list[float]]:
        loss_fn = LOSSES[loss]
        x_cur = x.clone()
        accuracies, losses = [], []
        for _ in range(self.itr):
            point = x_cur.clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(loss_fn(network(point), y).sum(), point)
            x_cur = x_cur + self.step_size * self.adv_dir(grad)
            x_cur = self.proj(x_cur, x).clamp(0, 1)
            with torch.no_grad():
                logits = network(x_cur)
            accuracies.append(float((logits.argmax(1) == y).double().mean()))
            losses.append(float(loss_fn(logits, y).mean()))
        return accuracies, losses


def _authors_q_s(threat: ThreatModel) -> tuple[int, int]:
    return (1 if threat.order == math.inf else 2), (
        1 if threat.ground == math.inf else 2
    )


def test_threat_model_names() -> None:
    assert [threat.name for threat in THREATS] == [
        "winf_linf",
        "winf_l2",
        "w2_linf",
        "w2_l2",
    ]
    with pytest.raises(ValueError, match="2 or math.inf"):
        ThreatModel(1.0, 2.0)


def test_attack_radius_and_key_follow_the_authors_budgets() -> None:
    attack = Attack(POINTWISE_LINF, "ce", 8)

    assert attack.radius == 8 / 510
    assert attack.radius == pytest.approx(4 / 255)
    assert Attack(DISTRIBUTIONAL_L2, "redlr", 16).radius == 0.5
    assert attack.key == "winf_linf_ce_8"


def test_attack_rejects_an_unknown_loss_or_a_nonpositive_budget() -> None:
    with pytest.raises(ValueError, match="loss"):
        Attack(POINTWISE_LINF, "hinge", 4)
    with pytest.raises(ValueError, match="dt"):
        Attack(POINTWISE_LINF, "ce", 0)


def test_pointwise_l2_projection_moves_every_point_onto_the_sphere() -> None:
    inputs = torch.zeros(2, 1, 1, 2, dtype=torch.float64)
    points = torch.tensor([[0.03, 0.04], [3.0, 4.0]], dtype=torch.float64).reshape(
        2, 1, 1, 2
    )

    projected = authors_projection(points, inputs, 1.0, POINTWISE_L2)

    lengths = projected.flatten(1).norm(dim=1)
    torch.testing.assert_close(lengths, torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize("threat", THREATS)
def test_projection_is_the_authors_proj(threat: ThreatModel) -> None:
    inputs, _ = _data()
    points = inputs + 0.3 * torch.randn_like(inputs)
    q, s = _authors_q_s(threat)

    torch.testing.assert_close(
        authors_projection(points, inputs, 0.1, threat),
        _AuthorsAttacker(q, s, 0.1, 1.0, 1).proj(points, inputs),
    )


@pytest.mark.parametrize("threat", [POINTWISE_LINF, DISTRIBUTIONAL_L2])
def test_projection_is_optora_where_the_maps_agree(threat: ThreatModel) -> None:
    inputs, _ = _data()
    points = inputs + 0.3 * torch.randn_like(inputs)

    torch.testing.assert_close(
        authors_projection(points, inputs, 0.1, threat),
        project_ball(points, inputs, 0.1, threat.order, threat.ground),
    )


def test_distributional_linf_keeps_the_authors_map() -> None:
    inputs, _ = _data()
    points = inputs + 0.3 * torch.randn_like(inputs)
    threat = DISTRIBUTIONAL_LINF

    authors = authors_projection(points, inputs, 0.1, threat)
    exact = project_ball(points, inputs, 0.1, threat.order, threat.ground)

    assert not torch.allclose(authors, exact)
    for projected in (authors, exact):
        cost = wasserstein_distance(projected, inputs, threat.order, threat.ground)
        assert float(cost) <= 0.1 * (1 + 1e-12)
    assert float((exact - points).square().sum()) < float(
        (authors - points).square().sum()
    )


@pytest.mark.parametrize("threat", THREATS)
@pytest.mark.parametrize("loss", ["ce", "dlr", "redlr"])
def test_w_pgd_follows_the_authors_attack_step_by_step(
    threat: ThreatModel, loss: str
) -> None:
    network = _network()
    inputs, labels = _data()
    dt = 16 if threat.ground == math.inf else 8
    attack = Attack(threat, loss, dt)
    q, s = _authors_q_s(threat)

    trajectory = w_pgd(network, inputs, labels, attack, steps=6, batch_size=7)
    accuracies, losses = _AuthorsAttacker(
        q, s, attack.radius, 1.875, 6, EXACT_GUARD
    ).attack(network, inputs, labels, loss)

    torch.testing.assert_close(
        trajectory.accuracy, torch.tensor(accuracies, dtype=torch.float64)
    )
    torch.testing.assert_close(
        trajectory.loss.mean(1), torch.tensor(losses, dtype=torch.float64)
    )
    assert float(trajectory.accuracy.min()) == min(accuracies)
    assert int(trajectory.best_step) == accuracies.index(min(accuracies))


def test_w_fgsm_is_one_step_of_size_delta() -> None:
    network = _network()
    inputs, labels = _data()
    attack = Attack(DISTRIBUTIONAL_LINF, "redlr", 4)

    single = w_fgsm(network, inputs, labels, attack, batch_size=5)
    accuracies, losses = _AuthorsAttacker(2, 1, attack.radius, 1.0, 1).attack(
        network, inputs, labels, "redlr"
    )

    assert single.correct.shape == (1, labels.shape[0])
    assert float(single.accuracy[0]) == accuracies[0]
    assert float(single.loss.mean()) == pytest.approx(losses[0])


def test_clean_statistics_and_gradient_norms() -> None:
    network = _network()
    inputs, labels = _data()
    attack = Attack(POINTWISE_LINF, "ce", 4)

    trajectory = w_fgsm(network, inputs, labels, attack, batch_size=5)

    points = inputs.clone().requires_grad_(True)
    losses = LOSSES["ce"](network(points), labels)
    (gradient,) = torch.autograd.grad(losses.sum(), points)
    torch.testing.assert_close(trajectory.clean_loss, losses.detach())
    torch.testing.assert_close(
        trajectory.clean_correct, network(inputs).argmax(1) == labels
    )
    torch.testing.assert_close(
        trajectory.gradient_norm, gradient.flatten(1).abs().sum(1)
    )


@pytest.mark.parametrize("threat", THREATS)
def test_batch_size_does_not_change_the_attack(threat: ThreatModel) -> None:
    network = _network()
    inputs, labels = _data()
    attack = Attack(threat, "ce", 8)

    small = w_pgd(network, inputs, labels, attack, steps=4, batch_size=3)
    large = w_pgd(network, inputs, labels, attack, steps=4, batch_size=100)

    torch.testing.assert_close(small.correct, large.correct)
    torch.testing.assert_close(small.loss, large.loss)


def test_the_network_receives_no_gradient() -> None:
    network = _network()
    inputs, labels = _data()

    w_pgd(network, inputs, labels, Attack(POINTWISE_LINF, "dlr", 4), steps=2)

    assert all(parameter.grad is None for parameter in network.parameters())


def test_w_pgd_rejects_nonpositive_steps_or_batches() -> None:
    network = _network()
    inputs, labels = _data()
    attack = Attack(POINTWISE_LINF, "ce", 4)

    with pytest.raises(ValueError, match="positive"):
        w_pgd(network, inputs, labels, attack, steps=0)
    with pytest.raises(ValueError, match="positive"):
        w_pgd(network, inputs, labels, attack, batch_size=0)


def test_best_correct_is_the_first_step_of_smallest_accuracy() -> None:
    network = _network()
    inputs, labels = _data()

    trajectory = w_pgd(
        network, inputs, labels, Attack(DISTRIBUTIONAL_L2, "ce", 16), steps=5
    )

    accuracy = trajectory.correct.double().mean(1)
    first = int(torch.nonzero(accuracy == accuracy.min())[0])
    torch.testing.assert_close(trajectory.best_correct, trajectory.correct[first])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("threat", THREATS)
def test_cuda_matches_cpu(threat: ThreatModel) -> None:
    network = _network()
    inputs, labels = _data()
    attack = Attack(threat, "redlr", 8)

    on_cpu = w_pgd(network, inputs, labels, attack, steps=4)
    on_cuda = w_pgd(network.cuda(), inputs.cuda(), labels.cuda(), attack, steps=4).cpu()

    torch.testing.assert_close(on_cuda.correct, on_cpu.correct)
    torch.testing.assert_close(on_cuda.loss, on_cpu.loss)

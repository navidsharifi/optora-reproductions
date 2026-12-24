"""Tests of the network, the augmentation, the class weights and the evaluation."""

from __future__ import annotations

import math

import optora
import pytest
import torch
from torch import nn

from ..data import NUM_CLASSES, Dataset, Split, random_images
from ..model import (
    ADVSHIFT,
    AGNOSTIC,
    ERM,
    OPTORA,
    AdvShiftWeights,
    AgnosticWeights,
    EmpiricalWeights,
    Inputs,
    ResNet18,
    Run,
    Setting,
    Training,
    WorstCaseWeights,
    augment,
    build_weights,
    class_error,
    class_mean,
    log_ratio,
    shifted_error,
    train,
    worst_case_distribution,
)

CPU = torch.device("cpu")
TRAINING = Training(
    epochs=2,
    batch_size=50,
    learning_rate=0.1,
    momentum=0.9,
    weight_decay=5e-4,
    widths=(2, 2, 2, 2),
    loss_clip=2.0,
    ema_decay=0.999,
    eval_interval=1,
    precision="float32",
)


def _parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def test_resnet18_with_the_usual_widths_has_the_usual_size() -> None:
    assert _parameters(ResNet18((64, 128, 256, 512))) == 11_220_132


def test_thin_resnet18_has_under_a_million_parameters() -> None:
    assert _parameters(ResNet18((16, 32, 64, 128))) == 713_076


def test_resnet18_maps_images_to_class_scores() -> None:
    logits = ResNet18((2, 2, 2, 2))(torch.randn(3, 3, 32, 32))

    assert logits.shape == (3, NUM_CLASSES)


def _images() -> torch.Tensor:
    return torch.arange(2 * 3 * 32 * 32).reshape(2, 3, 32, 32).to(torch.uint8)


def test_augment_with_a_centred_crop_and_no_flip_is_the_identity() -> None:
    images = _images()
    shifts = torch.full((2, 2), 4)

    out = augment(images, shifts, torch.zeros(2, dtype=torch.bool))

    assert out.dtype == torch.uint8 and torch.equal(out, images)


def test_augment_flip_mirrors_the_columns() -> None:
    images = _images()
    shifts = torch.full((2, 2), 4)

    out = augment(images, shifts, torch.tensor([True, False]))

    assert torch.equal(out[0], images[0].flip(-1))
    assert torch.equal(out[1], images[1])


def test_augment_shift_moves_the_image_and_pads_with_zeros() -> None:
    images = _images()
    shifts = torch.tensor([[0, 8], [8, 0]])

    out = augment(images, shifts, torch.zeros(2, dtype=torch.bool))

    assert torch.equal(out[0, :, 4:, :28], images[0, :, :28, 4:])
    assert int(out[0, :, :4].abs().sum()) == 0
    assert torch.equal(out[1, :, :28, 4:], images[1, :, 4:, :28])


def test_class_mean_is_the_unbiased_class_estimate() -> None:
    values = torch.tensor([1.0, 3.0, 2.0, 6.0])
    labels = torch.tensor([0, 0, 1, 2])
    distribution = torch.tensor([0.5, 0.25, 0.25])

    estimate = class_mean(values, labels, distribution)

    assert torch.allclose(estimate, torch.tensor([2.0, 2.0, 6.0]))


def test_empirical_weights_give_every_example_weight_one() -> None:
    rule = EmpiricalWeights()
    distribution = torch.tensor([0.2, 0.8])

    rule.update(torch.ones(2), distribution)

    assert torch.equal(rule.weights(distribution), distribution)


def test_agnostic_weights_take_an_exponentiated_gradient_step() -> None:
    rule = AgnosticWeights(0.5, 3, CPU)
    estimate = torch.tensor([0.0, 1.0, 2.0])

    rule.update(estimate, torch.full((3,), 1 / 3))

    assert torch.allclose(
        rule.weights(torch.zeros(3)), torch.softmax(0.5 * estimate, 0)
    )


def test_advshift_inside_the_ball_is_the_agnostic_step() -> None:
    estimate = torch.tensor([0.3, 1.2, 0.1, 2.0])
    nominal = torch.full((4,), 0.25)
    advshift = AdvShiftWeights(10.0, 0.4, 0.0, 4, CPU)
    agnostic = AgnosticWeights(0.4, 4, CPU)

    for _ in range(3):
        advshift.update(estimate, nominal)
        agnostic.update(estimate, nominal)

    assert torch.allclose(
        advshift.weights(nominal), agnostic.weights(nominal), atol=1e-6
    )


def test_advshift_outside_the_ball_settles_on_the_tilt_of_lemma_2() -> None:
    estimate = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float64)
    nominal = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
    rule = AdvShiftWeights(1e-6, 0.3, 0.0, 4, CPU)

    for _ in range(80):
        rule.update(estimate, nominal)

    expected = nominal * torch.exp(2 * 0.3 * estimate)
    assert torch.allclose(rule.weights(nominal), expected / expected.sum())


def test_advshift_stabiliser_keeps_every_weight_above_its_floor() -> None:
    rule = AdvShiftWeights(100.0, 50.0, 1e-3, 5, CPU)
    estimate = torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0])

    for _ in range(10):
        rule.update(estimate, torch.full((5,), 0.2))

    weights = rule.weights(torch.full((5,), 0.2))
    assert float(weights.min()) >= 1e-3 / (1 + 5e-3) - 1e-12
    assert math.isclose(float(weights.sum()), 1.0, rel_tol=1e-6)


def test_worst_case_distribution_is_the_gibbs_tilt_on_the_radius() -> None:
    loss = torch.tensor([0.1, 0.4, 0.9, 1.6], dtype=torch.float64)
    nominal = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)

    q = worst_case_distribution(loss, nominal, 0.05)

    divergence = optora.KLDivergence()(q, nominal)
    rate = (torch.log(q / nominal) - torch.log(q[0] / nominal[0]))[1:]
    assert math.isclose(float(q.sum()), 1.0, rel_tol=1e-12)
    assert math.isclose(float(divergence), 0.05, rel_tol=1e-6)
    slopes = rate / (loss[1:] - loss[0])
    assert torch.allclose(slopes, slopes[0].expand(3))
    worst = optora.KLAmbiguitySet(nominal, 0.05).worst_case_expectation(loss)
    assert math.isclose(float(q @ loss), float(worst), rel_tol=1e-12)


def test_worst_case_weights_start_at_the_nominal_and_average_the_estimates() -> None:
    nominal = torch.tensor([0.5, 0.3, 0.2])
    rule = WorstCaseWeights(0.1, 0.5, 3, CPU)

    assert torch.allclose(rule.weights(nominal), nominal)
    rule.update(torch.tensor([2.0, 0.0, 4.0]), nominal)
    assert torch.allclose(rule.risk, torch.tensor([1.0, 0.0, 2.0]))
    assert float(rule.weights(nominal)[2]) > 0.2


def test_build_weights_follows_the_method() -> None:
    assert isinstance(build_weights(Setting(ERM, 0), 0.9, 3, CPU), EmpiricalWeights)
    assert isinstance(
        build_weights(Setting(AGNOSTIC, 0, step_size=0.1), 0.9, 3, CPU), AgnosticWeights
    )
    assert isinstance(
        build_weights(Setting(ADVSHIFT, 0, 0.1, 0.1), 0.9, 3, CPU), AdvShiftWeights
    )
    assert isinstance(
        build_weights(Setting(OPTORA, 0, radius=0.1), 0.9, 3, CPU), WorstCaseWeights
    )


def test_shifted_error_spans_the_mean_and_the_worst_class() -> None:
    error = torch.tensor(
        [[0.1, 0.5, 0.3, 0.9], [0.2, 0.2, 0.2, 0.2]], dtype=torch.float64
    )
    distribution = torch.full((4,), 0.25, dtype=torch.float64)
    thresholds = torch.tensor([0.0, 0.1, 0.5, 2.0], dtype=torch.float64)

    curve = shifted_error(error, distribution, thresholds)

    assert curve.shape == (2, 4)
    assert math.isclose(float(curve[0, 0]), 0.45, rel_tol=1e-12)
    assert math.isclose(float(curve[0, -1]), 0.9, rel_tol=1e-12)
    assert bool((curve[0, 1:] >= curve[0, :-1]).all())
    assert torch.allclose(curve[1], torch.full((4,), 0.2, dtype=torch.float64))


def test_log_ratio_of_a_gibbs_distribution_is_the_loss_ratio() -> None:
    losses = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)

    gibbs = torch.softmax(0.37 * losses, dim=0)

    assert math.isclose(log_ratio(gibbs), 1.5, rel_tol=1e-12)


def test_setting_labels_are_distinct_for_distinct_parameters() -> None:
    settings = [
        Setting(ERM, 0),
        Setting(AGNOSTIC, 0, step_size=0.01),
        Setting(AGNOSTIC, 0, step_size=0.1),
        Setting(ADVSHIFT, 0, 0.1, 0.1, 0.0),
        Setting(ADVSHIFT, 0, 0.1, 0.1, 0.001),
        Setting(ADVSHIFT, 0, 0.3, 0.1, 0.0),
        Setting(OPTORA, 0, radius=0.1),
        Setting(OPTORA, 1, radius=0.1),
    ]

    assert len({setting.filename for setting in settings}) == len(settings)
    assert settings[6].label == settings[7].label == "optora_0.1"


def test_class_error_counts_the_wrong_predictions_of_each_class() -> None:
    class Constant(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            scores = torch.zeros(x.shape[0], NUM_CLASSES)
            scores[:, 7] = 1.0
            return scores

    split = Split(
        torch.zeros(4, 3, 32, 32, dtype=torch.uint8), torch.tensor([7, 7, 3, 9])
    )

    error = class_error(Constant(), split, Inputs("float32", CPU))

    assert error.dtype == torch.float64
    assert float(error[7]) == 0.0 and float(error[3]) == float(error[9]) == 1.0
    assert float(error[0]) == 0.0


def _data() -> Dataset:
    return Dataset(
        random_images(1, torch.Generator().manual_seed(0)),
        random_images(1, torch.Generator().manual_seed(1)),
    )


@pytest.mark.parametrize(
    "setting",
    [
        Setting(ERM, 0),
        Setting(AGNOSTIC, 0, step_size=0.1),
        Setting(ADVSHIFT, 0, 0.1, 0.1, 0.001),
        Setting(OPTORA, 0, radius=0.1),
    ],
)
def test_training_records_every_evaluation(setting: Setting) -> None:
    data = _data()

    run_ = train(setting, data, torch.Generator().manual_seed(0), TRAINING, CPU)

    assert run_.epochs == (1, 2)
    assert run_.train_error.shape == run_.evaluation_error.shape == (2, NUM_CLASSES)
    assert math.isclose(float(run_.weights.sum()), 1.0, rel_tol=1e-5)
    assert torch.allclose(run_.train_distribution, data.train.label_distribution())
    assert run_.seconds_per_epoch > 0.0


def test_training_is_reproducible_from_the_seed() -> None:
    setting = Setting(ADVSHIFT, 0, 0.1, 0.1, 0.0)
    runs = []
    for _ in range(2):
        torch.manual_seed(3)
        runs.append(
            train(setting, _data(), torch.Generator().manual_seed(4), TRAINING, CPU)
        )

    assert torch.equal(runs[0].evaluation_error, runs[1].evaluation_error)
    assert torch.equal(runs[0].weights, runs[1].weights)


def test_run_survives_a_round_trip_through_json() -> None:
    setting = Setting(ADVSHIFT, 2, 0.3, 0.1, 0.001)
    original = Run(
        setting,
        (10, 20),
        torch.rand(2, NUM_CLASSES, dtype=torch.float64),
        torch.rand(2, NUM_CLASSES, dtype=torch.float64),
        torch.full((NUM_CLASSES,), 0.01, dtype=torch.float64),
        torch.full((NUM_CLASSES,), 0.01, dtype=torch.float64),
        torch.softmax(torch.rand(NUM_CLASSES, dtype=torch.float64), 0),
        1.5,
    )

    copy = Run.from_dict(original.to_dict())

    assert copy.setting == setting and copy.epochs == (10, 20)
    assert torch.equal(copy.evaluation_error, original.evaluation_error)
    assert torch.equal(copy.weights, original.weights)
    assert copy.seconds_per_epoch == 1.5

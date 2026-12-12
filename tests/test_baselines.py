"""Tests for the linear connector of cases 3 and 4.

    python -m pytest tests/test_baselines.py -q
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from baselines.linear.connector import LinearConnector                # noqa: E402
from baselines.linear.store import (                                  # noqa: E402
    linear_metrics, load, preserved_rng, run_dir,
)
from baselines.linear.train import train_connector                    # noqa: E402
from stitch.config import Config, ModelConfig                         # noqa: E402
from stitch.train import cached_step_inputs                           # noqa: E402


def case3_config() -> Config:
    cfg = Config(objective="case3")
    cfg.models.b = ModelConfig(name="b", label="B")
    cfg.activations.layers = ["A@add_12", "B@add_12"]
    cfg.train.device = "cpu"
    cfg.train.dtype = "float32"
    return cfg


# ----------------------------------------------------------------------
# the connector
# ----------------------------------------------------------------------

def test_the_connector_works_in_the_coders_units():
    torch.manual_seed(0)
    connector = LinearConnector(4, 3, scale_in=2.0, scale_out=4.0)
    activation = torch.randn(2, 5, 4)

    expected = connector.linear(activation * 2.0) / 4.0
    assert torch.allclose(connector(activation), expected, atol=1e-6)
    assert connector(activation).shape == (2, 5, 3)


def test_as_a_coder_it_gives_what_substitution_reads():
    """substitution_accuracy scales the input, takes the first output and unscales it."""
    torch.manual_seed(0)
    connector = LinearConnector(4, 3, scale_in=2.0, scale_out=4.0)
    raw = torch.randn(10, 4)

    output, latents = connector.as_coder()(raw * 2.0)
    assert torch.allclose(output / 4.0, connector(raw), atol=1e-6)
    assert latents.shape == (10, 0)


# ----------------------------------------------------------------------
# training and stopping
# ----------------------------------------------------------------------

def tiny_problem(seed=0):
    torch.manual_seed(seed)
    images, tokens, width, classes = 32, 5, 4, 3
    activations = torch.randn(images, tokens, width)
    b_logits = torch.randn(images, classes)
    labels = torch.randint(0, classes, (images,))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(activations, b_logits, labels),
        batch_size=4, shuffle=True, drop_last=True)

    head = torch.nn.Linear(width, classes).requires_grad_(False)

    def lower(activation):
        return head(activation.mean(dim=1))

    return loader, lower, tokens


def cross_entropy(logits, b_logits, labels):
    return torch.nn.functional.cross_entropy(logits, labels)


def test_training_stops_once_the_held_out_loss_settles_and_keeps_the_best(tmp_path):
    cfg = case3_config()
    cfg.train.tokens = 10_000
    cfg.train.eval_every = 2
    cfg.train.log_every = 1
    loader, lower, tokens = tiny_problem()
    connector = LinearConnector(4, 4, 1.0, 1.0)

    losses = iter([1.0, 0.5, 0.4999, 0.4998, 0.1])
    states = []

    def measure(current):
        states.append({key: value.clone() for key, value in current.state_dict().items()})
        return {"eval_task_loss": next(losses), "substituted_top1": 0.5,
                "agreement": 0.5, "plain_top1": 0.6}

    summary = train_connector(cfg, connector, loader, cached_step_inputs,
                              lambda activation: lower(connector(activation)),
                              cross_entropy, tokens, measure, tmp_path,
                              patience=2, tolerance=1e-3)

    assert summary["best_step"] == 4
    assert summary["steps"] == 8
    assert summary["stopped_early"] is True
    for key, value in connector.state_dict().items():
        assert torch.equal(value, states[1][key])
    assert (tmp_path / "metrics.jsonl").exists()


def test_without_settling_it_runs_the_whole_budget(tmp_path):
    cfg = case3_config()
    cfg.train.eval_every = 2
    loader, lower, tokens = tiny_problem()
    cfg.train.tokens = 6 * loader.batch_size * tokens
    connector = LinearConnector(4, 4, 1.0, 1.0)

    losses = iter([1.0, 0.5, 0.25])

    def measure(current):
        return {"eval_task_loss": next(losses), "substituted_top1": 0.5}

    summary = train_connector(cfg, connector, loader, cached_step_inputs,
                              lambda activation: lower(connector(activation)),
                              cross_entropy, tokens, measure, tmp_path,
                              patience=2, tolerance=1e-3)

    assert summary["steps"] == 6
    assert summary["best_step"] == 6
    assert summary["stopped_early"] is False


def test_training_lowers_the_task_loss(tmp_path):
    cfg = case3_config()
    cfg.train.lr = 1e-2
    cfg.train.eval_every = 50
    loader, lower, tokens = tiny_problem()
    cfg.train.tokens = 200 * loader.batch_size * tokens
    torch.manual_seed(0)
    connector = LinearConnector(4, 4, 1.0, 1.0)

    def loss_over_all():
        with torch.no_grad():
            return sum(float(cross_entropy(lower(connector(a)), b, y))
                       for a, b, y in loader) / len(loader)

    before = loss_over_all()
    train_connector(cfg, connector, loader, cached_step_inputs,
                    lambda activation: lower(connector(activation)),
                    cross_entropy, tokens,
                    lambda current: {"eval_task_loss": loss_over_all(),
                                     "substituted_top1": 0.5},
                    tmp_path, patience=2, tolerance=1e-3)
    assert loss_over_all() < before


# ----------------------------------------------------------------------
# where connectors are kept
# ----------------------------------------------------------------------

def test_every_coder_at_one_depth_shares_one_connector():
    cfg = case3_config()
    other = case3_config()
    other.train.seed = 3
    other.tag = "main4"
    other.coder.expansion = 32
    other.coder.sparsity.k_frac = 0.3
    assert run_dir(cfg) == run_dir(other)


@pytest.mark.parametrize("change", [
    lambda cfg: setattr(cfg.train, "lr", 5e-4),
    lambda cfg: setattr(cfg.train, "tokens", 50_000_000),
    lambda cfg: setattr(cfg.activations, "layers", ["A@add_20", "B@add_20"]),
    lambda cfg: setattr(cfg, "objective", "case4"),
])
def test_what_shapes_the_connector_gives_it_its_own(change):
    cfg = case3_config()
    other = case3_config()
    change(other)
    assert run_dir(cfg) != run_dir(other)


def test_the_folder_names_the_objective_and_the_cuts():
    assert run_dir(case3_config()).name.startswith("case3-add_12-add_12-")


def test_a_folder_without_its_weights_holds_no_connector(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"linear_top1": 0.7}))
    assert load(tmp_path) is None
    (tmp_path / "connector.pt").write_bytes(b"")
    assert load(tmp_path) == {"linear_top1": 0.7}


def test_the_ratio_is_the_coders_top1_over_the_connectors():
    reading = linear_metrics(0.6, {"linear_top1": 0.8})
    assert reading["linear_top1"] == 0.8
    assert reading["linear_ratio"] == pytest.approx(0.75)


def test_a_connector_at_zero_judges_nothing():
    with pytest.raises(ValueError):
        linear_metrics(0.6, {"linear_top1": 0.0})


def test_training_a_connector_leaves_the_runs_generators_alone():
    torch.manual_seed(5)
    random.seed(5)
    expected = (torch.rand(3), random.random())

    torch.manual_seed(5)
    random.seed(5)
    with preserved_rng():
        torch.rand(100)
        random.random()
    assert torch.equal(torch.rand(3), expected[0])
    assert random.random() == expected[1]
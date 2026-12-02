"""Tests for the training loop.

A fake activation source over a fixed low rank signal, so the whole file runs
on CPU in a few seconds with no backbone, no dataset and no GPU. Nothing here
uses a GPU and nothing here can: the loop's behaviour is about step counts,
ordering, checkpoints and logging, none of which depends on the device. The one
device-dependent path, half precision, is only enabled on CUDA and is therefore
inactive and untested here.

    python -m pytest tests/test_train.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from stitch.coder import DeadFeatureTracker, SparseCoder                # noqa: E402
from stitch.config import Config                                        # noqa: E402
from stitch.train import (                                              # noqa: E402
    build_optimizer, load_checkpoint, prune_checkpoints, resolve_layers,
    save_checkpoint, set_seed, train,
)

WIDTH = 8
TOKEN_BATCH = 16
KEY = "A@add_14"
TARGET_KEY = "A@add_16"


class FakeSource:
    """An endless stream of a fixed low rank signal.

    Low rank so a small dictionary can represent it, fixed so the loss falling
    means the loop works rather than that the data got easier.
    """

    def __init__(self, keys=(KEY,), width=WIDTH, seed=0):
        generator = torch.Generator().manual_seed(seed)
        basis = torch.randn(3, width, generator=generator)
        weights = torch.rand(512, 3, generator=generator)
        self.pool = weights @ basis
        self.keys = keys
        self.width = width
        self.position = 0

    def batches(self):
        while True:
            start = self.position % (self.pool.shape[0] - TOKEN_BATCH)
            self.position += TOKEN_BATCH
            chunk = self.pool[start:start + TOKEN_BATCH]
            yield {key: chunk.clone() for key in self.keys}

    def widths(self):
        return {key: self.width for key in self.keys}

    def scales(self):
        return {key: 1.0 for key in self.keys}


class FakeLogger:
    """Records what it was asked to log."""

    def __init__(self):
        self.calls: list[tuple[int, dict]] = []

    def log_metrics(self, metrics, step):
        self.calls.append((step, dict(metrics)))

    @property
    def steps(self):
        return [step for step, _ in self.calls]


@pytest.fixture
def cfg():
    c = Config()
    c.train.device = "cpu"
    c.train.dtype = "float32"
    c.train.token_batch = TOKEN_BATCH
    c.train.tokens = TOKEN_BATCH * 20
    c.train.lr = 1e-2
    c.train.log_every = 5
    c.train.eval_every = 10
    c.train.checkpoint_every = 10
    c.train.keep_checkpoints = 2
    c.coder.expansion = 4
    c.coder.sparsity.coeff = 1e-4
    c.coder.dead_features.track_window = 3
    c.activations.layers = [KEY]
    return c


@pytest.fixture
def pieces(cfg):
    set_seed(0)
    coder = SparseCoder(WIDTH, WIDTH, cfg.coder.expansion)
    tracker = DeadFeatureTracker(coder.d_latent, cfg.coder.dead_features.track_window)
    return coder, tracker


# ----------------------------------------------------------------------
# which layer is which
# ----------------------------------------------------------------------

def test_one_layer_is_read_and_reconstructed(cfg):
    assert resolve_layers(cfg) == (KEY, KEY)


def test_two_layers_are_read_then_reconstructed(cfg):
    """Order carries the meaning, so it is the first that is read."""
    cfg.activations.layers = [KEY, TARGET_KEY]
    assert resolve_layers(cfg) == (KEY, TARGET_KEY)


def test_three_layers_raise(cfg):
    cfg.activations.layers = [KEY, TARGET_KEY, "B@add_2"]
    with pytest.raises(ValueError, match="one or two"):
        resolve_layers(cfg)


# ----------------------------------------------------------------------
# the optimiser
# ----------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [("adam", torch.optim.Adam),
                                            ("AdamW", torch.optim.AdamW)])
def test_the_named_optimiser_is_built(cfg, pieces, name, expected):
    cfg.train.optimizer = name
    assert isinstance(build_optimizer(cfg, pieces[0]), expected)


def test_an_unknown_optimiser_raises(cfg, pieces):
    cfg.train.optimizer = "lbfgs"
    with pytest.raises(ValueError, match="train.optimizer"):
        build_optimizer(cfg, pieces[0])


# ----------------------------------------------------------------------
# the loop
# ----------------------------------------------------------------------

def test_it_runs_the_budget_and_no_more(cfg, pieces, tmp_path):
    """The stream is endless, so the budget is the only thing that stops it."""
    logger = FakeLogger()
    train(cfg, FakeSource(), *pieces, logger, tmp_path)

    assert max(logger.steps) == cfg.train.tokens // cfg.train.token_batch


def test_the_loss_falls(cfg, pieces, tmp_path):
    cfg.train.tokens = TOKEN_BATCH * 200
    logger = FakeLogger()
    final = train(cfg, FakeSource(), *pieces, logger, tmp_path)

    first = logger.calls[0][1]
    assert final["mse"] < first["mse"] * 0.5


def test_the_dictionary_stays_at_unit_length(cfg, pieces, tmp_path):
    """Renormalisation has to happen after every step, not once at the end."""
    coder, _ = pieces
    train(cfg, FakeSource(), *pieces, FakeLogger(), tmp_path)

    norms = coder.decoder_norms()
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_a_single_layer_reconstructs_itself(cfg, pieces, tmp_path):
    """Case one reads and reconstructs the same tensor, so the error can reach zero."""
    cfg.train.tokens = TOKEN_BATCH * 200
    final = train(cfg, FakeSource(), *pieces, FakeLogger(), tmp_path)
    assert final["explained_variance"] > 0.5


def test_two_layers_are_handled(cfg, pieces, tmp_path):
    cfg.activations.layers = [KEY, TARGET_KEY]
    final = train(cfg, FakeSource(keys=(KEY, TARGET_KEY)), *pieces,
                  FakeLogger(), tmp_path)
    assert "mse" in final


# ----------------------------------------------------------------------
# logging
# ----------------------------------------------------------------------

def test_metrics_are_logged_on_the_interval(cfg, pieces, tmp_path):
    logger = FakeLogger()
    train(cfg, FakeSource(), *pieces, logger, tmp_path)
    assert logger.steps == [5, 10, 15, 20]


def test_the_final_step_is_always_logged(cfg, pieces, tmp_path):
    """Otherwise a budget that is not a multiple of the interval loses its end."""
    cfg.train.tokens = TOKEN_BATCH * 7
    logger = FakeLogger()
    train(cfg, FakeSource(), *pieces, logger, tmp_path)
    assert logger.steps[-1] == 7


def test_tokens_and_dead_fraction_are_reported(cfg, pieces, tmp_path):
    logger = FakeLogger()
    train(cfg, FakeSource(), *pieces, logger, tmp_path)

    _, metrics = logger.calls[-1]
    assert metrics["tokens"] == cfg.train.tokens
    assert 0.0 <= metrics["dead_fraction"] <= 1.0


def test_the_gradient_norm_is_reported_when_clipping(cfg, pieces, tmp_path):
    cfg.train.grad_clip = 1.0
    logger = FakeLogger()
    train(cfg, FakeSource(), *pieces, logger, tmp_path)
    assert "grad_norm" in logger.calls[0][1]


def test_no_gradient_norm_when_clipping_is_off(cfg, pieces, tmp_path):
    cfg.train.grad_clip = None
    logger = FakeLogger()
    train(cfg, FakeSource(), *pieces, logger, tmp_path)
    assert "grad_norm" not in logger.calls[0][1]


def test_the_evaluation_hook_runs_on_its_own_interval(cfg, pieces, tmp_path):
    seen = []

    def evaluate(coder, step):
        seen.append(step)
        return {"gate": 1.0}

    train(cfg, FakeSource(), *pieces, FakeLogger(), tmp_path, evaluate=evaluate)
    assert seen == [10, 20]


# ----------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------

def test_a_checkpoint_is_written_on_the_interval(cfg, pieces, tmp_path):
    train(cfg, FakeSource(), *pieces, FakeLogger(), tmp_path)
    assert (tmp_path / "checkpoints" / "step_000000020.pt").exists()


def test_only_the_newest_are_kept(cfg, pieces, tmp_path):
    """A coder at the real width is a few hundred megabytes."""
    cfg.train.tokens = TOKEN_BATCH * 50
    cfg.train.checkpoint_every = 10
    cfg.train.keep_checkpoints = 2

    train(cfg, FakeSource(), *pieces, FakeLogger(), tmp_path)
    assert len(list((tmp_path / "checkpoints").glob("step_*.pt"))) == 2


def test_keeping_everything_keeps_everything(cfg, pieces, tmp_path):
    cfg.train.keep_checkpoints = 0
    train(cfg, FakeSource(), *pieces, FakeLogger(), tmp_path)
    assert len(list((tmp_path / "checkpoints").glob("step_*.pt"))) >= 2


def test_pruning_returns_what_survived(tmp_path):
    for step in range(5):
        (tmp_path / f"step_{step:09d}.pt").write_text("x")
    survivors = prune_checkpoints(tmp_path, keep=2)
    assert [path.name for path in survivors] == ["step_000000003.pt", "step_000000004.pt"]


def test_a_checkpoint_carries_everything_needed_to_continue(cfg, pieces, tmp_path):
    coder, tracker = pieces
    optimiser = build_optimizer(cfg, coder)
    path = tmp_path / "one.pt"

    save_checkpoint(path, 42, 4200, coder, tracker, optimiser, {KEY: 2.5})
    state = torch.load(path, map_location="cpu", weights_only=False)

    assert set(state) == {"step", "tokens", "coder", "tracker", "optimizer", "scales"}
    assert state["step"] == 42 and state["tokens"] == 4200
    assert state["scales"] == {KEY: 2.5}


def test_a_resumed_run_continues_rather_than_restarting(cfg, pieces, tmp_path):
    """A resumed run is the same run, so the step count carries over."""
    logger = FakeLogger()
    train(cfg, FakeSource(), *pieces, logger, tmp_path)

    checkpoint = sorted((tmp_path / "checkpoints").glob("step_*.pt"))[-1]

    cfg.train.tokens = TOKEN_BATCH * 30
    second = FakeLogger()
    train(cfg, FakeSource(), *pieces, second, tmp_path, resume=checkpoint)

    assert min(second.steps) > 20
    assert max(second.steps) == 30


def test_resuming_restores_the_weights(cfg, pieces, tmp_path):
    coder, tracker = pieces
    train(cfg, FakeSource(), coder, tracker, FakeLogger(), tmp_path)
    trained = coder.decoder.weight.clone()

    fresh = SparseCoder(WIDTH, WIDTH, cfg.coder.expansion)
    fresh_tracker = DeadFeatureTracker(fresh.d_latent, 3)
    optimiser = build_optimizer(cfg, fresh)
    assert not torch.allclose(fresh.decoder.weight, trained)

    checkpoint = sorted((tmp_path / "checkpoints").glob("step_*.pt"))[-1]
    step, tokens = load_checkpoint(checkpoint, fresh, fresh_tracker, optimiser)

    assert torch.allclose(fresh.decoder.weight, trained)
    assert step == 20 and tokens == cfg.train.tokens


def test_the_dead_feature_count_survives_the_round_trip(cfg, pieces, tmp_path):
    coder, tracker = pieces
    train(cfg, FakeSource(), coder, tracker, FakeLogger(), tmp_path)

    fresh = SparseCoder(WIDTH, WIDTH, cfg.coder.expansion)
    fresh_tracker = DeadFeatureTracker(fresh.d_latent, 3)
    checkpoint = sorted((tmp_path / "checkpoints").glob("step_*.pt"))[-1]
    load_checkpoint(checkpoint, fresh, fresh_tracker, build_optimizer(cfg, fresh))

    assert torch.equal(fresh_tracker.steps_since_fired, tracker.steps_since_fired)


# ----------------------------------------------------------------------
# shutdown
# ----------------------------------------------------------------------

def test_the_stream_is_closed_when_a_step_fails(cfg, pieces, tmp_path):
    """A loader with workers holds processes open, crash or no crash."""
    closed = []

    class ClosingSource(FakeSource):
        def batches(self):
            try:
                yield from super().batches()
            finally:
                closed.append(True)

    def explode(coder, step):
        raise RuntimeError("deliberate failure")

    with pytest.raises(RuntimeError, match="deliberate"):
        train(cfg, ClosingSource(), *pieces, FakeLogger(), tmp_path, evaluate=explode)

    assert closed == [True]


# ----------------------------------------------------------------------
# seeding
# ----------------------------------------------------------------------

def test_the_same_seed_trains_the_same_coder(cfg, tmp_path):
    """The comparison is read against the spread between seeds, so seeds must bite."""
    results = []
    for _ in range(2):
        set_seed(3)
        coder = SparseCoder(WIDTH, WIDTH, cfg.coder.expansion)
        tracker = DeadFeatureTracker(coder.d_latent, 3)
        train(cfg, FakeSource(), coder, tracker, FakeLogger(), tmp_path)
        results.append(coder.decoder.weight.clone())

    assert torch.equal(results[0], results[1])


def test_a_different_seed_trains_a_different_coder(cfg, tmp_path):
    results = []
    for seed in (3, 4):
        set_seed(seed)
        coder = SparseCoder(WIDTH, WIDTH, cfg.coder.expansion)
        tracker = DeadFeatureTracker(coder.d_latent, 3)
        train(cfg, FakeSource(), coder, tracker, FakeLogger(), tmp_path)
        results.append(coder.decoder.weight.clone())

    assert not torch.equal(results[0], results[1])


# ----------------------------------------------------------------------
# cases 3 and 4: whole images, a loss at B's output
#
# Toy halves: A's upper half turns a 32 by 32 image into 16 tokens, B's lower
# half averages its tokens into class scores, and B in full is a separate small
# model, so its output is a real target the coder has to match through B.
# ----------------------------------------------------------------------

from torch import nn                                                  # noqa: E402
from torch.utils.data import TensorDataset                            # noqa: E402

from stitch.activations import (                                      # noqa: E402
    CachedImages, build_image_cache, cache_settings,
)
from stitch.config import ModelConfig                                 # noqa: E402
from stitch.data import build_loader                                  # noqa: E402
from stitch.train import (                                            # noqa: E402
    CoderConnector, cached_step_inputs, image_step_inputs, soft_cross_entropy,
    train_images,
)

CHANNELS = 4
CLASSES = 6
IMAGES = 24
PER_STEP = 4
TOKENS_PER_IMAGE = 16


class Upper(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, CHANNELS, kernel_size=8, stride=8)

    def forward(self, images):
        return self.proj(images).flatten(2).transpose(1, 2)


class Lower(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(CHANNELS, CLASSES)

    def forward(self, tokens):
        return self.head(tokens.mean(dim=1))


def b_distribution(logits, b_logits, labels):
    return soft_cross_entropy(logits, torch.softmax(b_logits, dim=-1))


def image_cfg() -> Config:
    c = Config(objective="case3")
    c.models.b = ModelConfig(label="B")
    c.activations.layers = ["A@add_12", "B@add_12"]
    c.activations.cache_dtype = "float32"
    c.train.device = "cpu"
    c.train.dtype = "float32"
    c.train.token_batch = PER_STEP * TOKENS_PER_IMAGE
    c.train.tokens = PER_STEP * TOKENS_PER_IMAGE * 12
    c.train.lr = 1e-2
    c.train.log_every = 1
    c.train.eval_every = 1000
    c.train.checkpoint_every = 1000
    c.coder.dead_features.aux_loss_coeff = 0.03125
    c.coder.dead_features.track_window = 2
    c.dataset.num_workers = 0
    c.dataset.pin_memory = False
    return c


@pytest.fixture
def through_b():
    torch.manual_seed(5)
    halves = (Upper().eval(), Lower().eval(),
              nn.Sequential(Upper(), Lower()).eval())
    for module in halves:
        module.requires_grad_(False)
    split = TensorDataset(torch.rand(IMAGES, 3, 32, 32), torch.arange(IMAGES) % CLASSES)
    return halves, split


def fresh_coder():
    torch.manual_seed(6)
    coder = SparseCoder(CHANNELS, CHANNELS, 4, sparsity="topk", k=2)
    return coder, DeadFeatureTracker(coder.d_latent, 2)


def forwards(upper, lower, connector):
    """From the cache, connector then B's lower half; from images, A's upper half first.

    The second is what the model merged by ``stitch`` computes, written out.
    """
    return (lambda activation: lower(connector(activation)),
            lambda images: lower(connector(upper(images))))


def train_through_b(tmp_path, through_b, cached: bool):
    (upper, lower, full_b), split = through_b
    cfg = image_cfg()
    coder, tracker = fresh_coder()
    connector = CoderConnector(coder, 2.0, 2.0)
    from_cache, from_images = forwards(upper, lower, connector)
    if cached:
        path = build_image_cache(tmp_path / "cache",
                                 cache_settings(cfg, "add_12", {"crop_pct": 0.9}),
                                 upper, full_b, build_loader(cfg, split, 5, shuffle=False), "cpu")
        dataset, step_inputs, forward = CachedImages(path), cached_step_inputs, from_cache
    else:
        dataset, step_inputs, forward = split, image_step_inputs(full_b), from_images

    logger = FakeLogger()
    train_images(cfg, build_loader(cfg, dataset, PER_STEP, shuffle=True), step_inputs,
                 forward, connector, b_distribution, tracker,
                 tokens_per_image=TOKENS_PER_IMAGE, scales={}, logger=logger,
                 run_dir=tmp_path / ("cached" if cached else "direct"))
    return coder, logger


def test_cached_and_image_training_train_the_same_coder(tmp_path, through_b):
    direct, _ = train_through_b(tmp_path, through_b, cached=False)
    cached, _ = train_through_b(tmp_path, through_b, cached=True)
    for (name, one), (_, two) in zip(direct.state_dict().items(), cached.state_dict().items()):
        assert torch.allclose(one, two, atol=1e-5), name


def test_only_the_coder_trains_through_b(tmp_path, through_b):
    (upper, lower, full_b), _ = through_b
    before = [p.clone() for m in (upper, lower, full_b) for p in m.parameters()]
    untrained, _ = fresh_coder()

    coder, _ = train_through_b(tmp_path, through_b, cached=False)

    after = [p for m in (upper, lower, full_b) for p in m.parameters()]
    assert all(torch.equal(one, two) for one, two in zip(before, after))
    assert not torch.equal(coder.encoder.weight, untrained.encoder.weight)


def test_the_budget_is_counted_in_tokens_of_whole_images(tmp_path, through_b):
    _, logger = train_through_b(tmp_path, through_b, cached=False)
    assert logger.steps == list(range(1, 13))
    last = logger.calls[-1][1]
    assert last["tokens"] == 12 * PER_STEP * TOKENS_PER_IMAGE
    for key in ("loss", "task_loss", "aux_loss", "l0", "dead_fraction",
                "topk_kth_preactivation"):
        assert key in last


def test_the_task_term_reaches_dead_features_through_b(tmp_path, through_b):
    """With the term, a feature the tracker calls dead moves; without it, it cannot."""
    (upper, lower, full_b), split = through_b

    def dead_rows_moved(coefficient):
        cfg = image_cfg()
        cfg.coder.dead_features.aux_loss_coeff = coefficient
        cfg.train.tokens = PER_STEP * TOKENS_PER_IMAGE
        coder, tracker = fresh_coder()
        tracker.steps_since_fired.zero_()
        tracker.steps_since_fired[:4] = 100
        before = coder.encoder.weight[:4].detach().clone()
        connector = CoderConnector(coder, 1.0, 1.0)
        logger = FakeLogger()
        train_images(cfg, build_loader(cfg, split, PER_STEP, shuffle=True),
                     image_step_inputs(full_b), forwards(upper, lower, connector)[1],
                     connector, b_distribution, tracker, tokens_per_image=TOKENS_PER_IMAGE,
                     scales={}, logger=logger, run_dir=tmp_path / str(coefficient))
        silent = (coder.encoder.weight[:4].detach() - before).abs().sum(dim=1)
        return silent, logger.calls[-1][1]

    without, _ = dead_rows_moved(0.0)
    with_term, metrics = dead_rows_moved(1.0)
    assert "aux_dead_preactivation" in metrics
    assert float(with_term.sum()) > float(without.sum())


def test_against_the_labels_the_loop_trains_without_bs_output(tmp_path, through_b):
    """Case 4 reads only the labels, so B's output is not computed."""
    (upper, lower, full_b), split = through_b
    cfg = image_cfg()
    coder, tracker = fresh_coder()
    untrained = coder.encoder.weight.detach().clone()
    connector = CoderConnector(coder, 2.0, 2.0)
    step_inputs = image_step_inputs(None)
    assert step_inputs(split_batch(split), "cpu")[1] is None

    def labels_loss(logits, b_logits, labels):
        assert b_logits is None
        return torch.nn.functional.cross_entropy(logits.float(), labels)

    logger = FakeLogger()
    train_images(cfg, build_loader(cfg, split, PER_STEP, shuffle=True), step_inputs,
                 forwards(upper, lower, connector)[1], connector, labels_loss, tracker,
                 tokens_per_image=TOKENS_PER_IMAGE, scales={}, logger=logger,
                 run_dir=tmp_path / "labels")
    assert logger.steps == list(range(1, 13))
    assert not torch.equal(coder.encoder.weight.detach(), untrained)


def split_batch(split):
    images, labels = zip(*(split[index] for index in range(PER_STEP)))
    return torch.stack(images), torch.stack(labels)
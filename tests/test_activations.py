"""Tests for activation supply.

A four-channel toy model over random images, so these run on CPU in under a
second with no dataset and no backbone download. The properties under test are
about the stream, not about any particular model: batch shape, alignment
between layers, scaling, and reproducibility from the seed.

    python -m pytest tests/test_activations.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from torch import nn                                                  # noqa: E402
from torch.utils.data import TensorDataset                            # noqa: E402

from stitch.config import Config                                      # noqa: E402
from stitch.data import build_loader                                  # noqa: E402

try:
    import nn_lib                                                     # noqa: F401
    HAVE_NN_LIB = True
except ImportError:
    HAVE_NN_LIB = False

needs_nn_lib = pytest.mark.skipif(
    not HAVE_NN_LIB, reason="graph surgery library not installed")

WIDTH = 4
TOKENS = 16          # a 32 by 32 image at stride 8
IMAGES = 24


class TokenNet(nn.Module):
    """A model producing a token stream, with a second layer derived from the first.

    The second is exactly twice the first, which makes it possible to assert
    that shuffling keeps corresponding tokens together: after any permutation,
    one must still be double the other row for row.
    """

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, WIDTH, kernel_size=8, stride=8)

    def forward(self, x):
        stream = self.proj(x).flatten(2).transpose(1, 2)
        return stream * 2


@pytest.fixture(scope="module")
def traced():
    from stitch.models import trace
    return trace(TokenNet())


@pytest.fixture(scope="module")
def node_names(traced):
    """The two node names this model traces to, since fx generates them."""
    names = [node.name for node in traced.graph.nodes]
    assert "transpose" in names and "mul" in names, names
    return "transpose", "mul"


@pytest.fixture
def cfg(node_names):
    first, second = node_names
    c = Config()
    c.dataset.num_workers = 0
    c.train.device = "cpu"
    c.train.token_batch = 8
    c.activations.mode = "on_the_fly"
    c.activations.layers = [f"A@{first}", f"A@{second}"]
    c.activations.shuffle_buffer_tokens = 64

    # Off by default here, so the properties below are exact. The tests that
    # are about scaling turn it on themselves.
    c.activations.scaling = "none"
    c.activations.scale_tokens = 256
    return c


@pytest.fixture
def loader(cfg):
    images = torch.randn(IMAGES, 3, 32, 32)
    labels = torch.zeros(IMAGES, dtype=torch.long)
    return build_loader(cfg, TensorDataset(images, labels), batch_size=4, shuffle=False)


def first_batches(source, count: int) -> list[dict]:
    stream = source.batches()
    return [next(stream) for _ in range(count)]


# ----------------------------------------------------------------------
# shape and content
# ----------------------------------------------------------------------

@needs_nn_lib
def test_batches_are_keyed_by_layer(cfg, traced, loader):
    from stitch.activations import build_source

    batch = first_batches(build_source(cfg, {"A": traced}, loader), 1)[0]
    assert sorted(batch) == sorted(cfg.activations.layers)


@needs_nn_lib
def test_batch_is_tokens_by_width(cfg, traced, loader):
    """The coder consumes tokens, so the image dimension must be gone."""
    from stitch.activations import build_source

    batch = first_batches(build_source(cfg, {"A": traced}, loader), 1)[0]
    for value in batch.values():
        assert value.shape == (cfg.train.token_batch, WIDTH)


@needs_nn_lib
def test_layers_stay_aligned_through_shuffling(cfg, traced, loader):
    """A token in one layer must still be the same token in another.

    Permuting each layer independently would destroy the pairing silently, and
    every number computed from a second layer afterwards would be meaningless.
    """
    from stitch.activations import build_source

    first, second = cfg.activations.layers
    for batch in first_batches(build_source(cfg, {"A": traced}, loader), 3):
        assert torch.allclose(batch[second], batch[first] * 2, atol=1e-5)


@needs_nn_lib
def test_the_stream_does_not_end(cfg, traced, loader):
    """Twenty-four images cannot supply this many batches without repeating."""
    from stitch.activations import build_source

    wanted = (IMAGES * TOKENS) // cfg.train.token_batch * 3
    assert len(first_batches(build_source(cfg, {"A": traced}, loader), wanted)) == wanted


@needs_nn_lib
def test_widths_match_the_model(cfg, traced, loader):
    from stitch.activations import build_source

    widths = build_source(cfg, {"A": traced}, loader).widths()
    assert set(widths) == set(cfg.activations.layers)
    assert all(width == WIDTH for width in widths.values())


# ----------------------------------------------------------------------
# reproducibility
# ----------------------------------------------------------------------

@needs_nn_lib
def test_the_same_seed_gives_the_same_tokens(cfg, traced, loader):
    from stitch.activations import build_source

    key = cfg.activations.layers[0]
    one = first_batches(build_source(cfg, {"A": traced}, loader), 2)
    two = first_batches(build_source(cfg, {"A": traced}, loader), 2)

    assert all(torch.equal(a[key], b[key]) for a, b in zip(one, two))


@needs_nn_lib
def test_a_different_seed_gives_different_tokens(cfg, traced, loader):
    """Seeds are what the noise floor is measured across, so they must bite."""
    from stitch.activations import build_source

    key = cfg.activations.layers[0]
    one = first_batches(build_source(cfg, {"A": traced}, loader), 2)

    cfg.train.seed = 1
    two = first_batches(build_source(cfg, {"A": traced}, loader), 2)

    assert not torch.equal(one[0][key], two[0][key])


@needs_nn_lib
def test_tokens_are_not_in_model_order(cfg, traced, loader):
    """Unshuffled, a batch would be consecutive tokens from one or two images."""
    from stitch.activations import build_source

    key = cfg.activations.layers[0]
    shuffled = first_batches(build_source(cfg, {"A": traced}, loader), 1)[0][key]

    with torch.no_grad():
        images, _ = next(iter(loader))
        straight = traced(images).reshape(-1, WIDTH)[:cfg.train.token_batch] * 1

    assert not torch.allclose(shuffled, straight, atol=1e-5)


# ----------------------------------------------------------------------
# scaling
#
# The reconstruction error is measured in whatever units the activations
# arrive in, and those differ between depths and between models. Without a
# fixed scale, one sparsity coefficient would mean a different trade at every
# layer and in every case.
# ----------------------------------------------------------------------

@needs_nn_lib
def test_scaling_off_leaves_the_tokens_alone(cfg, traced, loader):
    from stitch.activations import build_source

    scales = build_source(cfg, {"A": traced}, loader).scales()
    assert all(value == 1.0 for value in scales.values())


@needs_nn_lib
def test_there_is_one_scale_per_layer(cfg, traced, loader):
    from stitch.activations import build_source

    cfg.activations.scaling = "unit_norm"
    scales = build_source(cfg, {"A": traced}, loader).scales()
    assert sorted(scales) == sorted(cfg.activations.layers)


@needs_nn_lib
def test_a_larger_layer_gets_a_smaller_scale(cfg, traced, loader):
    """The second layer is twice the first, so its scale must be half."""
    from stitch.activations import build_source

    cfg.activations.scaling = "unit_norm"
    first, second = cfg.activations.layers
    scales = build_source(cfg, {"A": traced}, loader).scales()
    assert scales[second] == pytest.approx(scales[first] / 2, rel=1e-3)


@needs_nn_lib
def test_scaling_puts_a_typical_token_at_the_expected_norm(cfg, traced, loader):
    """Which is what makes the error comparable across layers and models."""
    from stitch.activations import build_source

    cfg.activations.scaling = "unit_norm"
    source = build_source(cfg, {"A": traced}, loader)
    key = cfg.activations.layers[0]

    tokens = torch.cat([batch[key] for batch in first_batches(source, 8)])
    assert float(tokens.norm(dim=-1).mean()) == pytest.approx(math.sqrt(WIDTH), rel=0.2)


@needs_nn_lib
def test_layers_stay_aligned_after_scaling(cfg, traced, loader):
    """Scaling must not disturb the pairing a second layer depends on."""
    from stitch.activations import build_source

    cfg.activations.scaling = "unit_norm"
    first, second = cfg.activations.layers
    source = build_source(cfg, {"A": traced}, loader)

    factor = 2 * source.scales()[second] / source.scales()[first]
    for batch in first_batches(source, 3):
        assert torch.allclose(batch[second], batch[first] * factor, atol=1e-5)


@needs_nn_lib
def test_an_unknown_scaling_mode_raises(cfg, traced, loader):
    from stitch.activations import build_source

    cfg.activations.scaling = "zscore"
    with pytest.raises(ValueError, match="activations.scaling"):
        build_source(cfg, {"A": traced}, loader)

@needs_nn_lib
def test_scales_can_be_adopted_from_another_source(cfg, traced, loader):
    """An evaluation stream has to measure in the units training measured in."""
    from stitch.activations import build_source

    cfg.activations.scaling = "unit_norm"
    training = build_source(cfg, {"A": traced}, loader)
    evaluation = build_source(cfg, {"A": traced}, loader)
    evaluation.set_scales(training.scales())

    assert evaluation.scales() == training.scales()


# ----------------------------------------------------------------------
# selection and errors
# ----------------------------------------------------------------------

@needs_nn_lib
def test_a_layer_naming_an_absent_model_raises(cfg, traced, loader):
    from stitch.activations import build_source

    cfg.activations.layers = cfg.activations.layers + ["B@transpose"]
    with pytest.raises(KeyError, match="B"):
        build_source(cfg, {"A": traced}, loader)


def test_cached_mode_is_not_implemented_yet(cfg):
    from stitch.activations import build_source

    cfg.activations.mode = "cached"
    with pytest.raises(NotImplementedError):
        build_source(cfg, {}, None)


def test_unknown_mode_raises(cfg):
    from stitch.activations import build_source

    cfg.activations.mode = "streamed"
    with pytest.raises(ValueError, match="activations.mode"):
        build_source(cfg, {}, None)


# ----------------------------------------------------------------------
# cases 3 and 4: images, whole, and their cache
# ----------------------------------------------------------------------

from stitch.activations import (                                      # noqa: E402
    CachedImages, CacheScope, build_image_cache, cache_key, cache_settings,
    execution_cache_scope, images_per_step, process_start,
)
from stitch.config import ModelConfig                                 # noqa: E402

CLASSES = 10
TRANSFORM = {"input_size": (3, 32, 32), "interpolation": "bicubic",
             "crop_pct": 0.9, "crop_mode": "center"}


def image_cfg() -> Config:
    cfg = Config(objective="case3")
    cfg.models.b = ModelConfig(name="deit_base_patch16_224.fb_in1k", label="B")
    cfg.activations.layers = ["A@add_12", "B@add_12"]
    cfg.train.device = "cpu"
    cfg.dataset.num_workers = 0
    cfg.dataset.pin_memory = False
    return cfg


@pytest.fixture
def image_split():
    torch.manual_seed(3)
    return TensorDataset(torch.rand(IMAGES, 3, 32, 32), torch.arange(IMAGES))


@pytest.fixture
def halves():
    torch.manual_seed(4)
    full_b = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, CLASSES))
    return TokenNet().eval(), full_b.eval()


def build(folder, split, halves, batch=5):
    upper, full_b = halves
    loader = build_loader(image_cfg(), split, batch, shuffle=False)
    settings = cache_settings(image_cfg(), "add_12", TRANSFORM)
    return build_image_cache(folder, settings, upper, full_b, loader, "cpu")


def test_whole_images_per_step_match_the_token_batch():
    """4,096 tokens at 197 per image."""
    assert images_per_step(4096, 197) == 21


def test_the_cache_key_follows_what_the_contents_depend_on():
    base = cache_key(cache_settings(image_cfg(), "add_12", TRANSFORM))

    changed = []
    cfg = image_cfg()
    cfg.models.b.name = "another"
    changed.append(cache_settings(cfg, "add_12", TRANSFORM))
    changed.append(cache_settings(image_cfg(), "add_20", TRANSFORM))
    cfg = image_cfg()
    cfg.dataset.split = "other"
    changed.append(cache_settings(cfg, "add_12", TRANSFORM))
    cfg = image_cfg()
    cfg.activations.cache_dtype = "float32"
    changed.append(cache_settings(cfg, "add_12", TRANSFORM))
    changed.append(cache_settings(image_cfg(), "add_12", {**TRANSFORM, "crop_pct": 1.0}))
    assert all(cache_key(settings) != base for settings in changed)

    cfg = image_cfg()
    cfg.objective = "case4"
    cfg.train.seed = 3
    cfg.coder.expansion = 32
    assert cache_key(cache_settings(cfg, "add_12", TRANSFORM)) == base


def test_the_cache_holds_each_images_activation_logits_and_label_in_order(
        tmp_path, image_split, halves):
    path = build(tmp_path, image_split, halves)
    cached = CachedImages(path)
    upper, full_b = halves

    assert len(cached) == IMAGES
    with torch.no_grad():
        for index in range(IMAGES):
            image, label = image_split[index]
            activation, logits, stored = cached[index]
            assert activation.dtype == torch.float16
            assert torch.allclose(activation.float(), upper(image[None])[0], atol=1e-3, rtol=1e-3)
            assert torch.allclose(logits, full_b(image[None])[0], atol=1e-6)
            assert stored == int(label)


def test_an_interrupted_build_leaves_no_cache(tmp_path, image_split, halves):
    upper, full_b = halves

    class Failing(nn.Module):
        """B, stopping partway through the split."""

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, images):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("stopped")
            return full_b(images)

    with pytest.raises(RuntimeError, match="stopped"):
        build(tmp_path, image_split, (upper, Failing()))
    assert not [p for p in tmp_path.iterdir() if (p / "manifest.json").exists()]

    path = build(tmp_path, image_split, halves)
    assert len(CachedImages(path)) == IMAGES


def test_cached_and_image_training_see_the_same_images_in_the_same_order(
        tmp_path, image_split, halves):
    """Both go through the same seeded loader, so the paths differ only in speed."""
    cached = CachedImages(build(tmp_path, image_split, halves))
    cfg = image_cfg()
    from_cache = build_loader(cfg, cached, 5, shuffle=True)
    from_images = build_loader(cfg, image_split, 5, shuffle=True)

    epochs = []
    for _ in range(2):
        order = [int(label) for _, _, labels in from_cache for label in labels]
        assert order == [int(label) for _, labels in from_images for label in labels]
        assert len(set(order)) == len(order) == IMAGES // 5 * 5
        epochs.append(order)
    assert epochs[0] != epochs[1]


def test_an_executions_caches_go_when_it_ends(tmp_path, image_split, halves):
    with execution_cache_scope() as outer:
        folder = outer.folder(tmp_path)
        build(folder, image_split, halves)
        with execution_cache_scope() as inner:
            assert inner is outer
        assert folder.is_dir()
    assert not folder.exists()

    with pytest.raises(RuntimeError):
        with execution_cache_scope() as scope:
            folder = scope.folder(tmp_path)
            raise RuntimeError("a run failed")
    assert not folder.exists()


def test_folders_of_executions_no_longer_running_are_removed(tmp_path):
    import json
    import os
    import subprocess

    def owned(name, pid, start):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "owner.json").write_text(json.dumps({"pid": pid, "start": start}))
        return folder

    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    gone = owned("gone", ended.pid, 1)
    reused = owned("reused", os.getpid(), (process_start(os.getpid()) or 0) + 1)
    running = owned("running", os.getpid(), process_start(os.getpid()))
    unowned = tmp_path / "unowned"
    unowned.mkdir()

    scope = CacheScope()
    scope.folder(tmp_path)
    assert not gone.exists() and not reused.exists()
    assert running.exists() and unowned.exists()
    scope.close()
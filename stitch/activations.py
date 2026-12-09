"""Where the coder's training data comes from.

The coder trains on activations which can be produced two ways:
1. run the frozen backbone every step. or 
2. run it once, write the activations to disk and stream them back. 

Which is faster depends on the machine, so both sit
behind one interface and the training loop never knows which it got.

Both yield the same thing: a dict of layer key to a tensor of shape
``(token_batch, width)``, as an endless stream. Stopping is the training loop's
job, since the budget is counted in tokens and a backbone produces a different
number of tokens per image depending on what it is.

Shuffling matters more than it looks. Tokens from one image are highly
correlated, and a batch drawn from a handful of images is not a sample of the
distribution the coder is meant to model. Tokens are therefore accumulated into
a buffer and permuted before being handed out. Every layer is permuted by the
same order, so a token in one layer still lines up with the same token in
another, which is what makes a second layer usable as a target at all.

The buffer is the memory cost of this module: ``shuffle_buffer_tokens`` times
the width times four bytes, per layer. It is held once: the blocks are released
as soon as they are concatenated, the scaling is applied in place, and batches
are gathered through the permutation rather than the whole buffer being
permuted into a second copy.

Scaling happens here too. Activations are larger at some depths than others and
differ between models, and the reconstruction error is measured in whatever
units they arrive in. Left alone, one sparsity coefficient would mean a
different trade at every layer and in every case. Each layer is therefore
divided by a scalar fixed once at the start of the run, chosen so a typical
token has the norm an isotropic unit-variance vector of that width would have.

The centre of each layer is measured in the same pass, because the coder needs
somewhere to put the constant part of an activation and cannot work it out for
itself. It is the geometric median rather than the mean. A residual stream
carries a small number of tokens with enormous norm, and the mean is pulled by
them while the median is not: at ``add_12`` on the main pair the two differ by
23 percent of the mean's own length, almost all of it in direction rather than
magnitude. The median is also what the coder's reference uses, for the same
reason.

Centres are returned scaled, like the batches, so they arrive in the units the
coder is trained in. The geometric median commutes with a positive scalar, so
measuring before scaling and scaling afterwards is the same thing.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Iterator

import torch
from torch import nn
from torch.utils.data import DataLoader

from stitch.models import layer_key, make_extractor, parse_layer_key

log = logging.getLogger(__name__)

TokenBatch = dict[str, torch.Tensor]


def geometric_median(x: torch.Tensor, iterations: int = 50,
                     eps: float = 1e-8) -> torch.Tensor:
    """The point minimising total distance to every row, by Weiszfeld's method.

    Started from the mean, which is the usual choice and converges in a few
    tens of steps on activation-shaped data. ``eps`` keeps a token that sits
    exactly on the current estimate from dividing by zero.

    Args:
        x: ``(tokens, width)``.
        iterations: fixed rather than tolerance-based, so the cost of building
            a coder does not depend on the data.
        eps: floor on the distance used as a weight.

    Returns:
        ``(width,)``, in the units ``x`` arrived in.
    """
    m = x.mean(dim=0)
    for _ in range(iterations):
        distance = (x - m).norm(dim=1).clamp_min(eps)
        weight = 1.0 / distance
        m = (x * weight[:, None]).sum(dim=0) / weight.sum()
    return m


class ActivationSource(ABC):
    """An endless stream of token batches, one entry per configured layer."""

    @abstractmethod
    def batches(self) -> Iterator[TokenBatch]:
        """Yield ``{layer key: (token_batch, width)}`` forever."""

    def single_pass(self) -> Iterator[TokenBatch]:
        """Every token of a finite split exactly once, then stop.

        Only a source reading real images has an end to reach. A generated
        stream has none, so asking it for one is an error.
        """
        raise NotImplementedError(
            f"{type(self).__name__} is endless and has no single pass; "
            f"set eval.batches to a number of batches")

    @abstractmethod
    def widths(self) -> dict[str, int]:
        """Activation width per layer key, which sets the coder's dimensions."""

    @abstractmethod
    def scales(self) -> dict[str, float]:
        """The scalar each layer is multiplied by.

        Recorded with the run, because evaluation has to apply the same numbers
        and anything reported in the original units has to divide them out.
        """

    @abstractmethod
    def set_scales(self, scales: dict[str, float]) -> None:
        """Adopt scales measured elsewhere instead of measuring them.

        An evaluation stream has to use the numbers the training stream
        measured. Measuring its own would put the two in different units, and
        every comparison between them would be off by a factor nobody recorded.
        """

    @abstractmethod
    def centres(self) -> dict[str, torch.Tensor]:
        """The centre of each layer, scaled, for the coder's centring terms.

        One vector per layer key, at that layer's width, in the units
        :meth:`batches` yields. Measured rather than configured, for the same
        reason the widths are: it is a property of the activations at this
        depth in this model.
        """


class OnTheFlyActivations(ActivationSource):
    """Runs the frozen backbones every step.

    No storage and no preparation, at the cost of paying for a forward pass
    through the backbone on every batch. One pass per model captures every layer
    requested from it, so asking for six layers costs what asking for one costs.
    """

    def __init__(self, cfg, models: dict[str, nn.Module], loader: DataLoader,
                 normalizers: dict[str, nn.Module] | None = None):
        """
        Args:
            cfg: the run configuration.
            models: traced backbones by label, matching the labels in
                ``activations.layers``.
            loader: images to run through them.
            normalizers: each model's own normalisation, by label, applied to
                the images before that model sees them, for a loader that stops
                before normalising. None for a loader that already normalises,
                which is only correct when a single model reads it.

        Raises:
            KeyError: if a layer names a model that was not supplied, or
                normalizers are given and one of the models has none.
            ValueError: on an unknown scaling mode.
        """
        self.cfg = cfg
        self.loader = loader
        self.device = torch.device(cfg.train.device)
        self.token_batch = cfg.train.token_batch

        # At least one step's worth, or the buffer cannot fill a batch.
        self.buffer_tokens = max(cfg.activations.shuffle_buffer_tokens, self.token_batch)

        self.scaling = cfg.activations.scaling
        if self.scaling not in ("unit_norm", "none"):
            raise ValueError(
                f"unknown activations.scaling {self.scaling!r}, "
                f"expected 'unit_norm' or 'none'")
        self.scale_tokens = cfg.activations.scale_tokens

        parsed = [parse_layer_key(key) for key in cfg.activations.layers]
        self.extractors: dict[str, nn.Module] = {}
        for label in sorted({label for label, _ in parsed}):
            if label not in models:
                raise KeyError(
                    f"activations.layers names model {label!r}, which was not supplied")
            nodes = [node for other, node in parsed if other == label]
            extractor = make_extractor(models[label], nodes)
            if normalizers is not None:
                if label not in normalizers:
                    raise KeyError(f"no normalisation supplied for model {label!r}")
                extractor = nn.Sequential(normalizers[label], extractor)
            self.extractors[label] = extractor.to(self.device).eval()

        self.generator = torch.Generator().manual_seed(cfg.train.seed)
        self._widths: dict[str, int] = {}
        self._scales: dict[str, float] | None = None
        self._centres: dict[str, torch.Tensor] | None = None

    # ------------------------------------------------------------------

    def _extract(self, images: torch.Tensor) -> TokenBatch:
        """Every requested layer for one batch of images, flattened to tokens."""
        images = images.to(self.device, non_blocking=True)
        block = {}
        with torch.no_grad():
            for label, extractor in self.extractors.items():
                for node, value in extractor(images).items():
                    block[layer_key(label, node)] = value.reshape(-1, value.shape[-1])

        if not self._widths:
            self._widths = {key: value.shape[-1] for key, value in block.items()}
        return block

    def _blocks(self) -> Iterator[TokenBatch]:
        """One entry per image batch, flattened to tokens, unscaled."""
        while True:
            for images, _ in self.loader:
                yield self._extract(images)

    def single_pass(self) -> Iterator[TokenBatch]:
        """Every token of the loader exactly once, in loader order, scaled.

        For evaluation, which reads a whole split. No shuffle buffer and no
        wrapping: the stream ends when the loader does, so every image counts
        once and no token is skipped or repeated. Batches are ``token_batch``
        tokens, except the last, which holds what remains.
        """
        self._measure_scales()

        held: list[TokenBatch] = []
        count = 0

        def take(rows: int) -> TokenBatch:
            merged = {key: torch.cat([entry[key] for entry in held]) for key in held[0]}
            out = {key: value[:rows] for key, value in merged.items()}
            rest = {key: value[rows:] for key, value in merged.items()}
            held.clear()
            if next(iter(rest.values())).shape[0]:
                held.append(rest)
            return out

        for images, _ in self.loader:
            block = self._extract(images)
            for key, value in block.items():
                value.mul_(self._scales[key])
            held.append(block)
            count += next(iter(block.values())).shape[0]

            while count >= self.token_batch:
                yield take(self.token_batch)
                count -= self.token_batch

        if count:
            yield take(count)

    def _measure_scales(self) -> None:
        """Fix one scalar per layer from the opening tokens of the run.

        Measured once rather than per batch, so the units do not drift as
        training proceeds and a checkpoint resumed later means the same thing.
        """
        if self._scales is not None:
            return

        if self.scaling == "none":
            self._scales = {key: 1.0 for key in self.widths()}
            return

        totals: dict[str, float] = {}
        seen = 0
        for block in self._blocks():
            for key, value in block.items():
                totals[key] = totals.get(key, 0.0) + float(value.norm(dim=-1).sum())
            seen += next(iter(block.values())).shape[0]
            if seen >= self.scale_tokens:
                break

        self._scales = {}
        for key, total in totals.items():
            mean_norm = total / seen
            # A layer that is identically zero has no scale worth setting.
            self._scales[key] = math.sqrt(self._widths[key]) / mean_norm if mean_norm > 0 else 1.0

        log.info("activation scales: %s",
                 {key: round(value, 4) for key, value in self._scales.items()})

    def _measure_centres(self) -> None:
        """Fix one centre per layer, over the same tokens the scales used.

        A separate pass from the scales rather than the same one. The median
        needs the tokens all at once rather than as a running sum, so folding
        it into :meth:`_measure_scales` would make every stream pay for the
        memory, including an evaluation stream that has adopted its scales
        from elsewhere and will never be asked for a centre.

        The tokens are held on the host while it runs: ``scale_tokens`` by the
        width by four bytes, per layer, which at the configured hundred
        thousand is a few hundred megabytes, released as soon as it is done.
        """
        if self._centres is not None:
            return

        self._measure_scales()

        held: dict[str, list[torch.Tensor]] = {}
        seen = 0
        for block in self._blocks():
            for key, value in block.items():
                held.setdefault(key, []).append(value.detach().to("cpu", torch.float32))
            seen += next(iter(block.values())).shape[0]
            if seen >= self.scale_tokens:
                break

        # Scaled after the fact rather than before, which gives the same
        # vector, because the geometric median commutes with a positive scalar.
        self._centres = {}
        for key, chunks in held.items():
            tokens = torch.cat(chunks)[:self.scale_tokens]
            chunks.clear()
            self._centres[key] = geometric_median(tokens) * self._scales[key]

        log.info("activation centres, norm: %s",
                 {key: round(float(value.norm()), 4)
                  for key, value in self._centres.items()})

    def batches(self) -> Iterator[TokenBatch]:
        """Shuffled, scaled token batches, forever."""
        self._measure_scales()

        held: list[TokenBatch] = []
        count = 0

        for block in self._blocks():
            held.append(block)
            count += next(iter(block.values())).shape[0]
            if count < self.buffer_tokens:
                continue

            merged = {key: torch.cat([entry[key] for entry in held]) for key in held[0]}

            # Released as soon as they are copied. Holding the blocks while the
            # concatenation exists doubles the buffer for no reason.
            held.clear()

            # Scaled once per buffer rather than once per batch, and in place,
            # since the concatenation is not shared with anything.
            for key, value in merged.items():
                value.mul_(self._scales[key])

            # One permutation for every layer, so tokens stay aligned across
            # them. Batches are gathered through it rather than the whole buffer
            # being permuted first, which would allocate a second copy of it.
            order = torch.randperm(count, generator=self.generator)
            if merged:
                order = order.to(next(iter(merged.values())).device)

            # The tail shorter than a step is dropped rather than carried over.
            # Every step then sees the same number of tokens, and the loss is a
            # few thousand tokens out of the buffer.
            for start in range(0, count - self.token_batch + 1, self.token_batch):
                rows = order[start:start + self.token_batch]
                yield {key: value[rows] for key, value in merged.items()}

            count = 0

    def widths(self) -> dict[str, int]:
        """Widths, taken from what the model actually produces.

        Costs one forward pass if nothing has been read yet, and nothing
        afterwards. Reading the configuration instead would let a coder be built
        at a width the backbone does not produce.
        """
        if not self._widths:
            next(iter(self._blocks()))
        return dict(self._widths)

    def scales(self) -> dict[str, float]:
        """The scalar each layer is multiplied by, measuring it if necessary."""
        self._measure_scales()
        return dict(self._scales)

    def set_scales(self, scales: dict[str, float]) -> None:
        """Adopt scales measured elsewhere instead of measuring them.

        The centres are left alone. An evaluation stream has no use for them,
        since the coder is built once from the training stream, and silently
        rescaling a centre measured against different scalars would be worse
        than having none.
        """
        self._scales = dict(scales)

    def centres(self) -> dict[str, torch.Tensor]:
        """The centre of each layer, scaled, measuring it if necessary."""
        self._measure_centres()
        return dict(self._centres)


def build_source(cfg, models: dict[str, nn.Module], loader: DataLoader,
                 normalizers: dict[str, nn.Module] | None = None) -> ActivationSource:
    """Pick an implementation from ``activations.mode``.

    Args:
        normalizers: each model's own normalisation, by label, for a loader
            that stops before normalising. See :class:`OnTheFlyActivations`.
    """
    mode = cfg.activations.mode

    if mode == "on_the_fly":
        return OnTheFlyActivations(cfg, models, loader, normalizers)

    if mode == "cached":
        # Writes one pass to activations.cache_dir and streams it back, behind the
        # same interface, so nothing above this function changes.
        raise NotImplementedError("cached activations are not implemented")

    raise ValueError(f"unknown activations.mode {mode!r}, expected 'on_the_fly' or 'cached'")

# ----------------------------------------------------------------------
# cases 3 and 4: images, whole, and their cache
#
# The loss is taken at B's output, so a step is a batch of whole images, all of
# an image's tokens together, not tokens pooled across images. What the step
# needs from each image is A's activation at the cut, B's logits and the label.
# On the fly they are computed from the images every step. Cached, they are
# computed once per image and read back.
#
# The training transform is fixed and both models are frozen, so a cache built
# from the same models, cut, data, transform and storage type holds the same
# values whoever builds it, and training from it sees what computing them would
# give. Both paths read their images through the same seeded loader, so they
# see the same images in the same order.
#
# A cache belongs to the execution that built it: one call of a script, one
# process. Each execution keeps its caches in a folder of its own under
# ``activations.cache_dir``, reuses them across the runs it makes, and deletes
# the folder when it ends. No two executions share a cache, so none can read
# one that is still being written or delete one that another is reading. A
# folder left by an execution that was killed outright is deleted by the next
# execution that uses the same directory.
# ----------------------------------------------------------------------

def images_per_step(token_batch: int, tokens_per_image: int) -> int:
    """Whole images per step: the number nearest ``token_batch`` tokens."""
    return max(1, round(token_batch / tokens_per_image))


def cache_settings(cfg, cut: str, transform: dict) -> dict:
    """Everything a cache's contents depend on, and nothing else.

    Args:
        cfg: the run configuration.
        cut: the node in A whose activation is stored.
        transform: the data configuration that decides the pixels, as
            :func:`stitch.data.shared_transform` checks it.
    """
    from dataclasses import asdict

    return {
        "model_a": asdict(cfg.models.a),
        "model_b": asdict(cfg.models.b),
        "cut": cut,
        "dataset": {"name": cfg.dataset.name, "root": cfg.dataset.root,
                    "split": cfg.dataset.split},
        "transform": {key: transform.get(key) for key in sorted(transform)},
        "cache_dtype": cfg.activations.cache_dtype,
    }


def cache_key(settings: dict) -> str:
    """A name for a cache, from its settings."""
    import hashlib
    import json

    blob = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def process_start(pid: int) -> int | None:
    """When a process started, in clock ticks since boot, or None if it is not running.

    Read from ``/proc``, which is what separates a process from a later one
    the system has given the same number.
    """
    try:
        with open(f"/proc/{pid}/stat") as handle:
            text = handle.read()
    except OSError:
        return None
    # The command name is in parentheses and may contain spaces; the fields
    # after it are space separated, and the start time is the 20th of them.
    return int(text.rsplit(")", 1)[1].split()[19])


OWNER = "owner.json"


class CacheScope:
    """The caches of one execution, deleted when it ends.

    Used as a context manager around everything an execution runs. Scopes nest:
    an inner one, such as the one around a single run inside a grid, uses the
    outer one, so the caches last until the outermost ends.
    """

    def __init__(self):
        import os

        self.pid = os.getpid()
        self.start = process_start(self.pid)
        self.folders: dict[Path, Path] = {}

    def folder(self, root) -> Path:
        """This execution's folder under ``root``, made on first use.

        The first use under a root also deletes the folders that executions no
        longer running left there.
        """
        import json

        root = Path(root).resolve()
        if root not in self.folders:
            root.mkdir(parents=True, exist_ok=True)
            remove_abandoned(root)
            folder = root / f"{self.pid}-{self.start}"
            folder.mkdir()
            (folder / OWNER).write_text(json.dumps({"pid": self.pid, "start": self.start}))
            self.folders[root] = folder
        return self.folders[root]

    def close(self) -> None:
        import shutil

        for folder in self.folders.values():
            shutil.rmtree(folder, ignore_errors=True)
        self.folders.clear()


_scope: CacheScope | None = None


class execution_cache_scope:
    """The current execution's cache scope, opened here if none is open yet."""

    def __enter__(self) -> CacheScope:
        global _scope
        self.opened = _scope is None
        if self.opened:
            _scope = CacheScope()
        return _scope

    def __exit__(self, *exc) -> None:
        global _scope
        if self.opened:
            try:
                _scope.close()
            finally:
                _scope = None


def remove_abandoned(root: Path) -> None:
    """Delete the folders under ``root`` whose execution is no longer running.

    A folder belongs to an execution that is still running only if a process
    with its number is running and started when it did. Folders without an
    owner record are not this module's and are left alone.
    """
    import json
    import shutil

    for folder in Path(root).iterdir():
        record = folder / OWNER
        if not record.is_file():
            continue
        try:
            owner = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        if process_start(owner["pid"]) != owner["start"]:
            log.info("removing cache folder %s, left by a process no longer running", folder)
            shutil.rmtree(folder, ignore_errors=True)


MANIFEST = "manifest.json"


def build_image_cache(folder: Path, settings: dict, upper: nn.Module, full_b: nn.Module,
                      loader: DataLoader, device) -> Path:
    """Write A's activation, B's logits and the label for every image, once.

    Written under a temporary name and renamed when complete, so a cache that
    exists is a whole one. Reused if this folder already holds it.

    Args:
        folder: the execution's cache folder.
        settings: from :func:`cache_settings`.
        upper: images in ``[0, 1]`` to A's activation at the cut.
        full_b: images in ``[0, 1]`` to B's logits.
        loader: every image of the split, in order, unshuffled.
        device: where the two models run.

    Returns:
        The cache's path.
    """
    import json
    import shutil

    import numpy as np

    key = cache_key(settings)
    final = Path(folder) / key
    if (final / MANIFEST).is_file():
        log.info("using the cache at %s", final)
        return final

    partial = Path(folder) / f"{key}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)

    count = len(loader.dataset)
    dtype = np.float16 if settings["cache_dtype"] == "float16" else np.float32
    log.info("building the cache for %d images at %s", count, final)

    upper = upper.to(device).eval()
    full_b = full_b.to(device).eval()
    activations = logits = labels = None
    written = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            activation = upper(images)
            output = full_b(images)

            if activations is None:
                activations = np.lib.format.open_memmap(
                    partial / "activations.npy", mode="w+", dtype=dtype,
                    shape=(count, *activation.shape[1:]))
                logits = np.lib.format.open_memmap(
                    partial / "logits.npy", mode="w+", dtype=np.float32,
                    shape=(count, output.shape[-1]))
                labels = np.lib.format.open_memmap(
                    partial / "labels.npy", mode="w+", dtype=np.int64, shape=(count,))

            rows = slice(written, written + images.shape[0])
            activations[rows] = activation.float().cpu().numpy().astype(dtype)
            logits[rows] = output.float().cpu().numpy()
            labels[rows] = targets.numpy()
            written += images.shape[0]

    if written != count:
        raise RuntimeError(f"the loader gave {written} images of {count}")

    for array in (activations, logits, labels):
        array.flush()
    manifest = {"settings": settings, "images": count,
                "activation_shape": list(activations.shape[1:]),
                "classes": int(logits.shape[-1])}
    (partial / MANIFEST).write_text(json.dumps(manifest, indent=2, default=str))
    del activations, logits, labels
    partial.rename(final)
    return final


class CachedImages(torch.utils.data.Dataset):
    """A built cache, read image by image: activation, B's logits, label.

    The files are opened in each worker on first use, never before, so no file
    handle is shared across the processes a loader starts.
    """

    def __init__(self, path):
        import json

        self.path = Path(path)
        self.manifest = json.loads((self.path / MANIFEST).read_text())
        self._arrays = None

    def __len__(self) -> int:
        return self.manifest["images"]

    def __getitem__(self, index: int):
        import numpy as np

        if self._arrays is None:
            self._arrays = tuple(np.load(self.path / f"{name}.npy", mmap_mode="r")
                                 for name in ("activations", "logits", "labels"))
        activations, logits, labels = self._arrays
        return (torch.from_numpy(np.array(activations[index])),
                torch.from_numpy(np.array(logits[index])),
                int(labels[index]))
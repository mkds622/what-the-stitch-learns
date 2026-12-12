"""Where linear connectors are kept, and loading or training one.

One connector per objective, model pair, depth and training settings. The
coder's own settings, the tag and the seed are not part of what defines it, so
every coder of cases 3 and 4 at one depth is judged against the same connector,
trained once with seed 0 and read back by every later run.

Each connector is a folder under ``baselines/runs/``, named
``<objective>-<cut in A>-<cut in B>-<hash>``:

    params.json     the settings that define it, which the hash is taken of
    summary.json    its held-out top-1 and task loss, and where training stopped
    metrics.jsonl   the training loss and every held-out measurement
    connector.pt    its weights, scales and widths

The folder is written under a temporary name and renamed once complete, so a
folder that exists holds a whole connector.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import random
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from baselines.linear.connector import LinearConnector
from baselines.linear.train import train_connector

log = logging.getLogger(__name__)

ROOT = Path("baselines") / "runs"

SEED = 0
PATIENCE = 2
TOLERANCE = 1e-3

# Settings with no effect on the connector: the coder's, the run's labels and
# bookkeeping, and the sweep's.
_EXCLUDED = {"coder", "tag", "logging", "layer_pairs", "sweep"}
_EXCLUDED_DATASET = {"num_workers", "pin_memory", "num_classes", "notes"}
_EXCLUDED_ACTIVATIONS = {"cache_dir"}
_EXCLUDED_TRAIN = {"seed", "device", "checkpoint_every", "keep_checkpoints"}


def identity(cfg) -> dict:
    """The settings that define a connector, with its own seed and stopping rule."""
    data = cfg.to_dict()
    kept = {key: value for key, value in data.items() if key not in _EXCLUDED}
    kept["dataset"] = {key: value for key, value in data["dataset"].items()
                       if key not in _EXCLUDED_DATASET}
    kept["activations"] = {key: value for key, value in data["activations"].items()
                           if key not in _EXCLUDED_ACTIVATIONS}
    kept["train"] = {key: value for key, value in data["train"].items()
                     if key not in _EXCLUDED_TRAIN}
    kept["eval"] = {"images": data["eval"]["images"]}
    kept["baseline"] = {"seed": SEED, "patience": PATIENCE, "tolerance": TOLERANCE}
    return kept


def run_dir(cfg, root: Path | None = None) -> Path:
    """The folder of the connector a configuration is judged against."""
    from stitch.models import parse_layer_key
    from stitch.train import resolve_layers

    source_key, target_key = resolve_layers(cfg)
    _, source_node = parse_layer_key(source_key)
    _, target_node = parse_layer_key(target_key)
    blob = json.dumps(identity(cfg), sort_keys=True, default=str)
    digest = hashlib.sha256(blob.encode()).hexdigest()[:12]
    return Path(root or ROOT) / f"{cfg.objective}-{source_node}-{target_node}-{digest}"


def load(folder: Path) -> dict | None:
    """A stored connector's summary, or None if there is none."""
    folder = Path(folder)
    summary = folder / "summary.json"
    if not (summary.exists() and (folder / "connector.pt").exists()):
        return None
    return json.loads(summary.read_text())


def linear_metrics(substituted_top1: float, summary: dict) -> dict[str, float]:
    """A coder's held-out top-1 read against the connector's.

    Returns:
        ``linear_top1`` and ``linear_ratio``, the coder's top-1 over it.

    Raises:
        ValueError: if the connector's top-1 is zero, where a ratio has no
            meaning and there is nothing to judge a coder against.
    """
    top1 = summary["linear_top1"]
    if top1 <= 0:
        raise ValueError(f"the linear connector's top-1 is {top1}, so there is "
                         f"nothing for a coder to be judged against")
    return {"linear_top1": top1, "linear_ratio": substituted_top1 / top1}


def baseline_config(cfg):
    """The configuration a connector is trained with: the run's, with its own seed."""
    trained = copy.deepcopy(cfg)
    trained.train.seed = SEED
    return trained


@contextmanager
def preserved_rng():
    """Leave every random generator as it was found.

    A run that trains the connector first must go on to train its coder exactly
    as a run that found the connector already stored.
    """
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
             torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state(state[3])


def connector_for(parts, dataset, tokens_per_image: int, step_inputs,
                  root: Path | None = None) -> dict:
    """The stored connector's summary for this run, training it first if there is none.

    Args:
        parts: the run's ``stitch.run.ThroughB``.
        dataset: the training images, or their cache entries.
        tokens_per_image: tokens in one image's activation.
        step_inputs: one batch to ``(inputs, b_logits, labels)`` on the device.
        root: where connectors are kept; ``baselines/runs`` when left out.

    Returns:
        The connector's summary.
    """
    folder = run_dir(parts.cfg, root)
    stored = load(folder)
    if stored is not None:
        log.info("linear connector found at %s, top-1 %.4f", folder, stored["linear_top1"])
        return stored

    log.info("no linear connector at %s, training one", folder)
    with preserved_rng():
        return _train(parts, dataset, tokens_per_image, step_inputs, folder)


def _train(parts, dataset, tokens_per_image: int, step_inputs, folder: Path) -> dict:
    """Train a connector for ``parts`` and store it in ``folder``."""
    from stitch.activations import OnTheFlyActivations, images_per_step
    from stitch.data import build_loader
    from stitch.train import resolve_layers, set_seed

    cfg = baseline_config(parts.cfg)
    set_seed(cfg.train.seed)
    source_key, target_key = resolve_layers(cfg)

    # The coder's units, measured from the connector's own seeded stream so the
    # connector does not depend on which run happened to train it.
    stream = OnTheFlyActivations(
        cfg, parts.models,
        build_loader(cfg, parts.train_split, cfg.activations.extraction_batch_size,
                     shuffle=True),
        parts.normalizers)
    widths, scales = stream.widths(), stream.scales()

    connector = LinearConnector(widths[source_key], widths[target_key],
                                scales[source_key], scales[target_key])
    forward = parts.forward_for(connector)
    loader = build_loader(cfg, dataset,
                          images_per_step(cfg.train.token_batch, tokens_per_image),
                          shuffle=True)

    def measure(current: LinearConnector) -> dict:
        return parts.substitution(current.as_coder(), scales)

    partial = folder.with_name(folder.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)

    summary = train_connector(cfg, connector, loader, step_inputs, forward,
                              parts.task_loss, tokens_per_image, measure, partial,
                              PATIENCE, TOLERANCE)
    summary["scales"] = scales

    torch.save({"connector": connector.state_dict(), "scales": scales,
                "widths": {source_key: widths[source_key], target_key: widths[target_key]}},
               partial / "connector.pt")
    (partial / "params.json").write_text(json.dumps(identity(parts.cfg), indent=2, default=str))
    (partial / "summary.json").write_text(json.dumps(summary, indent=2))
    partial.rename(folder)

    log.info("linear connector stored at %s", folder)
    return summary
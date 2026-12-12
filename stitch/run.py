"""Assembling and running one experiment.

Everything below this module is a piece that does one thing and is handed what
it needs. This is where the pieces are connected, in one place, so that reading
it tells you what a run actually consists of:

    configuration -> backbones -> images -> activations -> coder -> training
                                                               -> evaluation

Cases 3 and 4 take a second path, ``run_through_b``, where the coder is placed
between A's cut and B's and trained through B's remaining layers, and judged
against a linear connector trained the same way.

Nothing here makes a decision. Every number comes from the configuration, and
anything the configuration leaves at a placeholder is printed at startup rather
than quietly used.

A run is identified by the configuration that produced it. The full settings,
their hash and the activation scales are written into the run directory, so a
result can be traced back to the exact thing that produced it without relying
on anyone's memory of what they ran.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from stitch.activations import build_source
from stitch.coder import build_coder
from stitch.config import load_config
from stitch.data import build_dataset, build_loader, normalizer_for, shared_transform
from stitch.evaluate import (evaluate, feature_frequencies,
                             silent_at_wider_window, substitution_accuracy)
from stitch.labels import label_map_for
from stitch.models import parse_layer_key, trace
from stitch.reduced_rank import baseline_from_moments, map_from_moments
from stitch.sweep import LinearStitch, fit_for, load_moments, moments_path
from stitch.synthetic import GaussianActivations
from stitch.train import resolve_layers, set_seed, train

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# assembling the pieces
# ----------------------------------------------------------------------

def load_models(cfg) -> tuple[dict[str, object], dict[str, object]]:
    """Load and trace every backbone the configured layers refer to.

    Only the models actually named are loaded, so case one does not pay for a
    second backbone it never reads.

    Returns:
        ``(traced, backbones)``. Both are needed. Graph surgery works on the
        traced form, but tracing drops the model's own record of the
        preprocessing it expects, which only the untraced backbone still
        carries.
    """
    from stitch.models import load_backbone

    wanted = {label for label, _ in (parse_layer_key(key) for key in cfg.activations.layers)}
    traced, backbones = {}, {}

    for label in sorted(wanted):
        spec = getattr(cfg.models, label.lower(), None)
        if spec is None:
            raise ValueError(
                f"activations.layers names model {label!r}, but models.{label.lower()} is unset")
        backbone = load_backbone(spec.name, pretrained=spec.pretrained,
                                 checkpoint=spec.checkpoint, source=spec.source)
        backbones[label] = backbone
        traced[label] = trace(backbone)
        log.info("loaded %s as %s", spec.name, label)

    return traced, backbones


def build_streams(cfg, models: dict[str, object], backbones: dict[str, object]):
    """Activation sources over the training and evaluation splits.

    One loader per split, shared by every model: each image is decoded, resized
    and cropped once, and each model applies its own normalisation to it before
    reading it. No model is fed another model's preprocessing.

    The evaluation source adopts the training source's scales rather than
    measuring its own. Two sets of scalars would mean the two were measured in
    different units, and every evaluation number would be off by a factor
    nobody recorded.

    Args:
        cfg: the run configuration.
        models: traced backbones, which is what activations are extracted from.
        backbones: the same models untraced, which is where the preprocessing
            comes from, since tracing does not carry it.

    Returns:
        ``(training, evaluation, eval_loader)``. The loader yields images in
        ``[0, 1]``, before any model's normalisation.
    """
    transform = shared_transform(backbones)
    normalizers = {label: normalizer_for(backbone) for label, backbone in backbones.items()}
    batch_size = cfg.activations.extraction_batch_size

    train_loader = build_loader(cfg, build_dataset(cfg, cfg.dataset.split, transform),
                                batch_size, shuffle=True)
    eval_loader = build_loader(cfg, build_dataset(cfg, cfg.dataset.eval_split, transform),
                               batch_size, shuffle=False)

    training = build_source(cfg, models, train_loader, normalizers)
    evaluation = build_source(cfg, models, eval_loader, normalizers)
    evaluation.set_scales(training.scales())

    return training, evaluation, eval_loader


def held_out(evaluation, cfg):
    """The evaluation tokens the held-out metrics read.

    With ``eval.batches`` unset, every token of the evaluation split exactly
    once. With a number, that many batches from the shuffled stream, which is
    what a generated control, having no split to exhaust, has to use.
    """
    if cfg.eval.batches is None:
        return evaluation.single_pass()
    return evaluation.batches()


def resolve_linear_fit(cfg) -> float:
    """How much of the target a linear map reaches at this run's depth.

    The reconstruction gate asks for a share of this, so it has to be the
    number for the pair this run actually trains at rather than a fixed one.
    Two cases:

    A coder reproducing its own input is judged against one. The best linear
    map from a layer to itself is the identity, which reconstructs it exactly,
    so there is nothing to look up and nothing a sweep could add.

    A coder writing into another model's activation is judged against what the
    sweep measured for that pair. Anything else would compare a coder against a
    depth it was not trained at.

    Returns:
        The fit, for ``cfg.eval.linear_fit``.

    Raises:
        ValueError: if the sweep found nothing to stitch at this depth, since
            a share of nothing is not a threshold and the run would be
            measuring a dictionary that describes nothing.
        KeyError: if the pair is absent from the ranking file.
    """
    source_key, target_key = resolve_layers(cfg)

    if source_key == target_key:
        return 1.0

    if not cfg.layer_pairs.ranking_file:
        log.warning("no layer_pairs.ranking_file, so the reconstruction gate uses "
                    "the configured eval.linear_fit of %g", cfg.eval.linear_fit)
        return cfg.eval.linear_fit

    fit = fit_for(Path(cfg.layer_pairs.ranking_file), source_key, target_key)
    if fit <= 0:
        raise ValueError(
            f"a linear map from {source_key} to {target_key} explains {fit:.4f} "
            f"of the target, so there is nothing to stitch at this depth and "
            f"nothing for a coder to be judged against")
    return fit


def build_gaussian_streams(cfg):
    """Activation sources drawing from statistics instead of from images.

    The control. No backbones are loaded and no images are read: both streams
    are Gaussian, matched to the real activations the sweep measured at this
    depth, on the corresponding split. The evaluation stream adopts the
    training stream's scales for the same reason the real one does, so the two
    are in one set of units.

    Returns:
        ``(training, evaluation, None)``. The third is the image loader a real
        run uses for substitution, which has no counterpart here: there are no
        images, and no model to put a reconstruction back into.
    """
    keys = list(dict.fromkeys(resolve_layers(cfg)))

    training = GaussianActivations(
        cfg, load_moments(moments_path(cfg.layer_pairs.ranking_file, cfg.dataset.split),
                          cfg.train.device), keys)
    evaluation = GaussianActivations(
        cfg, load_moments(moments_path(cfg.layer_pairs.ranking_file, cfg.dataset.eval_split),
                          cfg.train.device), keys)
    evaluation.set_scales(training.scales())

    return training, evaluation, None


def resolve_baseline(cfg, source_key: str, target_key: str, l0: float) -> dict[str, float]:
    """What a fixed basis of the same size per token reaches at this depth.

    A coder spending ``l0`` features per token is only worth its machinery if a
    rank-``l0`` linear map does worse. Computed from the sums the sweep saved,
    so it costs a solve rather than a pass over the data, and fitted and scored
    on the same two splits the coder was.

    Returns:
        The baseline fields, plus the coder's score over the baseline's. Empty
        when no sweep ranking is configured, since there are no sums to read.
    """
    if not cfg.layer_pairs.ranking_file:
        log.warning("no layer_pairs.ranking_file, so no matched-rank baseline")
        return {}

    try:
        moments = load_moments(
            moments_path(cfg.layer_pairs.ranking_file, cfg.dataset.split), cfg.train.device)
        held_out = load_moments(
            moments_path(cfg.layer_pairs.ranking_file, cfg.dataset.eval_split),
            cfg.train.device)
    except FileNotFoundError as error:
        # A ranking written before the sums were kept. The run is still valid;
        # it simply has no baseline until the sweep is run again.
        log.warning("no matched-rank baseline: %s", error)
        return {}

    return baseline_from_moments(moments, source_key, target_key, l0,
                                 ridge=cfg.sweep.ridge, held_out=held_out)


def resolve_baseline_map(cfg, source_key: str, target_key: str,
                         rank: float | None) -> LinearStitch | None:
    """The baseline as something the substitution measurement can run.

    Explained variance says how much of the target the baseline reproduces.
    It does not say whether what it reproduces is what the rest of the model
    reads, which is the same distinction agreement draws for the coder. This
    gives agreement a reference, so a coder preserving some share of the
    model's predictions can be read against what a fixed basis of the same
    cost per token preserves at the same depth.

    Args:
        rank: ``baseline_rank`` from the baseline already resolved for this
            run, so both describe one map. None or zero when there was no
            baseline, in which case there is no map either.

    Returns:
        The map as a module, or None when this run has no baseline.
    """
    if not rank:
        return None

    try:
        moments = load_moments(
            moments_path(cfg.layer_pairs.ranking_file, cfg.dataset.split),
            cfg.train.device)
    except FileNotFoundError as error:
        log.warning("no baseline to substitute: %s", error)
        return None

    weight, bias = map_from_moments(moments, source_key, target_key,
                                    int(rank), ridge=cfg.sweep.ridge)
    return LinearStitch(weight, bias)


def build_halves(cfg, models: dict[str, object], backbones: dict[str, object]):
    """The parts of the model above and below the cut, for substitution.

    The upper half comes from the model the coder reads. The lower half comes
    from the model it reconstructs, which is the same one when the coder
    reproduces its own input and a different one otherwise. Each upper half
    starts with its own model's normalisation, so both take the images the
    shared loader yields, in ``[0, 1]``.

    Returns:
        ``(upper, lower, reference_upper)``. The third is the target model's own
        upper half, and is None when the two halves already come from one model.
        It exists so that the unmodified prediction is the target model cut and
        rejoined, rather than the source model's activation handed to the target
        model's layers, which is not a model and predicts at chance.
    """
    from torch import nn

    from stitch.models import downstream, upstream

    source_key, target_key = resolve_layers(cfg)
    source_label, source_node = parse_layer_key(source_key)
    target_label, target_node = parse_layer_key(target_key)

    upper = nn.Sequential(normalizer_for(backbones[source_label]),
                          upstream(models[source_label], source_node))
    lower = downstream(models[target_label], target_node)
    reference_upper = (None if source_label == target_label
                       else nn.Sequential(normalizer_for(backbones[target_label]),
                                          upstream(models[target_label], target_node)))

    return upper, lower, reference_upper


# ----------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------

def run(cfg, resume: Path | None = None) -> dict:
    """One experiment, start to finish.

    Returns:
        A summary of what the run produced, also written to the run directory.
    """
    from stitch.logging import get_logger, install_crash_handler, setup_logging

    set_seed(cfg.train.seed)

    # The run's identity is fixed here, before anything can change the
    # configuration. Opening the dataset writes the class count it found back
    # into cfg, and the hash covers every field, so a name computed later in
    # this function names a different run than the directory being written to.
    name, config_hash = cfg.run_name(), cfg.hash()

    logger = get_logger(cfg)
    logger.start_run(name)
    run_dir = Path(logger.run_dir)

    setup_logging(run_dir, console=True)
    install_crash_handler(run_dir, crash_dir=Path(cfg.logging.run_root) / "crashes",
                          logger=logger, context={"hash": config_hash})

    # Cases 3 and 4 take their loss at B's output, on whole images, and have a
    # path of their own from here.
    if cfg.objective in ("case3", "case4"):
        return run_through_b(cfg, resume, logger, run_dir, name, config_hash)

    # What the reconstruction gate judges this coder against. Resolved after
    # the identity is pinned, because it is already determined by the ranking
    # file and the layer pair, both of which the hash covers. Putting it in the
    # hash as well would rename every run whenever a sweep was repeated.
    cfg.eval.linear_fit = resolve_linear_fit(cfg)
    log.info("judged against %g of a linear fit of %g",
             cfg.eval.fit_fraction, cfg.eval.linear_fit)

    for note in cfg.pending_decisions():
        log.warning("pending: %s", note)

    logger.log_params(cfg.flat())
    logger.log_dict({"hash": config_hash, "pending": cfg.pending_decisions()}, "config.json")

    synthetic = cfg.activations.mode == "gaussian"
    if synthetic:
        models = {}
        training, evaluation, eval_loader = build_gaussian_streams(cfg)
    else:
        models, backbones = load_models(cfg)
        training, evaluation, eval_loader = build_streams(cfg, models, backbones)

    source_key, target_key = resolve_layers(cfg)
    widths = training.widths()
    centres = training.centres()
    coder, tracker = build_coder(cfg, widths[source_key], widths[target_key],
                                 b_pre_init=centres[source_key],
                                 b_d_init=centres[target_key])

    scales = training.scales()
    logger.log_dict(scales, "scales.json")
    logger.log_dict({key: value.tolist() for key, value in centres.items()},
                    "centres.json")

    def hook(current, step):
        return evaluate(current, held_out(evaluation, cfg), source_key, target_key,
                        cfg, cfg.train.device)

    final = train(cfg, training, coder, tracker, logger, run_dir,
                  evaluate=hook, resume=resume)

    # Held-out metrics and the gates, on a coder that has finished training.
    # These carry the linear fit the coder was judged against and the ratio
    # between the two, so the summary records the comparison and not only the
    # side of it the coder produced.
    held_out_metrics = evaluate(coder, held_out(evaluation, cfg), source_key, target_key,
                                cfg, cfg.train.device)
    logger.log_metrics(held_out_metrics, step=int(final.get("tokens", 0)))

    # What the evaluation window cannot say. It reads a few hundred thousand
    # tokens, so a feature rarer than that reads there as one that never fired,
    # and a dictionary that is merely under-sampled looks like a dictionary
    # that is unused. The tracker watched every step. Silent to it means silent
    # for longer than its window, which is a far stronger claim.
    train_dead = {"train_dead": tracker.dead_fraction}
    logger.log_metrics(train_dead, step=int(final.get("tokens", 0)))

    # The same silent share read over a much wider window, so the pair of
    # numbers shows that the first is a statement about the evaluation window
    # rather than about the dictionary. Reported and nothing more: the gate,
    # the frequencies below and everything downstream keep the narrow window.
    wider = silent_at_wider_window(coder, evaluation.batches(), source_key,
                                   cfg.eval.wider_tokens, cfg.train.device)
    logger.log_metrics(wider, step=int(final.get("tokens", 0)))

    # What a fixed basis of the same size per token reaches here, so the
    # dictionary is read against something rather than against nothing.
    baseline = resolve_baseline(cfg, source_key, target_key, held_out_metrics["eval_l0"])
    if baseline.get("baseline_explained_variance"):
        baseline["baseline_ratio"] = (held_out_metrics["eval_explained_variance"]
                                      / baseline["baseline_explained_variance"])
    logger.log_metrics(baseline, step=int(final.get("tokens", 0)))

    # The distribution behind eval_frequency_gini, kept because the shape is
    # the thing and a summary number cannot show it.
    frequencies = feature_frequencies(coder, held_out(evaluation, cfg), source_key,
                                      cfg.eval.batches, cfg.train.device)
    logger.log_dict({"frequencies": frequencies.tolist()}, "feature_frequencies.json")

    # The expensive one: does the model still work with the reconstruction in
    # place. Skipped for a control, where there are no images and no model to
    # put a reconstruction back into.
    substitution: dict[str, float] = {}
    if not synthetic:
        upper, lower, reference_upper = build_halves(cfg, models, backbones)
        substitution = substitution_accuracy(
            coder, upper, lower, eval_loader,
            scale_in=scales[source_key], scale_out=scales[target_key],
            max_images=cfg.eval.images, device=cfg.train.device,
            label_map=label_map_for(cfg, eval_loader.dataset),
            reference_upper=reference_upper,
            baseline=resolve_baseline_map(cfg, source_key, target_key,
                                          baseline.get("baseline_rank")))
        logger.log_metrics(substitution, step=int(final.get("tokens", 0)))

    summary = {"hash": config_hash, "run_name": name, "scales": scales,
               **final, **held_out_metrics, **train_dead, **wider, **baseline,
               **substitution}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.end_run()

    log.info("run complete: %s", run_dir)
    return summary


# ----------------------------------------------------------------------
# cases 3 and 4: the coder between A's upper half and B's lower half
# ----------------------------------------------------------------------

def match_b(logits, b_logits, labels):
    """Case 3: cross-entropy against B's own distribution, temperature 1."""
    from stitch.train import soft_cross_entropy

    return soft_cross_entropy(logits, torch.softmax(b_logits.float(), dim=-1))


def match_labels(label_map):
    """Case 4: cross-entropy against the true labels, in B's numbering.

    Args:
        label_map: the loader's class numbering into B's, on the device, or
            None when the two are the same.
    """
    def loss(logits, b_logits, labels):
        if label_map is not None:
            labels = label_map[labels]
        return torch.nn.functional.cross_entropy(logits.float(), labels)

    return loss


@dataclass
class ThroughB:
    """What a model between A's cut and B's is trained and measured with.

    Built once per run by ``prepare_through_b``. The coder of cases 3 and 4 and
    the linear connector it is judged against both use it, so the two are
    trained on the same images, through the same layers of B, against the same
    loss, and measured on the same held-out images.
    """

    cfg: Any
    models: dict
    backbones: dict
    normalizers: dict
    train_split: Any
    eval_loader: Any
    upper: Any
    lower: Any
    reference_upper: Any
    full_b: Any
    label_map: Any
    task_loss: Callable
    held_out_loss: str

    def training_data(self, scope) -> tuple[Any, int, Callable]:
        """The training images, the tokens in one, and how a batch of them is read.

        From the cache, which holds A's activation at the cut, B's logits and
        the label of every training image, written once for the execution; or,
        on the fly, the images themselves.
        """
        from stitch.activations import CachedImages, build_image_cache, cache_settings
        from stitch.data import SHARED_PREPARATION, data_config
        from stitch.train import cached_step_inputs, image_step_inputs

        cfg = self.cfg
        source_label, source_node = parse_layer_key(resolve_layers(cfg)[0])

        if cfg.activations.mode == "cached":
            preparation = data_config(self.backbones[source_label])
            settings = cache_settings(cfg, source_node,
                                      {key: preparation.get(key) for key in SHARED_PREPARATION})
            path = build_image_cache(scope.folder(cfg.activations.cache_dir), settings,
                                     self.upper, self.full_b,
                                     build_loader(cfg, self.train_split,
                                                  cfg.activations.extraction_batch_size,
                                                  shuffle=False),
                                     cfg.train.device)
            dataset = CachedImages(path)
            return dataset, dataset.manifest["activation_shape"][0], cached_step_inputs

        with torch.no_grad():
            per_image = self.upper(self.train_split[0][0][None].to(cfg.train.device)).shape[1]
        return (self.train_split, per_image,
                image_step_inputs(self.full_b if cfg.objective == "case3" else None))

    def forward_for(self, connector):
        """What the training step runs: the inputs to B's logits through ``connector``.

        From the cache, the connector and B's lower half. On the fly, the model
        merged by ``stitch``: A's upper half, the connector, B's lower half.
        """
        from torch import nn

        from stitch.models import stitch, trainable_parameters

        cfg = self.cfg
        if cfg.activations.mode == "cached":
            lower = self.lower

            def forward(activation):
                return lower(connector(activation))
            return forward

        source_key, target_key = resolve_layers(cfg)
        source_label, source_node = parse_layer_key(source_key)
        target_label, target_node = parse_layer_key(target_key)
        merged = stitch(trace(self.backbones[source_label]), source_node, connector,
                        trace(self.backbones[target_label]), target_node)
        stray = [parameter for parameter in trainable_parameters(merged)
                 if not parameter.startswith("connector.")]
        if stray:
            raise RuntimeError(f"backbone parameters left trainable: {stray[:5]}")
        return nn.Sequential(self.normalizers[source_label], merged).to(cfg.train.device).eval()

    def substitution(self, coder, scales: dict[str, float]) -> dict:
        """Held-out top-1, agreement and task loss with ``coder`` at the cut."""
        source_key, target_key = resolve_layers(self.cfg)
        return substitution_accuracy(
            coder, self.upper, self.lower, self.eval_loader,
            scale_in=scales[source_key], scale_out=scales[target_key],
            max_images=self.cfg.eval.images, device=self.cfg.train.device,
            label_map=self.label_map, reference_upper=self.reference_upper,
            task_loss=self.held_out_loss)


def prepare_through_b(cfg) -> ThroughB:
    """Load the models and build everything cases 3 and 4 train and measure with.

    Both backbones, the training split, the evaluation loader, A's upper half,
    B's lower half, B whole, all frozen and on the device, the label map, and
    the loss: case 3's against B's distribution, case 4's against the labels.
    """
    from torch import nn

    models, backbones = load_models(cfg)
    source_key, target_key = resolve_layers(cfg)
    target_label, _ = parse_layer_key(target_key)
    device = cfg.train.device

    transform = shared_transform(backbones)
    normalizers = {label: normalizer_for(backbone) for label, backbone in backbones.items()}
    train_split = build_dataset(cfg, cfg.dataset.split, transform)
    eval_loader = build_loader(cfg, build_dataset(cfg, cfg.dataset.eval_split, transform),
                               cfg.activations.extraction_batch_size, shuffle=False)

    upper, lower, reference_upper = build_halves(cfg, models, backbones)
    full_b = nn.Sequential(normalizers[target_label], backbones[target_label])
    frozen = [*models.values(), *backbones.values(), upper, lower, reference_upper, full_b]
    for module in frozen:
        if module is not None:
            module.requires_grad_(False)
    if any(parameter.requires_grad for module in frozen if module is not None
           for parameter in module.parameters()):
        raise RuntimeError("a backbone parameter is still trainable")
    upper.to(device).eval()
    lower.to(device).eval()
    full_b.to(device).eval()

    label_map = label_map_for(cfg, eval_loader.dataset)

    if cfg.objective == "case3":
        task_loss, held_out_loss = match_b, "distribution"
    else:
        # Training labels are the training split's numbering; a dataset that
        # numbers its classes differently from B trains on the wrong classes
        # unless they are translated.
        train_map = label_map_for(cfg, train_split)
        b_classes = getattr(backbones[target_label], "num_classes", None)
        if (not cfg.dataset.label_reference and b_classes is not None
                and len(train_split.classes) != b_classes):
            raise ValueError(
                f"the training split has {len(train_split.classes)} classes and B predicts "
                f"{b_classes}, with no translation between them; set dataset.label_reference")
        task_loss = match_labels(None if train_map is None else train_map.to(device))
        held_out_loss = "labels"

    return ThroughB(cfg=cfg, models=models, backbones=backbones, normalizers=normalizers,
                    train_split=train_split, eval_loader=eval_loader, upper=upper,
                    lower=lower, reference_upper=reference_upper, full_b=full_b,
                    label_map=label_map, task_loss=task_loss, held_out_loss=held_out_loss)


def run_through_b(cfg, resume, logger, run_dir: Path, name: str, config_hash: str) -> dict:
    """A run of case 3 or case 4, after the run directory and logging are set up.

    The coder reads A at the cut, in case 2's units, and writes into B at the
    same depth; the loss is taken at B's output and reaches the coder through
    B's lower half. On the fly, training runs the model merged by ``stitch``;
    from the cache, which holds A's activation at the cut, it runs the coder
    and B's lower half. ``activations.mode`` chooses.

    The scales and centres are measured exactly as case 2 measures them, from
    the opening tokens of the same seeded stream, so the coder starts where
    case 2's does and works in the same units.

    The coder is judged against a linear connector trained the same way at the
    same depth: its held-out top-1 over the connector's is ``linear_ratio``,
    which the ``reconstructs`` gate reads. The connector is loaded from
    ``baselines/runs/``, or trained there first by the first run that needs it.
    """
    from baselines.linear import connector_for, linear_metrics
    from stitch.activations import OnTheFlyActivations, execution_cache_scope, images_per_step
    from stitch.evaluate import check_gates, sparsity_metrics
    from stitch.train import CoderConnector, train_images

    for note in cfg.pending_decisions():
        log.warning("pending: %s", note)

    logger.log_params(cfg.flat())
    logger.log_dict({"hash": config_hash, "pending": cfg.pending_decisions()}, "config.json")

    device = cfg.train.device
    parts = prepare_through_b(cfg)
    source_key, target_key = resolve_layers(cfg)
    batch_size = cfg.activations.extraction_batch_size

    tokens = OnTheFlyActivations(cfg, parts.models,
                                 build_loader(cfg, parts.train_split, batch_size, shuffle=True),
                                 parts.normalizers)
    held_out_tokens = OnTheFlyActivations(cfg, parts.models, parts.eval_loader,
                                          parts.normalizers)
    held_out_tokens.set_scales(tokens.scales())

    widths, centres, scales = tokens.widths(), tokens.centres(), tokens.scales()
    coder, tracker = build_coder(cfg, widths[source_key], widths[target_key],
                                 b_pre_init=centres[source_key],
                                 b_d_init=centres[target_key])
    logger.log_dict(scales, "scales.json")
    logger.log_dict({key: value.tolist() for key, value in centres.items()},
                    "centres.json")

    connector = CoderConnector(coder, scales[source_key], scales[target_key])

    with execution_cache_scope() as scope:
        dataset, per_image, step_inputs = parts.training_data(scope)

        linear = connector_for(parts, dataset, per_image, step_inputs)

        def measure(current) -> dict:
            metrics = sparsity_metrics(current, held_out(held_out_tokens, cfg), source_key,
                                       cfg.eval.batches, device)
            substitution = parts.substitution(current, scales)
            reading = linear_metrics(substitution["substituted_top1"], linear)
            gates = check_gates({**metrics, "linear_ratio": reading["linear_ratio"]},
                                cfg, current.d_out)
            metrics.update({f"gate_{gate}": float(value) for gate, value in gates.items()})
            metrics.update(substitution)
            metrics.update(reading)
            return metrics

        forward = parts.forward_for(connector)
        loader = build_loader(cfg, dataset, images_per_step(cfg.train.token_batch, per_image),
                              shuffle=True)

        final = train_images(cfg, loader, step_inputs, forward, connector, parts.task_loss,
                             tracker, tokens_per_image=per_image, scales=scales,
                             logger=logger, run_dir=run_dir,
                             evaluate=lambda current, step: measure(current),
                             resume=resume)

    step = int(final.get("tokens", 0))
    held_out_metrics = measure(coder)
    logger.log_metrics(held_out_metrics, step=step)

    train_dead = {"train_dead": tracker.dead_fraction}
    logger.log_metrics(train_dead, step=step)

    wider = silent_at_wider_window(coder, held_out_tokens.batches(), source_key,
                                   cfg.eval.wider_tokens, device)
    logger.log_metrics(wider, step=step)

    frequencies = feature_frequencies(coder, held_out(held_out_tokens, cfg), source_key,
                                      cfg.eval.batches, device)
    logger.log_dict({"frequencies": frequencies.tolist()}, "feature_frequencies.json")

    summary = {"hash": config_hash, "run_name": name, "scales": scales,
               **final, **held_out_metrics, **train_dead, **wider}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.end_run()

    log.info("run complete: %s", run_dir)
    return summary


def tokens_per_image(model_cfg) -> int | None:
    """Tokens in one image's activation, from the architecture alone, or None.

    Builds the model without its weights. None for a model that is not a timm
    vision transformer, whose token count is then known only once a run starts.
    """
    if model_cfg.source != "timm":
        return None
    import timm

    model = timm.create_model(model_cfg.name, pretrained=False)
    patches = getattr(getattr(model, "patch_embed", None), "num_patches", None)
    if patches is None:
        return None
    return patches + getattr(model, "num_prefix_tokens", 0)


def describe(cfg) -> str:
    """What a run would do, without doing any of it."""
    source_key, target_key = resolve_layers(cfg)
    steps = -(-cfg.train.tokens // cfg.train.token_batch)
    budget = (f"{cfg.train.tokens:,} tokens, {steps:,} steps "
              f"of {cfg.train.token_batch:,}")

    # What the coder produces and what it is held to. Cases 3 and 4 write into
    # B at the cut and are trained against B's output, with no explained
    # variance for the reconstruction gate to judge.
    produces = f"reconstructs      {target_key}"
    judged = (f"judged against    {cfg.eval.fit_fraction:g} of a linear fit of "
              f"{cfg.eval.linear_fit:g}")
    if cfg.objective == "case3":
        produces = f"writes into       {target_key}"
        judged = "trained against   B's output distribution, at temperature 1"
    elif cfg.objective == "case4":
        produces = f"writes into       {target_key}"
        judged = "trained against   the true labels, in B's numbering"

    # Cases 3 and 4 step on whole images, as many as come nearest token_batch.
    if cfg.objective in ("case3", "case4"):
        from stitch.activations import images_per_step

        per_image = tokens_per_image(cfg.models.a)
        if per_image is None:
            budget = (f"{cfg.train.tokens:,} tokens, in whole images nearest "
                      f"{cfg.train.token_batch:,} tokens per step")
        else:
            images = images_per_step(cfg.train.token_batch, per_image)
            steps = -(-cfg.train.tokens // (images * per_image))
            budget = (f"{cfg.train.tokens:,} tokens, {steps:,} steps "
                      f"of {images} images, {images * per_image:,} tokens")

    lines = [
        f"objective         {cfg.objective}",
        f"run name          {cfg.run_name()}",
        f"hash              {cfg.hash()}",
        f"dataset           {cfg.dataset.name} at {cfg.dataset.root or '(unset)'}"
        + ("   (unused: tokens are generated)" if cfg.activations.mode == "gaussian" else ""),
        f"reads             {source_key}",
        produces,
        f"activations       {cfg.activations.mode}, scaling {cfg.activations.scaling}",
        f"dictionary        {cfg.coder.expansion}x, {cfg.coder.sparsity.mode} sparsity",
        judged,
        f"budget            {budget}",
        f"device            {cfg.train.device}, {cfg.train.dtype}",
    ]
    pending = cfg.pending_decisions()
    if pending:
        lines.append("")
        lines.append("pending decisions:")
        lines.extend(f"  {note}" for note in pending)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Usage:
        python scripts/run.py --config configs/case1_smoke.yaml
        python scripts/run.py --config configs/case1_smoke.yaml --set train.seed=1
        python scripts/run.py --config configs/case1_smoke.yaml --dry-run
    """
    parser = argparse.ArgumentParser(description="Train one sparse coder.")
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML file. Omitted, the defaults are used")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="override one setting, repeatable")
    parser.add_argument("--resume", type=Path, default=None,
                        help="checkpoint to continue from")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would happen and stop")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config, args.overrides)
    print(describe(cfg))

    if args.dry_run:
        return 0

    if not torch.cuda.is_available() and cfg.train.device.startswith("cuda"):
        raise SystemExit("train.device asks for cuda, which is not available here")

    run(cfg, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
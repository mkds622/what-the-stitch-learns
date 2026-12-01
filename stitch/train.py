"""The training loop.

Pulls token batches from an activation source, takes an optimiser step for each
one, and stops when the token budget is spent. Everything it needs is passed
in, so the same loop trains every objective and the only thing that changes
between them is which layer is the input and which is the target.

Four calls happen around each step, in this order, and the order is not
incidental:

    loss.backward()
    coder.project_decoder_gradient()   # drop the part that changes vector length
    optimiser.step()
    coder.normalize_decoder_columns()  # return the vectors to unit length

Without the projection the optimiser proposes a step the renormalisation then
partly discards, and with momentum the discarded part accumulates in the
optimiser's state.

Checkpoints hold everything needed to continue: the coder, the optimiser, the
dead feature counts, the step reached and the activation scales. A resumed run
is the same run, not a new one that happens to start from the same weights.
"""

from __future__ import annotations

import logging
import math
import random
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch
from torch import nn

from stitch.coder import (
    DeadFeatureTracker, SparseCoder, compute_loss, task_auxiliary_loss,
)

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# setup
# ----------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed every generator a run draws from.

    The comparison between objectives is read against the spread between runs
    that differ by seed alone, so a seed has to control everything that varies.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_layers(cfg) -> tuple[str, str]:
    """Which layer the coder reads and which it reconstructs.

    One layer means the coder reproduces its own input. Two mean the first is
    read and the second is the target, in that order.

    Raises:
        ValueError: on any other number, which would leave the target ambiguous.
    """
    layers = cfg.activations.layers
    if len(layers) == 1:
        return layers[0], layers[0]
    if len(layers) == 2:
        return layers[0], layers[1]
    raise ValueError(
        f"activations.layers must hold one or two entries, got {len(layers)}: {layers}")


def build_optimizer(cfg, coder: SparseCoder) -> torch.optim.Optimizer:
    """The optimiser named in the configuration.

    Raises:
        ValueError: on an unknown name.
    """
    name = cfg.train.optimizer.lower()
    if name == "adam":
        return torch.optim.Adam(coder.parameters(), lr=cfg.train.lr)
    if name == "adamw":
        return torch.optim.AdamW(coder.parameters(), lr=cfg.train.lr)
    raise ValueError(f"unknown train.optimizer {cfg.train.optimizer!r}, expected adam or adamw")


# ----------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------

def save_checkpoint(path: Path, step: int, tokens: int, coder: SparseCoder,
                    tracker: DeadFeatureTracker, optimiser: torch.optim.Optimizer,
                    scales: dict[str, float]) -> None:
    """Write everything needed to continue this run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "step": step,
        "tokens": tokens,
        "coder": coder.state_dict(),
        "tracker": tracker.state_dict(),
        "optimizer": optimiser.state_dict(),
        "scales": scales,
    }, path)


def load_checkpoint(path: Path, coder: SparseCoder, tracker: DeadFeatureTracker,
                    optimiser: torch.optim.Optimizer) -> tuple[int, int]:
    """Restore a run from a checkpoint.

    Returns:
        ``(step, tokens)`` reached when it was written.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    coder.load_state_dict(state["coder"])
    tracker.load_state_dict(state["tracker"])
    optimiser.load_state_dict(state["optimizer"])
    return state["step"], state["tokens"]


def prune_checkpoints(directory: Path, keep: int) -> list[Path]:
    """Delete all but the newest few, so a long run does not fill the disk.

    A coder at the usual width is a few hundred megabytes, and a run writes one
    every few thousand steps. A keep of zero keeps all of them, since keeping
    none would throw away the one the run finished at.

    Returns:
        The checkpoints that remain, oldest first.
    """
    existing = sorted(directory.glob("step_*.pt"))
    if keep > 0:
        for path in existing[:-keep]:
            path.unlink()
    return sorted(directory.glob("step_*.pt"))


# ----------------------------------------------------------------------
# the loop
# ----------------------------------------------------------------------

def train(cfg, source, coder: SparseCoder, tracker: DeadFeatureTracker,
          logger, run_dir: Path,
          evaluate: Callable[[SparseCoder, int], dict] | None = None,
          resume: Path | None = None) -> dict:
    """Train one coder until the token budget is spent.

    Args:
        cfg: the run configuration.
        source: an activation source, supplying token batches and its scales.
        coder: the coder to train.
        tracker: its dead feature tracker.
        logger: anything with ``log_metrics(dict, step)``.
        run_dir: where checkpoints go.
        evaluate: called every ``train.eval_every`` steps with the coder and the
            step, returning metrics to log. Left out, nothing is evaluated
            during training.
        resume: a checkpoint to continue from.

    Returns:
        The metrics from the final step.
    """
    device = torch.device(cfg.train.device)
    coder.to(device)
    tracker.to(device)

    optimiser = build_optimizer(cfg, coder)

    # Parameters stay in float32 whatever train.dtype says. Half precision is a
    # property of the arithmetic, not of the weights; keeping master weights in
    # half loses updates smaller than the gap between representable values.
    half = cfg.train.dtype == "float16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=half)

    step, tokens = 0, 0
    if resume is not None:
        step, tokens = load_checkpoint(resume, coder, tracker, optimiser)
        log.info("resumed from %s at step %d", resume, step)

    source_key, target_key = resolve_layers(cfg)
    total_steps = math.ceil(cfg.train.tokens / cfg.train.token_batch)
    checkpoints = run_dir / "checkpoints"

    # Resolved once here rather than per step. A fraction of the dictionary,
    # which is the pool the auxiliary loss selects dead slots out of.
    aux_k = max(1, round(cfg.coder.dead_features.aux_k_frac * coder.d_latent))

    log.info("training %d steps of %d tokens, reading %s, reconstructing %s",
             total_steps, cfg.train.token_batch, source_key, target_key)

    metrics: dict[str, float] = {}
    batches: Iterator = source.batches()

    try:
        while step < total_steps:
            batch = next(batches)
            x = batch[source_key].to(device, non_blocking=True)
            target = batch[target_key].to(device, non_blocking=True)

            optimiser.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                loss, metrics = compute_loss(
                    coder, x, target, cfg.coder.sparsity.coeff,
                    tracker=tracker,
                    aux_coeff=cfg.coder.dead_features.aux_loss_coeff,
                    aux_k=aux_k,
                )

            scaler.scale(loss).backward()

            # Unscaled first, so the projection and the clip see true gradients.
            scaler.unscale_(optimiser)
            coder.project_decoder_gradient()
            if cfg.train.grad_clip is not None:
                grad_norm = nn.utils.clip_grad_norm_(coder.parameters(), cfg.train.grad_clip)
                metrics["grad_norm"] = float(grad_norm)

            scaler.step(optimiser)
            scaler.update()
            coder.normalize_decoder_columns()

            step += 1
            tokens += x.shape[0]

            if step % cfg.train.log_every == 0 or step == total_steps:
                metrics["tokens"] = float(tokens)
                metrics["dead_fraction"] = tracker.dead_fraction
                logger.log_metrics(metrics, step=step)

            if evaluate is not None and step % cfg.train.eval_every == 0:
                logger.log_metrics(evaluate(coder, step), step=step)

            if step % cfg.train.checkpoint_every == 0:
                save_checkpoint(checkpoints / f"step_{step:09d}.pt", step, tokens,
                                coder, tracker, optimiser, source.scales())
                prune_checkpoints(checkpoints, cfg.train.keep_checkpoints)
    finally:
        # Generators hold the loader open, and a loader with workers holds
        # processes open. Closing here covers the crash as well as the finish.
        batches.close()

    save_checkpoint(checkpoints / f"step_{step:09d}.pt", step, tokens,
                    coder, tracker, optimiser, source.scales())
    prune_checkpoints(checkpoints, cfg.train.keep_checkpoints)

    log.info("finished at step %d, %d tokens, mse %.5f, l0 %.1f, dead %.1f%%",
             step, tokens, metrics.get("mse", float("nan")),
             metrics.get("l0", float("nan")), 100 * tracker.dead_fraction)
    return metrics


# ----------------------------------------------------------------------
# the loop for cases 3 and 4: whole images, a loss at B's output
#
# Each step is a batch of whole images. The coder reads A's activation at the
# cut, scaled as in case 2, and its output, scaled back, goes into B's lower
# half. The loss is taken at B's output, and its gradient reaches the coder
# through B's lower half. Both backbones are frozen; only the coder trains.
#
# The same step serves both ways of supplying A's activation: computed from
# the images, or read from the cache. Where it comes from is the caller's
# ``step_inputs``.
#
# The auxiliary term fits the dead features to the task loss's gradient with
# respect to the reconstruction, taken from the main backward pass, so B's
# lower half is not run backward a second time.
# ----------------------------------------------------------------------

def cached_step_inputs(batch, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A batch read from the image cache, on the device."""
    activation, b_logits, labels = batch
    return (activation.to(device, non_blocking=True).float(),
            b_logits.to(device, non_blocking=True).float(),
            labels.to(device, non_blocking=True))


def image_step_inputs(upper: nn.Module, full_b: nn.Module) -> Callable:
    """Batches of images, with A's activation and B's logits computed from them.

    Args:
        upper: images in ``[0, 1]`` to A's activation at the cut, frozen.
        full_b: images in ``[0, 1]`` to B's logits, frozen.
    """
    def step_inputs(batch, device):
        images, labels = batch
        images = images.to(device, non_blocking=True)
        with torch.no_grad():
            activation = upper(images)
            b_logits = full_b(images)
        return activation.float(), b_logits.float(), labels.to(device, non_blocking=True)

    return step_inputs


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a distribution, averaged over images, in float32."""
    return -(target * torch.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()


def train_images(cfg, loader, step_inputs: Callable, task_loss: Callable,
                 coder: SparseCoder, tracker: DeadFeatureTracker, lower: nn.Module,
                 scale_in: float, scale_out: float, tokens_per_image: int,
                 scales: dict[str, float], logger, run_dir: Path,
                 evaluate: Callable[[SparseCoder, int], dict] | None = None,
                 resume: Path | None = None) -> dict:
    """Train one coder through B's lower half until the token budget is spent.

    Args:
        cfg: the run configuration.
        loader: shuffled batches of whole images, or of their cache entries.
        step_inputs: one batch to ``(activation, b_logits, labels)`` on the
            device: A's activation at the cut, ``(images, tokens, width)``,
            unscaled, B's logits on the same images, and their labels.
        task_loss: ``(logits, b_logits, labels)`` to the loss.
        coder: the coder to train.
        tracker: its dead feature tracker.
        lower: B's lower half, frozen.
        scale_in: the scalar A's activation is multiplied by for the coder.
        scale_out: the scalar the coder's output is divided by for B.
        tokens_per_image: tokens in one image's activation.
        scales: recorded in every checkpoint.
        logger: anything with ``log_metrics(dict, step)``.
        run_dir: where checkpoints go.
        evaluate: called every ``train.eval_every`` steps.
        resume: a checkpoint to continue from.

    Returns:
        The metrics from the final step.
    """
    device = torch.device(cfg.train.device)
    coder.to(device)
    tracker.to(device)
    lower.to(device).eval()

    optimiser = build_optimizer(cfg, coder)
    half = cfg.train.dtype == "float16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=half)

    step, tokens = 0, 0
    if resume is not None:
        step, tokens = load_checkpoint(resume, coder, tracker, optimiser)
        log.info("resumed from %s at step %d", resume, step)

    tokens_per_step = loader.batch_size * tokens_per_image
    total_steps = math.ceil(cfg.train.tokens / tokens_per_step)
    checkpoints = run_dir / "checkpoints"

    aux_coeff = cfg.coder.dead_features.aux_loss_coeff
    aux_k = max(1, round(cfg.coder.dead_features.aux_k_frac * coder.d_latent))
    use_aux = aux_coeff > 0.0 and aux_k > 0

    log.info("training %d steps of %d images, %d tokens each",
             total_steps, loader.batch_size, tokens_per_step)

    def endless():
        while True:
            yield from loader

    metrics: dict[str, float] = {}
    batches = endless()

    try:
        while step < total_steps:
            activation, b_logits, labels = step_inputs(next(batches), device)
            images, length, width = activation.shape

            optimiser.zero_grad(set_to_none=True)

            # Read before the update, as in compute_loss: dead going into this
            # batch, not after it.
            dead = tracker.dead_mask.clone() if use_aux else None

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                reconstruction, latents, pre = coder(
                    activation.reshape(-1, width) * scale_in, return_pre_activations=True)
                tracker.update(latents)
                if use_aux:
                    reconstruction.retain_grad()
                logits = lower((reconstruction / scale_out).reshape(images, length, -1))
                task = task_loss(logits, b_logits, labels)

            scaler.scale(task).backward(retain_graph=use_aux)

            aux = torch.zeros((), device=device)
            if use_aux:
                gradient = reconstruction.grad.float() / scaler.get_scale()
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                    aux = task_auxiliary_loss(coder, pre, dead, aux_k, gradient)
                # A constant zero when nothing is dead, with nothing to fit.
                if aux.requires_grad:
                    scaler.scale(aux_coeff * aux).backward()

            scaler.unscale_(optimiser)
            coder.project_decoder_gradient()
            grad_norm = None
            if cfg.train.grad_clip is not None:
                grad_norm = nn.utils.clip_grad_norm_(coder.parameters(), cfg.train.grad_clip)

            scaler.step(optimiser)
            scaler.update()
            coder.normalize_decoder_columns()

            step += 1
            tokens += images * length

            if step % cfg.train.log_every == 0 or step == total_steps:
                with torch.no_grad():
                    metrics = {
                        "loss": float(task) + aux_coeff * float(aux),
                        "task_loss": float(task),
                        "aux_loss": float(aux),
                        "l0": float((latents > 0).float().sum(dim=-1).mean()),
                        "tokens": float(tokens),
                        "dead_fraction": tracker.dead_fraction,
                    }
                    if grad_norm is not None:
                        metrics["grad_norm"] = float(grad_norm)
                    # How large the dead features' pre-activations are against
                    # the smallest one TopK keeps: the auxiliary term exists to
                    # close that gap.
                    if coder.sparsity == "topk":
                        metrics["topk_kth_preactivation"] = float(
                            pre.float().topk(coder.k, dim=-1).values[:, -1].mean())
                    if use_aux and bool(dead.any()):
                        count = min(aux_k, int(dead.sum()))
                        metrics["aux_dead_preactivation"] = float(
                            pre.float().masked_fill(~dead, float("-inf"))
                            .topk(count, dim=-1).values.mean())
                logger.log_metrics(metrics, step=step)

            if evaluate is not None and step % cfg.train.eval_every == 0:
                logger.log_metrics(evaluate(coder, step), step=step)

            if step % cfg.train.checkpoint_every == 0:
                save_checkpoint(checkpoints / f"step_{step:09d}.pt", step, tokens,
                                coder, tracker, optimiser, scales)
                prune_checkpoints(checkpoints, cfg.train.keep_checkpoints)
    finally:
        batches.close()

    save_checkpoint(checkpoints / f"step_{step:09d}.pt", step, tokens,
                    coder, tracker, optimiser, scales)
    prune_checkpoints(checkpoints, cfg.train.keep_checkpoints)

    log.info("finished at step %d, %d tokens, task loss %.5f, l0 %.1f, dead %.1f%%",
             step, tokens, metrics.get("task_loss", float("nan")),
             metrics.get("l0", float("nan")), 100 * tracker.dead_fraction)
    return metrics
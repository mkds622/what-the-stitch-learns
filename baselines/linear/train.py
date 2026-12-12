"""Training the linear connector.

The loop of ``stitch.train.train_images`` with a linear map in the coder's
place: the same batches of whole images, the same pass through B's layers
after the cut, the same loss, optimiser, half precision and gradient clip. The
coder's own machinery, the dead feature tracker, the auxiliary term and the
decoder normalisation, has no counterpart in a linear map and is left out.

The budget is the configuration's token budget, at most. Every
``train.eval_every`` steps the connector is measured on the held-out images,
and training stops once the held-out task loss has gone ``patience``
measurements in a row without improving on the best by more than
``tolerance`` of it. The weights kept are the ones from the best measurement.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from baselines.linear.connector import LinearConnector
from stitch.train import build_optimizer

log = logging.getLogger(__name__)


def train_connector(cfg, connector: LinearConnector, loader, step_inputs: Callable,
                    forward: Callable, task_loss: Callable, tokens_per_image: int,
                    measure: Callable[[LinearConnector], dict], folder: Path,
                    patience: int, tolerance: float) -> dict:
    """Train one linear connector until its held-out loss settles or the budget is spent.

    Args:
        cfg: the configuration, for the budget and the optimisation settings.
        connector: the map to train.
        loader: shuffled batches of whole images, or of their cache entries.
        step_inputs: one batch to ``(inputs, b_logits, labels)`` on the device.
        forward: ``inputs`` to B's logits through ``connector``.
        task_loss: ``(logits, b_logits, labels)`` to the loss.
        tokens_per_image: tokens in one image's activation.
        measure: the connector to its held-out readings, holding at least
            ``substituted_top1`` and ``eval_task_loss``.
        folder: where ``metrics.jsonl`` is written.
        patience: measurements without improvement before stopping.
        tolerance: the share of the best loss an improvement has to exceed.

    Returns:
        The readings of the best measurement and where training stopped.
    """
    device = torch.device(cfg.train.device)
    connector.to(device)

    optimiser = build_optimizer(cfg, connector)
    half = cfg.train.dtype == "float16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=half)

    tokens_per_step = loader.batch_size * tokens_per_image
    total_steps = math.ceil(cfg.train.tokens / tokens_per_step)

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    metrics_file = (folder / "metrics.jsonl").open("w")

    def record(entry: dict) -> None:
        metrics_file.write(json.dumps(entry) + "\n")
        metrics_file.flush()

    log.info("training the linear connector for at most %d steps of %d images, %d tokens each",
             total_steps, loader.batch_size, tokens_per_step)

    def endless():
        while True:
            yield from loader

    step, tokens, stale = 0, 0, 0
    best: dict | None = None
    stopped_early = False
    batches = endless()

    try:
        while step < total_steps:
            inputs, b_logits, labels = step_inputs(next(batches), device)

            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                task = task_loss(forward(inputs), b_logits, labels)

            scaler.scale(task).backward()
            scaler.unscale_(optimiser)
            if cfg.train.grad_clip is not None:
                nn.utils.clip_grad_norm_(connector.parameters(), cfg.train.grad_clip)
            scaler.step(optimiser)
            scaler.update()

            step += 1
            tokens += labels.shape[0] * tokens_per_image

            if step % cfg.train.log_every == 0:
                record({"step": step, "tokens": tokens, "task_loss": float(task.detach())})

            if step % cfg.train.eval_every == 0 or step == total_steps:
                with torch.no_grad():
                    held_out = measure(connector)
                connector.train()
                record({"step": step, "tokens": tokens, **held_out})

                loss = held_out["eval_task_loss"]
                if best is None or loss < best["loss"] * (1.0 - tolerance):
                    best = {"loss": loss, "step": step, "tokens": tokens,
                            "readings": held_out,
                            "state": copy.deepcopy(connector.state_dict())}
                    stale = 0
                else:
                    stale += 1
                log.info("step %d: held-out task loss %.5f, top-1 %.4f, best at step %d",
                         step, loss, held_out["substituted_top1"], best["step"])

                if stale >= patience:
                    stopped_early = step < total_steps
                    break
    finally:
        batches.close()
        metrics_file.close()

    connector.load_state_dict(best["state"])

    readings = best["readings"]
    summary = {
        "linear_top1": readings["substituted_top1"],
        "linear_task_loss": readings["eval_task_loss"],
        "linear_agreement": readings.get("agreement"),
        "plain_top1": readings.get("plain_top1"),
        "best_step": best["step"],
        "best_tokens": best["tokens"],
        "steps": step,
        "tokens": tokens,
        "budget_tokens": cfg.train.tokens,
        "stopped_early": stopped_early,
        "patience": patience,
        "tolerance": tolerance,
    }
    log.info("linear connector: top-1 %.4f at step %d, stopped at step %d of %d",
             summary["linear_top1"], best["step"], step, total_steps)
    return summary